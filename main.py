"""Módulo principal de execução do pipeline de Machine Learning para predição de PGA.

Objetivo
--------
Orquestrar o treinamento e a avaliação dos modelos de regressão (Regressão Linear,
Regressão Polinomial, ElasticNet, Random Forest, XGBoost e DNN) comparando o
cenário base (sem clusters) com as quatro representações espectrais de cluster
sobre o contrato PSA v2 (``publicacoes_psa/v0005`` por padrão).

Pré-requisitos e entradas
-------------------------
- Catálogo PGA (padrão: ``config.RAW_EARTHQUAKES_PGA_PATH``) e diretório da
  publicação PSA v2 (padrão: ``config.DEFAULT_PSA_V2_DIR`` = ``publicacoes_psa/v0005``).
- Os dados são preparados exclusivamente via ``data_preparation.prepare_data(use_v2=True, ...)``,
  seguindo o protocolo estratificado por ``gcmt_mw`` em estações conhecidas
  (``known_stations_mw_stratified_v3``, com ``seismic_id`` como identidade de
  Evento/grupo, cobertura dos extremos globais de ``gcmt_mw`` no treino pré-LOF
  em escopo de interpolação em magnitude — sem avaliar extrapolação fora dessa
  faixa nem estabilidade entre múltiplos splits —, com LOF desativado por padrão
  via ``config.USE_LOF_OUTLIER_REMOVAL = False`` conforme o ADR 0007,
  sobrescrevível por ``prep_config["use_lof"]``, e perfis/clusters calculados
  apenas com o histórico de treino pré-LOF). Consulte o guia canônico em
  ``data_preparation.py`` (e o ADR 0004) para detalhes do protocolo, restrições
  e critérios lexicográficos.
- Os caminhos de salvamento e carregamento vinculam os modelos ao
  ``ExperimentContext`` (esquemas ``psa_v2_experiment_context_v7`` e
  ``psa_v2_model_binding_v7`` em ``.meta.json``, registrando
  ``model_num_features`` com as 5 features GMPE, ``site_encoding_policy`` e
  ``variant_binding``) e rejeitam artefatos antigos (``v1``–``v6``) ou
  incompatíveis gerados sob outro experimento, protocolo, conjunto de features,
  política de codificação espectral, magnitude ou split.

Como executar
-------------
.. code-block:: bash

    python main.py

Saída e efeitos observáveis
---------------------------
- Persiste o contexto do experimento (``experiment_context/``), a tabela de
  métricas (``experiments_results.csv``), os pipelines treinados vinculados por
  ``.meta.json`` (``trained_pipelines/``) e as visualizações comparativas
  (usando ``gcmt_mw`` na análise de erro por magnitude).
- Quando ``LOAD_TRAINED_MODELS=True``, recarrega os pipelines exigindo vínculo
  compatível com o ``ExperimentContext`` atual; artefatos legados sem
  ``.meta.json`` ou com divergência de ``context_hash``/magnitude são rejeitados
  com ``ValueError`` orientando o retreinamento.

Nota metodológica
-----------------
A avaliação reporta conjuntamente escala linear e ``log(PGA)`` (``test_log_rmse``
e ``log_r2``). Arquivos ``tuning_results_*.json`` existentes são validados quanto
à métrica ``objective_metric == "neg_log_rmse"`` e rejeitados com ``ValueError``
caso sejam legados ou malformados. Não reajusta LOF/clusters dentro de folds.
"""

from __future__ import annotations

import json
import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from pathlib import Path
import random
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
import tensorflow as tf

import config
from data_preparation import (
    PreparedData,
    build_experiment_context,
    format_preparation_summary,
    prepare_data,
    save_experiment_context,
)
from evaluation import (
    compute_paired_block_bootstrap,
    compute_regression_metrics,
    compute_residual_decomposition,
    load_pipelines,
    model_experiment,
    predict_linear_pga,
    print_test_metrics,
    save_experiments_results,
    save_pipelines,
)
from modeling import (
    build_dnn_model,
    build_elasticnet,
    build_linear_regression,
    build_polynomial_regression,
    build_random_forest,
    build_xgboost,
    get_variant_preprocessor,
)
from psa_v2 import (
    CANONICAL_SITE_VARIANT_IDS,
    SOIL_CLASS_VARIANT_ID,
)

REPORTED_SOIL_NAME_SUFFIX = " with reported soil_class"
SOIL_CLASS_AUDIT_FILENAME = "soil_class_station_audit.csv"

PAIRED_BOOTSTRAP_COLUMNS = [
    "model_name",
    "baseline_model",
    "delta_log_rmse",
    "log_rmse_ci_lower",
    "log_rmse_ci_upper",
    "log_rmse_p_value",
    "delta_lin_rmse",
    "lin_rmse_ci_lower",
    "lin_rmse_ci_upper",
    "lin_rmse_p_value",
]


def _variant_name_suffix(variant_id: str) -> str:
    """Retorna o sufixo canônico de nomeação de pipeline para uma variante de sítio."""
    if variant_id == SOIL_CLASS_VARIANT_ID:
        return REPORTED_SOIL_NAME_SUFFIX
    return f" with PSA {variant_id}"


def _build_bootstrap_comparisons(
    pipeline_variant_ids: dict[str, str | None],
    *,
    baseline_name_override: str | None = None,
) -> list[tuple[str, str]]:
    """Constrói os pares ``(model_name, baseline_model)`` do *block bootstrap* pareado.

    Inclui:
    1. todas as variantes treinadas (``soil_class`` e PSA) contra seu baseline ``none``; e
    2. todas as variantes PSA treinadas diretamente contra ``"<Regressor> with reported soil_class"``.
    """
    vs_none: list[tuple[str, str]] = []
    vs_soil: list[tuple[str, str]] = []
    for model_name, variant_id in pipeline_variant_ids.items():
        if variant_id is None:
            continue
        suffix = _variant_name_suffix(variant_id)
        if not model_name.endswith(suffix):
            continue
        prefix = model_name[: -len(suffix)]
        vs_none.append((model_name, baseline_name_override or prefix))
        if variant_id != SOIL_CLASS_VARIANT_ID:
            vs_soil.append((model_name, f"{prefix}{REPORTED_SOIL_NAME_SUFFIX}"))

    return vs_none + vs_soil


def set_global_seeds(seed: int) -> None:
    """Define as sementes globais para garantir reprodutibilidade (Determinismo)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    # Força determinismo absoluto nas operações em C++ do Keras e TensorFlow
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def _get_tuned_params(model_key: str, results_dir: Path) -> dict[str, Any]:
    """Lê e valida os parâmetros do arquivo gerado pelo run_tuning.py, caso exista."""
    param_file = results_dir / f"tuning_results_{model_key}.json"
    if not param_file.is_file():
        return {}

    try:
        payload = json.loads(param_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Arquivo de tuning '{param_file}' malformado ({exc}). "
            "Reexecute o tuning via run_tuning.py para gerar parâmetros válidos em log(PGA)."
        ) from exc

    if not isinstance(payload, dict):
        raise ValueError(
            f"Arquivo de tuning '{param_file}' inválido: esperado objeto JSON. "
            "Reexecute o tuning via run_tuning.py."
        )

    objective_metric = payload.get("objective_metric")
    score = payload.get("best_score_neg_log_rmse")
    best_params = payload.get("best_params")

    has_valid_score = (
        isinstance(score, (int, float))
        and not isinstance(score, bool)
        and bool(np.isfinite(score))
    )
    has_valid_params = isinstance(best_params, dict) and len(best_params) > 0

    if objective_metric != "neg_log_rmse" or not has_valid_score or not has_valid_params:
        raise ValueError(
            f"Arquivo de tuning '{param_file}' legado ou incompatível "
            "(esperado objective_metric='neg_log_rmse', best_score_neg_log_rmse "
            "finito não-booleano e best_params não vazio). "
            "Reexecute o tuning via run_tuning.py."
        )

    return best_params


def _evaluate_predictions(
    df_test: pd.DataFrame,
    predictions: np.ndarray,
    *,
    target_col: str = "peak_ground_acceleration",
    confidence: float = 0.95,
) -> list[float]:
    """Calcula RMSE, R2, intervalo de confiança e métricas em log(PGA)."""
    return compute_regression_metrics(
        df_test[target_col],
        predictions,
        confidence=confidence,
    )


def _train_evaluate_dnn(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    preprocessor: Any,
    model_name: str,
    dnn_params: dict[str, Any],
    *,
    random_state: int,
    experiments: dict[str, list[float]],
    trained_pipelines: dict[str, Pipeline],
) -> None:
    """Treina a DNN em 100% de ``df_train`` com os hiperparâmetros tunados e avalia em ``df_test``."""
    print(f"Executando experimento: {model_name}...")

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(random_state)

    tf_x_train_full = preprocessor.fit_transform(df_train)
    y_train_dnn_log_full = np.log(df_train["peak_ground_acceleration"].to_numpy())

    epochs = int(dnn_params.get("epochs", dnn_params.get("optimal_epochs", 80)))
    batch_size = int(dnn_params.get("batch_size", 32))
    steps_per_epoch = max(1, int(np.ceil(len(tf_x_train_full) / batch_size)))
    decay_steps = epochs * steps_per_epoch

    dnn_kwargs = {
        "n_hidden_layers": dnn_params.get(
            "n_hidden_layers", dnn_params.get("n_hidden", 1)
        ),
        "n_neurons": dnn_params.get("n_neurons", 128),
        "activation": dnn_params.get("activation", "swish"),
        "learning_rate": dnn_params.get("learning_rate", 0.001),
        "dropout_rate": dnn_params.get("dropout_rate", 0.1),
        "optimizer": dnn_params.get("optimizer", "adamw"),
        "weight_decay": dnn_params.get("weight_decay", 1e-4),
        "use_batch_norm": dnn_params.get("use_batch_norm", False),
        "funnel": dnn_params.get("funnel", False),
        "decay_steps": decay_steps,
        "seed": random_state,
    }

    model = build_dnn_model(**dnn_kwargs)
    model.fit(
        tf_x_train_full,
        y_train_dnn_log_full,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )

    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])

    train_predictions = np.exp(pipeline.predict(df_train)).flatten()
    train_rmse = root_mean_squared_error(
        df_train["peak_ground_acceleration"], train_predictions
    )
    print(f"  -> Train RMSE: {train_rmse:.4f}")

    predictions = np.exp(pipeline.predict(df_test)).flatten()
    metrics = _evaluate_predictions(df_test, predictions)
    print_test_metrics(metrics)

    experiments[model_name] = metrics
    trained_pipelines[model_name] = pipeline


def _print_preparation_summary(prepared: PreparedData) -> None:
    """Exibe resumo diagnóstico da preparação compartilhada v0005."""
    print(format_preparation_summary(prepared))
    df_train = prepared.train_df
    if df_train is not None and "depth_cat" in df_train.columns:
        use_lof = (prepared.diagnostics.get("config") or {}).get(
            "use_lof", config.USE_LOF_OUTLIER_REMOVAL
        )
        depth_label = (
            "treino pós-LOF" if use_lof else "treino, LOF desativado"
        )
        print(
            f"   -> Categorias de Profundidade ({depth_label}):\n"
            f"{df_train['depth_cat'].value_counts().to_string()}"
        )


def _train_variant_with_surrogate(
    df_train_clean: pd.DataFrame,
    df_test: pd.DataFrame,
    preprocessor: Any,
    model_name: str,
    cluster_col: str | None,
    train_fn: Callable[[pd.DataFrame, pd.DataFrame, Any, str, str | None], Pipeline],
    experiments: dict[str, list[float]],
    trained_pipelines: dict[str, Pipeline],
) -> None:
    """Executa um treinador substituto controlado e registra métricas e pipeline."""
    pipeline = train_fn(df_train_clean, df_test, preprocessor, model_name, cluster_col)
    predictions = pipeline.predict(df_test)
    experiments[model_name] = _evaluate_predictions(df_test, predictions)
    trained_pipelines[model_name] = pipeline


def _train_regression_suite(
    df_train_clean: pd.DataFrame,
    df_test: pd.DataFrame,
    preprocessor: Any,
    *,
    name_suffix: str,
    rf_params: dict[str, Any],
    xgb_params: dict[str, Any],
    dnn_params: dict[str, Any],
    random_state: int,
    experiments: dict[str, list[float]],
    trained_pipelines: dict[str, Pipeline],
) -> None:
    """Treina e avalia a suíte padrão de 6 regressores para uma variante de atributos."""
    builders = [
        (f"Linear Regression{name_suffix}", build_linear_regression(preprocessor)),
        (f"Polynomial Regression{name_suffix}", build_polynomial_regression(preprocessor)),
        (f"Polynomial ElasticNet{name_suffix}", build_elasticnet(preprocessor)),
        (f"Random Forest{name_suffix}", build_random_forest(preprocessor, **rf_params)),
        (f"XGBoost{name_suffix}", build_xgboost(preprocessor, **xgb_params)),
    ]
    for model_name, pipeline in builders:
        model_experiment(
            df_train_clean,
            df_test,
            pipeline,
            experiments,
            model_name,
            target_col="peak_ground_acceleration",
        )
        trained_pipelines[model_name] = pipeline

    _train_evaluate_dnn(
        df_train_clean,
        df_test,
        preprocessor,
        f"Deep Neural Network{name_suffix}",
        dnn_params,
        random_state=random_state,
        experiments=experiments,
        trained_pipelines=trained_pipelines,
    )


def _compute_residual_and_bootstrap_tables(
    df_test: pd.DataFrame,
    trained_pipelines: dict[str, Pipeline],
    pipeline_comparisons: list[tuple[str, str]],
    *,
    random_state: int,
) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """Calcula decomposição de resíduos e *block bootstrap* pareado em ``df_test``.

    Parâmetros
    ----------
    df_test : pandas.DataFrame
        Conjunto de teste contendo ``peak_ground_acceleration``, ``seismic_id``
        e ``station_key``.
    trained_pipelines : dict[str, Pipeline]
        Pipelines treinados indexados por ``model_name``.
    pipeline_comparisons : list[tuple[str, str]]
        Pares ``(model_name, baseline_model)`` a serem comparados por bootstrap pareado.
    random_state : int
        Semente determinística encaminhada para ``compute_paired_block_bootstrap``.

    Retorno
    -------
    tuple[dict[str, dict[str, float]], pandas.DataFrame]
        ``(extra_metrics, bootstrap_df)``, onde ``extra_metrics`` mapeia
        ``model_name`` para ``{"sigma_total", "tau", "phi_s2s", "phi_ss"}`` e
        ``bootstrap_df`` possui as colunas de ``PAIRED_BOOTSTRAP_COLUMNS``.
    """
    y_true = df_test["peak_ground_acceleration"]
    seismic_ids = df_test["seismic_id"]
    station_keys = df_test["station_key"]

    preds_by_model: dict[str, np.ndarray] = {}
    extra_metrics: dict[str, dict[str, float]] = {}
    for model_name, pipeline in trained_pipelines.items():
        preds = predict_linear_pga(model_name, pipeline, df_test)
        preds_by_model[model_name] = preds
        decomp = compute_residual_decomposition(
            y_true,
            preds,
            seismic_ids,
            station_keys,
        )
        extra_metrics[model_name] = {
            "sigma_total": float(decomp["sigma_total"]),
            "tau": float(decomp["tau"]),
            "phi_s2s": float(decomp["phi_s2s"]),
            "phi_ss": float(decomp["phi_ss"]),
        }

    bootstrap_rows: list[dict[str, Any]] = []
    for model_name, baseline_model in pipeline_comparisons:
        if model_name not in preds_by_model or baseline_model not in preds_by_model:
            continue

        boot = compute_paired_block_bootstrap(
            y_true,
            preds_by_model[model_name],
            preds_by_model[baseline_model],
            seismic_ids,
            random_state=random_state,
        )
        row: dict[str, Any] = {
            "model_name": model_name,
            "baseline_model": baseline_model,
        }
        for col in PAIRED_BOOTSTRAP_COLUMNS[2:]:
            row[col] = boot[col]
        bootstrap_rows.append(row)

    bootstrap_df = pd.DataFrame(bootstrap_rows, columns=PAIRED_BOOTSTRAP_COLUMNS)
    return extra_metrics, bootstrap_df


def _resolve_suite_tuned_params(
    variant_id: str | None,
    results_dir: Path,
    base_params: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Carrega hiperparâmetros por variante com fallback para o tuning base e ``{}``."""
    if variant_id is None or not config.USE_CLUSTER_SPECIFIC_TUNING:
        return base_params
    return {
        model_key: _get_tuned_params(f"{model_key}_{variant_id}", results_dir) or params
        for model_key, params in base_params.items()
    }


def run_training_pipeline(
    *,
    pga_path: str | Path | None = None,
    psa_v2_dir: str | Path | None = None,
    prep_config: dict[str, Any] | None = None,
    results_dir: str | Path | None = None,
    trained_pipelines_dir: str | Path | None = None,
    context_dir: str | Path | None = None,
    variants: list[str] | None = None,
    cluster_cols: list[str] | None = None,
    random_state: int | None = None,
    train_fn: Callable[[pd.DataFrame, pd.DataFrame, Any, str, str | None], Pipeline]
    | None = None,
    load_existing: bool | None = None,
    generate_plots: bool | None = None,
) -> dict[str, Any]:
    """Executa o fluxo completo de treinamento sobre a preparação v0005.

    Parâmetros
    ----------
    pga_path, psa_v2_dir, prep_config, random_state:
        Sobrescritas opcionais encaminhadas para ``prepare_data(use_v2=True)``
        (incluindo ``prep_config["use_lof"]`` como booleano estrito; padrão
        herdado de ``config.USE_LOF_OUTLIER_REMOVAL = False``, ADR 0007).
    results_dir, trained_pipelines_dir, context_dir:
        Diretórios de saída para métricas, pipelines vinculados e ``ExperimentContext``.
    variants:
        Lista de ``variant_id`` avaliadas além do modelo base (padrão: todas as
        dez variantes canônicas de ``CANONICAL_SITE_VARIANT_IDS``: 9 espectrais
        + ``soil_class``).
    cluster_cols:
        Alias retrocompatível para ``variants`` quando ``variants`` é omitido.
    train_fn:
        Treinador substituto opcional ``(df_train, df_test, preprocessor, model_name, variant_id) -> Pipeline``
        para testes de integração sem ajuste científico completo.
    load_existing:
        Quando ``True``, recarrega pipelines existentes validando vínculo via ``ExperimentContext``.
    generate_plots:
        Controla a geração de gráficos finais (padrão: ``True`` quando ``train_fn is None``).

    Retorno
    -------
    dict[str, Any]
        Dicionário com chaves ``prepared``, ``experiment_context``, ``experiments``,
        ``trained_pipelines`` e ``results_df``.

    Exceções
    --------
    ValueError, FileNotFoundError, RuntimeError
        Levantadas quando a preparação falha, o split está incompleto, alguma
        variante é desconhecida ou pipelines carregados são legados/incompatíveis
        com o ``ExperimentContext``.
    """
    resolved_random_state = (
        config.RANDOM_STATE if random_state is None else random_state
    )
    resolved_results_dir = Path(results_dir or config.RESULTS_DIR)
    resolved_pipelines_dir = Path(
        trained_pipelines_dir or config.TRAINED_PIPELINES_DIR
    )
    resolved_context_dir = Path(
        context_dir or (resolved_results_dir / "experiment_context")
    )
    if variants is not None:
        resolved_variants = list(variants)
    elif cluster_cols is not None:
        resolved_variants = list(cluster_cols)
    else:
        resolved_variants = list(CANONICAL_SITE_VARIANT_IDS)

    unknown_variants = [v for v in resolved_variants if v not in CANONICAL_SITE_VARIANT_IDS]
    if unknown_variants:
        raise ValueError(
            f"Variante(s) desconhecida(s) em run_training_pipeline: {', '.join(unknown_variants)}."
        )

    resolved_load_existing = (
        config.LOAD_TRAINED_MODELS if load_existing is None else load_existing
    )
    resolved_generate_plots = (
        (train_fn is None) if generate_plots is None else generate_plots
    )

    set_global_seeds(resolved_random_state)

    prepared = prepare_data(
        cluster_col="all",
        pga_path=pga_path,
        psa_v2_dir=psa_v2_dir,
        random_state=resolved_random_state,
        use_v2=True,
        prep_config=prep_config,
    )
    if (
        prepared.train_df is None
        or prepared.test_df is None
        or prepared.train_pre_lof_df is None
    ):
        raise ValueError(
            "prepare_data(use_v2=True, cluster_col='all') não retornou split completo."
        )

    _print_preparation_summary(prepared)

    df_train_clean = prepared.train_df
    df_test = prepared.test_df

    experiment_context = build_experiment_context(prepared)
    save_experiment_context(prepared, resolved_context_dir)

    experiments: dict[str, list[float]] = {}
    trained_pipelines: dict[str, Pipeline] = {}
    pipeline_variant_ids: dict[str, str | None] = {}

    if resolved_load_existing:
        print("\n2. Carregando pipelines existentes vinculados ao ExperimentContext...")
        trained_pipelines = load_pipelines(
            str(resolved_pipelines_dir),
            experiment_context=experiment_context,
            require_binding=True,
        )
        for model_name, pipeline in trained_pipelines.items():
            preds = predict_linear_pga(model_name, pipeline, df_test)
            metrics = _evaluate_predictions(df_test, preds)
            print(f"Avaliando pipeline carregado: {model_name}")
            print_test_metrics(metrics)
            experiments[model_name] = metrics
    else:
        print("\n2. Preparando e treinando modelos com V2_MODEL_NUM_FEATURES (gcmt_mw)...")
        base_params = {
            model_key: _get_tuned_params(model_key, resolved_results_dir)
            for model_key in ("rf", "xgb", "dnn")
        }

        preprocessor_base = get_variant_preprocessor(None)

        if train_fn is not None:
            _train_variant_with_surrogate(
                df_train_clean,
                df_test,
                preprocessor_base,
                "Base Surrogate",
                None,
                train_fn,
                experiments,
                trained_pipelines,
            )
            pipeline_variant_ids["Base Surrogate"] = None
        else:
            before_keys = set(trained_pipelines.keys())
            _train_regression_suite(
                df_train_clean,
                df_test,
                preprocessor_base,
                name_suffix="",
                rf_params=base_params["rf"],
                xgb_params=base_params["xgb"],
                dnn_params=base_params["dnn"],
                random_state=resolved_random_state,
                experiments=experiments,
                trained_pipelines=trained_pipelines,
            )
            for name in set(trained_pipelines.keys()) - before_keys:
                pipeline_variant_ids[name] = None

        specs = prepared.site_encoding_specs or {}
        print("\n   -> Treinando modelos COM Codificações de sítio (PSA e soil_class)")
        for variant_id in resolved_variants:
            spec = specs.get(variant_id)
            if spec is None or any(col not in df_train_clean.columns for col in spec.feature_cols):
                continue

            print(f"      - Variante: {variant_id} (modo={spec.encoding_mode})")
            preprocessor_variant = get_variant_preprocessor(spec)
            suffix = _variant_name_suffix(variant_id)

            if train_fn is not None:
                model_name = f"Surrogate{suffix}"
                _train_variant_with_surrogate(
                    df_train_clean,
                    df_test,
                    preprocessor_variant,
                    model_name,
                    variant_id,
                    train_fn,
                    experiments,
                    trained_pipelines,
                )
                pipeline_variant_ids[model_name] = variant_id
                continue

            var_params = _resolve_suite_tuned_params(
                variant_id, resolved_results_dir, base_params
            )
            before_keys = set(trained_pipelines.keys())
            _train_regression_suite(
                df_train_clean,
                df_test,
                preprocessor_variant,
                name_suffix=suffix,
                rf_params=var_params["rf"],
                xgb_params=var_params["xgb"],
                dnn_params=var_params["dnn"],
                random_state=resolved_random_state,
                experiments=experiments,
                trained_pipelines=trained_pipelines,
            )
            for name in set(trained_pipelines.keys()) - before_keys:
                pipeline_variant_ids[name] = variant_id

        print("\n3. Salvando Resultados, Auditoria de Solo, Decomposição de Resíduos, Bootstrap e Pipelines vinculados...")
        resolved_results_dir.mkdir(parents=True, exist_ok=True)
        if prepared.soil_class_audit_df is not None:
            audit_path = resolved_results_dir / SOIL_CLASS_AUDIT_FILENAME
            prepared.soil_class_audit_df.to_csv(audit_path, index=False)
            print(f"Auditoria de classe de solo por estação salva em: {audit_path}")
        pipeline_comparisons = _build_bootstrap_comparisons(
            pipeline_variant_ids,
            baseline_name_override="Base Surrogate" if train_fn is not None else None,
        )
        extra_metrics, bootstrap_df = _compute_residual_and_bootstrap_tables(
            df_test,
            trained_pipelines,
            pipeline_comparisons,
            random_state=resolved_random_state,
        )
        save_experiments_results(
            experiments,
            str(resolved_results_dir / "experiments_results.csv"),
            extra_metrics=extra_metrics,
        )
        bootstrap_path = resolved_results_dir / "paired_block_bootstrap.csv"
        bootstrap_df.to_csv(bootstrap_path, index=False)
        print(f"Comparativo de block bootstrap pareado salvo em: {bootstrap_path}")
        save_pipelines(
            trained_pipelines,
            str(resolved_pipelines_dir),
            experiment_context=experiment_context,
            pipeline_variant_ids=pipeline_variant_ids,
        )

    print("\n--- Tabela Final de Resultados (Ordenada por Test RMSE) ---")
    df_results = pd.DataFrame.from_dict(
        experiments,
        orient="index",
        columns=[
            "Test RMSE",
            "R2",
            "CI Lower",
            "CI Upper",
            "Test Log RMSE",
            "Log R2",
        ],
    )
    df_results.index.name = "Model"
    df_results.sort_values(by="Test RMSE", ascending=True, inplace=True)
    print(df_results.to_string())

    if resolved_generate_plots:
        print("\n4. Visualizações Finais...")
        from visualization import plot_error_analysis, plot_regression_scatter

        resolved_results_dir.mkdir(parents=True, exist_ok=True)
        scatter_models = [
            "Random Forest",
            f"Random Forest with PSA {config.CLUSTER_COLUMNS[0]}",
        ]
        if all(m in trained_pipelines for m in scatter_models):
            print(f"   -> Gerando Scatter Plot para: {scatter_models}")
            plot_regression_scatter(
                trained_pipelines,
                df_test,
                scatter_models,
                "Scatter RF - Base vs Cluster",
                output_path=str(resolved_results_dir / "scatter_rf.png"),
            )

        xgb_base_name = "XGBoost"
        xgb_cluster_name = f"XGBoost with PSA {config.CLUSTER_COLUMNS[0]}"
        if xgb_base_name in trained_pipelines and xgb_cluster_name in trained_pipelines:
            print("   -> Gerando Gráficos de Análise de Erro (XGBoost)")
            pred_base = trained_pipelines[xgb_base_name].predict(df_test)
            pred_cluster = trained_pipelines[xgb_cluster_name].predict(df_test)

            plot_error_analysis(
                df_test,
                pred_base,
                pred_cluster,
                config.ANALYSIS_MAGNITUDE_COLUMN,
                "Magnitude (Mw GCMT)",
                output_path=str(resolved_results_dir / "error_analysis_xgb_mag.png"),
            )
            plot_error_analysis(
                df_test,
                pred_base,
                pred_cluster,
                "calculated_hypocentral_distance",
                "Distância Hipocentral (km)",
                output_path=str(resolved_results_dir / "error_analysis_xgb_dist.png"),
            )

    print("\n--- Pipeline Completo Finalizado com Sucesso! ---")
    return {
        "prepared": prepared,
        "experiment_context": experiment_context,
        "experiments": experiments,
        "trained_pipelines": trained_pipelines,
        "results_df": df_results,
    }


def main() -> None:
    """Ponto de entrada CLI do treinamento principal."""
    run_training_pipeline()


if __name__ == "__main__":
    main()
