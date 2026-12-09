import copy
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score, root_mean_squared_error
from tensorflow.keras.models import load_model

import config
from psa_v2 import (
    VARIANT_ID_TO_REP_MODE,
    ExperimentContext,
    build_model_binding,
    validate_binding_structure,
    validate_model_binding,
)

def validate_positive_finite(values, *, name: str) -> np.ndarray:
    """Valida que todos os valores são finitos e estritamente positivos (> 0) para ``np.log``.

    Parâmetros
    ----------
    values : array-like
        Vetor ou série numérica a ser validada.
    name : str
        Nome do vetor usado na mensagem de erro diagnóstica.

    Retorno
    -------
    np.ndarray
        Vetor 1D ``float64`` validado.

    Exceções
    --------
    ValueError
        Levantada quando ``values`` está vazio, contém ``NaN``/``Inf`` ou valores ``<= 0``.
    """
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(
            f"Valores inválidos para log(PGA) em '{name}': o vetor não pode estar vazio."
        )
    if not np.isfinite(arr).all():
        raise ValueError(
            f"Valores inválidos para log(PGA) em '{name}': encontrados valores não finitos (NaN ou Inf)."
        )
    if not (arr > 0).all():
        raise ValueError(
            f"Valores inválidos para log(PGA) em '{name}': todos os valores devem ser estritamente positivos (> 0)."
        )
    return arr


def compute_regression_metrics(
    y_true,
    y_pred,
    *,
    confidence: float = 0.95,
) -> list[float]:
    """Calcula métricas em escala linear e em ``log(PGA)`` (logaritmo natural).

    Parâmetros
    ----------
    y_true : array-like
        Valores observados de PGA reportada (finitos e ``> 0``).
    y_pred : array-like
        Valores previstos de PGA em escala linear (finitos e ``> 0``).
    confidence : float, opcional
        Nível de confiança para o intervalo t-Student dos erros quadráticos
        (com limite inferior do MSE truncado em ``0.0`` antes de ``sqrt``).

    Retorno
    -------
    list[float]
        Lista com 6 métricas: ``[test_rmse, r2, conf_interval_lower, conf_interval_upper, test_log_rmse, log_r2]``.

    Exceções
    --------
    ValueError
        Levantada quando ``y_true`` ou ``y_pred`` contém valores não finitos ou ``<= 0``.
    """
    y_true_arr = validate_positive_finite(y_true, name="y_true")
    y_pred_arr = validate_positive_finite(y_pred, name="y_pred")

    test_rmse = float(root_mean_squared_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    squared_errors = (y_pred_arr - y_true_arr) ** 2
    mse_interval = stats.t.interval(
        confidence,
        len(squared_errors) - 1,
        loc=np.mean(squared_errors),
        scale=stats.sem(squared_errors),
    )
    # Em distribuições muito assimétricas de erro quadrático, o limite inferior simétrico
    # do intervalo t-Student pode ficar negativo; truncar em 0 respeita MSE >= 0 e evita NaN.
    conf_interval = np.sqrt(np.maximum(mse_interval, 0.0))

    y_true_log = np.log(y_true_arr)
    y_pred_log = np.log(y_pred_arr)
    test_log_rmse = float(root_mean_squared_error(y_true_log, y_pred_log))
    log_r2 = float(r2_score(y_true_log, y_pred_log))

    return [
        test_rmse,
        r2,
        float(conf_interval[0]),
        float(conf_interval[1]),
        test_log_rmse,
        log_r2,
    ]


def _validate_aligned_id_vectors(
    n_records: int,
    *,
    caller: str,
    **id_vectors,
) -> dict[str, np.ndarray]:
    """Valida que vetores de identificadores têm comprimento ``n_records`` e sem nulos."""
    validated: dict[str, np.ndarray] = {}
    for name, values in id_vectors.items():
        arr = np.asarray(values).ravel()
        if len(arr) != n_records:
            raise ValueError(
                f"Todos os vetores de entrada devem ter o mesmo comprimento em {caller}."
            )
        if pd.isna(arr).any():
            raise ValueError(
                f"{name} não pode conter valores ausentes (NaN/None)."
            )
        validated[name] = arr
    return validated


def compute_residual_decomposition(
    y_true,
    y_pred,
    seismic_ids,
    station_keys,
) -> dict[str, float | int]:
    """Calcula a decomposição sequencial empírica de resíduos em ``ln(PGA)``.

    Estima sequencialmente os componentes de variabilidade sísmica sobre
    ``r_es = ln(y_true) - ln(y_pred)``: viés médio ``mu``, erro quadrático médio
    total ``sigma_total``, desvio entre eventos ``tau`` (média de ``r_es - mu``
    por ``seismic_id``), desvio entre estações ``phi_s2s`` (média por
    ``station_key`` de ``delta_W_es``) e desvio intra-sítio ``phi_ss``. Em
    amostras desbalanceadas, trata-se do estimador sequencial empírico
    determinístico, no qual ``sigma_total**2`` não iguala exatamente
    ``tau**2 + phi_s2s**2 + phi_ss**2``.

    Parâmetros
    ----------
    y_true : array-like
        Valores observados de PGA reportada (finitos e ``> 0``).
    y_pred : array-like
        Valores previstos de PGA em escala linear (finitos e ``> 0``).
    seismic_ids : array-like
        Identificadores sísmicos (``seismic_id``) correspondentes a cada registro.
    station_keys : array-like
        Chaves da estação (``station_key``) correspondentes a cada registro.

    Retorno
    -------
    dict[str, float | int]
        Dicionário com chaves ``sigma_total``, ``bias_mean``, ``tau``,
        ``phi_s2s``, ``phi_ss``, ``n_records``, ``n_events`` e ``n_stations``.
        Casos degenerados (``n_events == 1``, ``n_stations == 1`` ou
        ``n_records <= 1``) retornam ``0.0`` no componente correspondente.

    Exceções
    --------
    ValueError
        Levantada quando ``y_true``/``y_pred`` contêm valores não finitos ou
        ``<= 0``, quando há identificadores nulos ou comprimentos divergentes.
    """
    y_true_arr = validate_positive_finite(y_true, name="y_true")
    y_pred_arr = validate_positive_finite(y_pred, name="y_pred")
    n_records = len(y_true_arr)
    if len(y_pred_arr) != n_records:
        raise ValueError(
            "Todos os vetores de entrada devem ter o mesmo comprimento em "
            "compute_residual_decomposition."
        )
    validated_ids = _validate_aligned_id_vectors(
        n_records,
        caller="compute_residual_decomposition",
        seismic_ids=seismic_ids,
        station_keys=station_keys,
    )
    seismic_ids_arr = validated_ids["seismic_ids"]
    station_keys_arr = validated_ids["station_keys"]

    residuals = np.log(y_true_arr) - np.log(y_pred_arr)
    bias_mean = float(np.mean(residuals))
    sigma_total = float(np.sqrt(np.mean(residuals**2)))
    centered = residuals - bias_mean

    df_res = pd.DataFrame(
        {
            "seismic_id": seismic_ids_arr,
            "station_key": station_keys_arr,
            "centered": centered,
        }
    )
    event_means = df_res.groupby("seismic_id", sort=True)["centered"].mean()
    n_events = int(len(event_means))
    tau = (
        float(np.std(event_means.to_numpy(dtype=float), ddof=1))
        if n_events > 1
        else 0.0
    )

    delta_w = df_res["centered"] - df_res["seismic_id"].map(event_means)
    station_means = delta_w.groupby(df_res["station_key"], sort=True).mean()
    n_stations = int(len(station_means))
    phi_s2s = (
        float(np.std(station_means.to_numpy(dtype=float), ddof=1))
        if n_stations > 1
        else 0.0
    )

    delta_ws = delta_w - df_res["station_key"].map(station_means)
    phi_ss = (
        float(np.std(delta_ws.to_numpy(dtype=float), ddof=1))
        if n_records > 1
        else 0.0
    )

    return {
        "sigma_total": sigma_total,
        "bias_mean": bias_mean,
        "tau": tau,
        "phi_s2s": phi_s2s,
        "phi_ss": phi_ss,
        "n_records": int(n_records),
        "n_events": n_events,
        "n_stations": n_stations,
    }


def _summarize_bootstrap_deltas(
    deltas: np.ndarray,
    lower_pct: float,
    upper_pct: float,
    n_bootstrap: int,
) -> tuple[float, float, float]:
    """Calcula intervalo de confiança percentílico e p-valor unilateral com correção de continuidade."""
    ci_lower, ci_upper = np.percentile(deltas, [lower_pct, upper_pct])
    p_value = float((1 + np.sum(deltas >= 0.0)) / (n_bootstrap + 1))
    return float(ci_lower), float(ci_upper), p_value


def compute_paired_block_bootstrap(
    y_true,
    y_pred_model,
    y_pred_baseline,
    seismic_ids,
    *,
    n_bootstrap: int = 2000,
    confidence: float = 0.95,
    random_state: int = 42,
) -> dict[str, float | int]:
    """Calcula *block bootstrap* pareado por ``seismic_id`` para Δlog-RMSE e Δlin-RMSE.

    Ordena deterministicamente os ``seismic_id`` únicos e reamostra blocos
    completos de eventos com reposição via ``PCG64(random_state)``, avaliando
    o modelo e o baseline sobre exatamente os mesmos blocos sorteados.

    Parâmetros
    ----------
    y_true : array-like
        Valores observados de PGA reportada (finitos e ``> 0``).
    y_pred_model : array-like
        Predições do modelo avaliado em escala linear (finitas e ``> 0``).
    y_pred_baseline : array-like
        Predições do modelo baseline em escala linear (finitas e ``> 0``).
    seismic_ids : array-like
        Identificadores sísmicos (``seismic_id``) usados como blocos de reamostragem.
    n_bootstrap : int, opcional
        Número de reamostras bootstrap (``>= 1``). Padrão: ``2000``.
    confidence : float, opcional
        Nível de confiança bilateral no intervalo ``(0, 1)``. Padrão: ``0.95``.
    random_state : int, opcional
        Semente determinística para ``numpy.random.PCG64``. Padrão: ``42``.

    Retorno
    -------
    dict[str, float | int]
        Dicionário com ``delta_log_rmse``, ``log_rmse_ci_lower``,
        ``log_rmse_ci_upper``, ``log_rmse_p_value``, ``delta_lin_rmse``,
        ``lin_rmse_ci_lower``, ``lin_rmse_ci_upper``, ``lin_rmse_p_value``,
        ``n_bootstrap``, ``n_events`` e ``confidence``.
        O p-valor unilateral com correção de continuidade é calculado como
        ``(1 + sum(Delta_b >= 0)) / (n_bootstrap + 1)``.

    Exceções
    --------
    ValueError
        Levantada quando ``n_bootstrap < 1``, ``confidence`` está fora de
        ``(0, 1)``, há valores não finitos/``<= 0``, identificadores nulos ou
        comprimentos divergentes.
    """
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, (int, np.integer)) or int(n_bootstrap) < 1:
        raise ValueError(f"n_bootstrap deve ser um inteiro >= 1, recebido: {n_bootstrap!r}.")
    n_bootstrap = int(n_bootstrap)

    confidence = float(confidence)
    if not np.isfinite(confidence) or not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence deve estar estritamente entre 0 e 1, recebido: {confidence!r}.")

    y_true_arr = validate_positive_finite(y_true, name="y_true")
    y_model_arr = validate_positive_finite(y_pred_model, name="y_pred_model")
    y_base_arr = validate_positive_finite(y_pred_baseline, name="y_pred_baseline")

    n_records = len(y_true_arr)
    if len(y_model_arr) != n_records or len(y_base_arr) != n_records:
        raise ValueError(
            "Todos os vetores de entrada devem ter o mesmo comprimento em "
            "compute_paired_block_bootstrap."
        )
    seismic_ids_arr = _validate_aligned_id_vectors(
        n_records,
        caller="compute_paired_block_bootstrap",
        seismic_ids=seismic_ids,
    )["seismic_ids"]

    log_y_true = np.log(y_true_arr)
    squared_error_log_model = (log_y_true - np.log(y_model_arr)) ** 2
    squared_error_log_base = (log_y_true - np.log(y_base_arr)) ** 2
    squared_error_lin_model = (y_true_arr - y_model_arr) ** 2
    squared_error_lin_base = (y_true_arr - y_base_arr) ** 2

    delta_log_rmse = float(
        np.sqrt(np.mean(squared_error_log_model)) - np.sqrt(np.mean(squared_error_log_base))
    )
    delta_lin_rmse = float(
        np.sqrt(np.mean(squared_error_lin_model)) - np.sqrt(np.mean(squared_error_lin_base))
    )

    unique_events = sorted(set(seismic_ids_arr.tolist()))
    n_events = len(unique_events)
    event_to_index = {event_id: idx for idx, event_id in enumerate(unique_events)}
    event_indices = np.fromiter(
        (event_to_index[event_id] for event_id in seismic_ids_arr.tolist()),
        dtype=np.int64,
        count=n_records,
    )

    event_counts = np.bincount(event_indices, minlength=n_events).astype(np.float64)
    event_sum_log_model = np.bincount(event_indices, weights=squared_error_log_model, minlength=n_events)
    event_sum_log_base = np.bincount(event_indices, weights=squared_error_log_base, minlength=n_events)
    event_sum_lin_model = np.bincount(event_indices, weights=squared_error_lin_model, minlength=n_events)
    event_sum_lin_base = np.bincount(event_indices, weights=squared_error_lin_base, minlength=n_events)

    rng = np.random.Generator(np.random.PCG64(random_state))
    delta_log_boot = np.empty(n_bootstrap, dtype=np.float64)
    delta_lin_boot = np.empty(n_bootstrap, dtype=np.float64)

    for iteration in range(n_bootstrap):
        sampled = rng.integers(0, n_events, size=n_events)
        total_records = event_counts[sampled].sum()
        delta_log_boot[iteration] = (
            np.sqrt(event_sum_log_model[sampled].sum() / total_records)
            - np.sqrt(event_sum_log_base[sampled].sum() / total_records)
        )
        delta_lin_boot[iteration] = (
            np.sqrt(event_sum_lin_model[sampled].sum() / total_records)
            - np.sqrt(event_sum_lin_base[sampled].sum() / total_records)
        )

    alpha = 1.0 - confidence
    lower_pct = 100.0 * (alpha / 2.0)
    upper_pct = 100.0 * (1.0 - alpha / 2.0)
    log_ci_lower, log_ci_upper, log_p_value = _summarize_bootstrap_deltas(
        delta_log_boot, lower_pct, upper_pct, n_bootstrap
    )
    lin_ci_lower, lin_ci_upper, lin_p_value = _summarize_bootstrap_deltas(
        delta_lin_boot, lower_pct, upper_pct, n_bootstrap
    )

    return {
        "delta_log_rmse": delta_log_rmse,
        "log_rmse_ci_lower": log_ci_lower,
        "log_rmse_ci_upper": log_ci_upper,
        "log_rmse_p_value": log_p_value,
        "delta_lin_rmse": delta_lin_rmse,
        "lin_rmse_ci_lower": lin_ci_lower,
        "lin_rmse_ci_upper": lin_ci_upper,
        "lin_rmse_p_value": lin_p_value,
        "n_bootstrap": n_bootstrap,
        "n_events": int(n_events),
        "confidence": confidence,
    }


def predict_linear_pga(model_name: str, pipeline, df: pd.DataFrame) -> np.ndarray:
    """Retorna predições de PGA em escala linear para pipelines TTR e DNN.

    Pipelines com ``TransformedTargetRegressor`` já retornam PGA em escala
    linear diretamente; modelos cujo nome inicia com ``"Deep Neural Network"``
    predizem em ``ln(PGA)`` e têm ``np.exp`` aplicado.

    Parâmetros
    ----------
    model_name : str
        Nome do modelo/pipeline avaliado (usado para identificar ``Deep Neural Network*``).
    pipeline : sklearn.pipeline.Pipeline
        Pipeline treinado com método ``predict(df)``.
    df : pandas.DataFrame
        Conjunto de dados de entrada para predição.

    Retorno
    -------
    np.ndarray
        Vetor 1D ``float64`` com as predições de PGA em escala linear.
    """
    preds = np.asarray(pipeline.predict(df), dtype=float).ravel()
    if model_name.startswith("Deep Neural Network"):
        return np.exp(preds)
    return preds


def print_test_metrics(metrics: list[float]) -> None:
    """Imprime as métricas de teste em escala linear e ``log(PGA)``."""
    test_rmse, r2, _, _, test_log_rmse, log_r2 = metrics
    print(f"  -> Test RMSE: {test_rmse:.4f}")
    print(f"  -> Test R2: {r2:.4f}")
    print(f"  -> Test Log RMSE: {test_log_rmse:.4f}")
    print(f"  -> Test Log R2: {log_r2:.4f}")


def model_experiment(train_set: pd.DataFrame, test_set: pd.DataFrame, pipeline, experiments_dict: dict, experiment_name: str, target_col: str = 'peak_ground_acceleration', confidence: float = 0.95):
    """
    Treina o pipeline, calcula as predições e métricas em escala linear e log(PGA)
    (RMSE, R2, Intervalo de Confiança, Log RMSE, Log R2), e armazena os resultados em um dicionário.
    """
    print(f"Executando experimento: {experiment_name}...")
    
    # Treinamento
    pipeline.fit(train_set, train_set[target_col])
    
    # Avaliação no treino
    train_predictions = pipeline.predict(train_set)
    train_rmse = root_mean_squared_error(train_set[target_col], train_predictions)
    print(f"  -> Train RMSE: {train_rmse:.4f}")

    # Avaliação no teste
    predictions = pipeline.predict(test_set)
    metrics = compute_regression_metrics(
        test_set[target_col],
        predictions,
        confidence=confidence,
    )
    print_test_metrics(metrics)
    
    # Armazenar resultados
    experiments_dict[experiment_name] = metrics

    return metrics[0], metrics[1], pipeline, experiments_dict


def _infer_variant_id_from_pipeline_name(pipeline_name: str) -> str | None:
    """Infere ``variant_id`` pelo casamento mais longo entre variantes canônicas."""
    for vid in sorted(VARIANT_ID_TO_REP_MODE.keys(), key=len, reverse=True):
        if vid in pipeline_name:
            return vid
    return None


def _resolve_pipeline_variant_id(
    pipeline_name: str,
    explicit_variant_ids: dict[str, str | None],
) -> str | None:
    if pipeline_name in explicit_variant_ids:
        return explicit_variant_ids[pipeline_name]
    return _infer_variant_id_from_pipeline_name(pipeline_name)


def _infer_cluster_col_from_pipeline_name(pipeline_name: str) -> str | None:
    for col in sorted(config.CLUSTER_COLUMNS, key=len, reverse=True):
        if col in pipeline_name:
            return col
    return None


def save_pipelines(
    trained_pipelines: dict,
    trained_pipelines_path: str,
    *,
    experiment_context: ExperimentContext | None = None,
    pipeline_variant_ids: dict[str, str | None] | None = None,
    pipeline_cluster_cols: dict[str, str | None] | None = None,
):
    """Salva os pipelines treinados no disco.

    Lida especificamente com a separação do modelo Keras (DNN) do joblib e,
    quando ``experiment_context`` é informado, grava ``<nome>.meta.json`` com
    o vínculo ``v6`` do experimento, magnitude e codificação espectral. O
    parâmetro opcional ``pipeline_variant_ids`` (ou o alias legado
    ``pipeline_cluster_cols``) mapeia ``pipeline_name -> variant_id`` (ou
    ``None`` no baseline); quando omitido, infere ``variant_id`` pelo
    casamento mais longo entre os ``variant_id`` canônicos conhecidos.
    """
    if not os.path.exists(trained_pipelines_path):
        os.makedirs(trained_pipelines_path)

    trained_pipelines_copy = copy.deepcopy(trained_pipelines)
    explicit_vids = (
        pipeline_variant_ids
        if pipeline_variant_ids is not None
        else (pipeline_cluster_cols or {})
    )

    for pipeline_name, pipeline in trained_pipelines_copy.items():
        print(f"Salvando pipeline: {pipeline_name}")
        filename = os.path.join(trained_pipelines_path, f'{pipeline_name}.joblib')
        
        if pipeline_name.startswith('Deep Neural Network'):
            # O modelo DNN não é bem suportado pelo joblib diretamente no pipeline Scikit-Learn.
            model = pipeline.named_steps['model']
            keras_path = os.path.join(trained_pipelines_path, f'{pipeline_name}.keras')
            model.save(keras_path)
            
            # Remover o modelo para salvar o resto do pipeline
            pipeline.steps[-1] = ('model', None)
            joblib.dump(pipeline, filename)
            
            # Restaurar o modelo
            pipeline.steps[-1] = ('model', model)
        else:
            joblib.dump(pipeline, filename)

        if experiment_context is not None:
            vid = _resolve_pipeline_variant_id(pipeline_name, explicit_vids)
            binding = build_model_binding(experiment_context, variant_id=vid)
            meta_path = Path(trained_pipelines_path) / f"{pipeline_name}.meta.json"
            meta_path.write_text(
                json.dumps(binding, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )


def load_pipelines(
    trained_pipelines_path: str,
    *,
    experiment_context: ExperimentContext | None = None,
    require_binding: bool = False,
    pipeline_variant_ids: dict[str, str | None] | None = None,
) -> dict:
    """Carrega pipelines previamente salvos.

    Reconstroi pipelines de Deep Neural Network associando o arquivo ``.keras``
    ao ``.joblib``. Quando ``require_binding=True`` ou ``experiment_context`` é
    informado, exige o arquivo de vínculo ``.meta.json`` (esquema ``v6``) e
    valida compatibilidade usando ``pipeline_variant_ids`` (ou inferência pelo
    casamento mais longo quando omitido), rejeitando artefatos históricos sem
    vínculo com orientação clara.
    """
    trained_pipelines = {}
    
    if not os.path.exists(trained_pipelines_path):
        print(f"Caminho não encontrado: {trained_pipelines_path}")
        return trained_pipelines

    must_validate_binding = require_binding or experiment_context is not None
    explicit_vids = pipeline_variant_ids or {}

    for file_path in os.listdir(trained_pipelines_path):
        full_path = os.path.join(trained_pipelines_path, file_path)
        
        if os.path.isfile(full_path) and file_path.endswith('.joblib'):
            pipeline_name = file_path.split('.joblib')[0]
            if must_validate_binding:
                meta_path = Path(trained_pipelines_path) / f"{pipeline_name}.meta.json"
                if not meta_path.is_file():
                    raise ValueError(
                        f"Artefato histórico sem vínculo de experimento: '{pipeline_name}' "
                        f"em '{trained_pipelines_path}' não possui '{meta_path.name}'. "
                        "Não combine modelos antigos com novos rótulos v0005; re-treine "
                        "com prepare_data(use_v2=True) ou carregue sem vínculo apenas "
                        "para inspeção histórica."
                    )
                binding = json.loads(meta_path.read_text(encoding="utf-8"))
                validate_binding_structure(binding, source_name=meta_path.name)
                if experiment_context is not None:
                    expected_vid = _resolve_pipeline_variant_id(pipeline_name, explicit_vids)
                    if (
                        pipeline_name in explicit_vids
                        and expected_vid is None
                        and binding.get("variant_id") is not None
                    ):
                        raise ValueError(
                            f"Variante incompatível para '{pipeline_name}': modelo usa "
                            f"{binding.get('variant_id')!r}, esperado None (baseline)."
                        )
                    validate_model_binding(
                        binding,
                        experiment_context,
                        expected_variant_id=expected_vid,
                    )

            print(f"Carregando pipeline: {pipeline_name}")
            
            pipeline = joblib.load(full_path)
            
            if pipeline_name.startswith('Deep Neural Network'):
                keras_path = os.path.join(trained_pipelines_path, f'{pipeline_name}.keras')
                dnn_model = load_model(keras_path, compile=False)
                # Adiciona o modelo de volta ao último passo
                pipeline.steps[-1] = ('model', dnn_model)
                
            trained_pipelines[pipeline_name] = pipeline

    return trained_pipelines


EXTRA_RESIDUAL_COLUMNS = ("sigma_total", "tau", "phi_s2s", "phi_ss")


def save_experiments_results(
    experiments_dict: dict,
    filename: str,
    *,
    extra_metrics: dict[str, dict[str, float]] | None = None,
):
    """Salva os resultados dos experimentos em CSV (6 métricas clássicas e opcionais de resíduos).

    Espera que cada entrada de ``experiments_dict`` contenha 6 valores na ordem:
    ``test_rmse, r2, conf_interval_lower, conf_interval_upper, test_log_rmse, log_r2``.
    Quando ``extra_metrics`` é informado (mapeando ``model_name -> dict``),
    anexa as colunas ``sigma_total``, ``tau``, ``phi_s2s`` e ``phi_ss``.
    """
    df = pd.DataFrame.from_dict(
        experiments_dict,
        orient='index',
        columns=[
            'test_rmse',
            'r2',
            'conf_interval_lower',
            'conf_interval_upper',
            'test_log_rmse',
            'log_r2',
        ],
    )

    if extra_metrics is not None:
        for col in EXTRA_RESIDUAL_COLUMNS:
            df[col] = [
                extra_metrics.get(model_name, {}).get(col, np.nan)
                for model_name in df.index
            ]

    parent_dir = os.path.dirname(filename)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    df.to_csv(filename, index_label='model_name')
    print(f"Resultados dos experimentos salvos em: {filename}")


def load_experiments_results(filename: str) -> dict:
    """Carrega os resultados dos experimentos de um arquivo CSV."""
    if os.path.exists(filename):
        df = pd.read_csv(filename, index_col='model_name')
        return df.T.to_dict('list')
    return {}
