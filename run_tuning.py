"""Script de execução para busca de hiperparâmetros (Hyperparameter Tuning).

Objetivo
--------
Isolar a etapa de otimização de hiperparâmetros (Random Forest, XGBoost e
Deep Neural Network) utilizando exclusivamente a preparação compartilhada no
contrato PSA v2 (``publicacoes_psa/v0005`` por padrão), com ``gcmt_mw`` como
magnitude da análise e ``seismic_id`` como identidade de Evento nos grupos de
validação cruzada (``GroupKFold``).

Pré-requisitos e entradas
-------------------------
- Catálogo PGA (padrão: ``config.RAW_EARTHQUAKES_PGA_PATH``) e diretório da
  publicação PSA v2 (padrão: ``config.DEFAULT_PSA_V2_DIR`` = ``publicacoes_psa/v0005``).
- Os dados são carregados e preparados via ``data_preparation.prepare_data(use_v2=True, ...)``,
  compartilhando o protocolo estratificado por ``gcmt_mw`` em estações
  conhecidas (``known_stations_mw_stratified_v3``, com cobertura dos extremos
  globais de ``gcmt_mw`` no treino pré-LOF em escopo de interpolação em
  magnitude), política de LOF (desativada por padrão via
  ``config.USE_LOF_OUTLIER_REMOVAL = False``, ADR 0007, com sobrescrita opcional
  em ``prep_config["use_lof"]``) e perfis/clusters exclusivos de treino
  do fluxo principal (``main.py``). Consulte o guia canônico em
  ``data_preparation.py`` (e o ADR 0004) para detalhes do protocolo, restrições
  e critérios lexicográficos.

Como executar
-------------
.. code-block:: bash

    # Otimizar XGBoost base (sem clusters) com 100 tentativas
    python run_tuning.py --model xgb --trials 100

    # Otimizar Random Forest base com 500 tentativas (padrão)
    python run_tuning.py --model rf

    # Otimizar DNN base com 30 tentativas
    python run_tuning.py --model dnn --trials 30

    # Otimizar XGBoost com uma variante específica de codificação de sítio (PSA ou soil_class)
    python run_tuning.py --model xgb --variant wpca_spectral_means
    python run_tuning.py --model xgb --variant soil_class

    # Otimizar XGBoost em lote para um modo de codificação espectral ou todas as 10 variantes
    python run_tuning.py --model xgb --encoding wpca
    python run_tuning.py --model xgb --encoding soil_class
    python run_tuning.py --model xgb --encoding all

    # Alias retrocompatível por --cluster
    python run_tuning.py --model xgb --cluster clusters_spectral_means
    python run_tuning.py --model xgb --cluster soil_class
    python run_tuning.py --model xgb --cluster all

Argumentos
----------
--model    : (Obrigatório) ``rf``, ``xgb`` ou ``dnn``.
--trials   : (Opcional) Número máximo de iterações. Padrão: 200 para RF/XGB, 50 para DNN.
--encoding : (Opcional) ``none``, ``hard_kmeans``, ``kmeans_dist``, ``wpca``, ``soil_class`` ou ``all``.
--variant  : (Opcional) Identificador de variante canônica (``clusters_<rep>``, ``kmeans_dist_<rep>``, ``wpca_<rep>`` ou ``soil_class``).
--cluster  : (Opcional) Alias retrocompatível para ``none``, ``all`` ou um ``variant_id`` (padrão: ``none``).

Saída e efeitos observáveis
---------------------------
Grava ``tuning_results_<modelo>[_<variant_id>].json`` em ``config.RESULTS_DIR`` com
``objective_metric`` igual a ``"neg_log_rmse"``, ``best_score_neg_log_rmse`` e
``best_params``. Com ``--encoding all`` (ou ``--cluster all``), grava incrementalmente
um arquivo JSON para cada uma das 10 variantes canônicas de sítio (9 espectrais +
``soil_class``, sem gerar o arquivo base), sobrescrevendo apenas os arquivos das
variantes executadas e interrompendo imediatamente (fail-fast) em caso de falha,
preservando os arquivos já concluídos.

Nota metodológica
-----------------
A otimização maximiza ``neg_root_mean_squared_error`` diretamente em ``log(PGA)``
(logaritmo natural), mantendo inalterados os espaços de busca e o protocolo de
LOF/clusters sobre o treino.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Callable

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import config
from data_preparation import format_preparation_summary, prepare_data
from modeling import get_variant_preprocessor, tune_dnn, tune_random_forest, tune_xgboost
from psa_v2 import (
    CANONICAL_SITE_VARIANT_IDS,
    SITE_ENCODING_MODES,
    SOIL_CLASS_VARIANT_ID,
    VARIANT_ID_TO_REP_MODE,
    SiteEncodingSpec,
)

_DEFAULT_TRIALS = {"rf": 200, "xgb": 200, "dnn": 50}
_VALID_ENCODINGS = ("none", *SITE_ENCODING_MODES, SOIL_CLASS_VARIANT_ID, "all")


def _resolve_tuning_targets(
    *,
    encoding: str | None,
    variant: str | None,
    cluster: str,
) -> tuple[str, list[str] | None, bool]:
    """Resolve o alvo de preparação, as variantes a otimizar e o modo de execução.

    Retorna ``(prepare_target, target_variants, is_batch)``, onde:
    - ``prepare_target`` é o valor encaminhado a ``prepare_data(cluster_col=...)``
      (``'none'``, ``'all'``, ``'soil_class'`` ou um ``variant_id`` espectral);
    - ``target_variants`` é ``None`` no baseline ou a lista ordenada de ``variant_id``;
    - ``is_batch`` é ``True`` para ``encoding='all'``, ``encoding=<modo espectral>``
      sem ``variant`` ou ``cluster='all'``.

    ``variant`` e ``cluster`` (quando diferente de ``'none'``/``'all'``) devem
    ser compatíveis entre si e com ``encoding``; combinações conflitantes
    levantam ``ValueError``.
    """
    valid_clusters = ("none", "all", *CANONICAL_SITE_VARIANT_IDS)
    if not isinstance(cluster, str) or cluster not in valid_clusters:
        raise ValueError(
            f"Valor inválido para cluster: {cluster!r}. "
            f"Opções aceitas: {', '.join(valid_clusters)}."
        )

    if encoding is not None and (not isinstance(encoding, str) or encoding not in _VALID_ENCODINGS):
        raise ValueError(
            f"Valor inválido para encoding: {encoding!r}. "
            f"Opções aceitas: {', '.join(_VALID_ENCODINGS)}."
        )

    if variant is not None and (not isinstance(variant, str) or variant not in CANONICAL_SITE_VARIANT_IDS):
        raise ValueError(
            f"Variante inválida: {variant!r}. "
            f"Opções aceitas: {', '.join(CANONICAL_SITE_VARIANT_IDS)}."
        )

    if variant is not None and cluster != "none" and cluster != variant:
        raise ValueError(
            f"Combinação incompatível entre variant={variant!r} e cluster={cluster!r}."
        )

    explicit_variant = variant if variant is not None else (
        cluster if cluster in CANONICAL_SITE_VARIANT_IDS else None
    )

    if encoding is None:
        if explicit_variant is not None:
            return explicit_variant, [explicit_variant], False
        if cluster == "all":
            return "all", list(CANONICAL_SITE_VARIANT_IDS), True
        return "none", None, False

    if encoding == "none":
        if explicit_variant is not None or cluster == "all":
            raise ValueError(
                f"Combinação incompatível: encoding='none' não pode ser usado com "
                f"variant={explicit_variant or cluster!r}."
            )
        return "none", None, False

    if encoding == "all":
        if explicit_variant is not None:
            return explicit_variant, [explicit_variant], False
        return "all", list(CANONICAL_SITE_VARIANT_IDS), True

    if cluster == "all":
        raise ValueError(
            f"Combinação incompatível: encoding={encoding!r} não pode ser usado com cluster='all'."
        )

    if encoding == SOIL_CLASS_VARIANT_ID:
        if explicit_variant is not None and explicit_variant != SOIL_CLASS_VARIANT_ID:
            raise ValueError(
                f"Combinação incompatível: encoding={encoding!r} não contém a variante "
                f"{explicit_variant!r}."
            )
        return SOIL_CLASS_VARIANT_ID, [SOIL_CLASS_VARIANT_ID], False

    if explicit_variant is not None:
        if explicit_variant not in VARIANT_ID_TO_REP_MODE:
            raise ValueError(
                f"Combinação incompatível: encoding={encoding!r} não contém a variante "
                f"{explicit_variant!r}."
            )
        _, variant_mode = VARIANT_ID_TO_REP_MODE[explicit_variant]
        if variant_mode != encoding:
            raise ValueError(
                f"Combinação incompatível: encoding={encoding!r} não contém a variante "
                f"{explicit_variant!r} (modo={variant_mode!r})."
            )
        return explicit_variant, [explicit_variant], False

    mode_variants = [
        vid for vid, (_, mode) in VARIANT_ID_TO_REP_MODE.items() if mode == encoding
    ]
    return "all", mode_variants, True


def _run_single_target_tuning(
    *,
    model: str,
    spec: SiteEncodingSpec | None,
    X_train: Any,
    y_train: Any,
    groups: Any,
    tuner_fn: Callable[..., Any],
    n_trials: int,
    random_state: int,
    results_dir: Path,
) -> dict[str, Any]:
    """Executa o tuning de um único alvo (``None`` para baseline ou ``SiteEncodingSpec``) e grava o JSON."""
    preprocessor = get_variant_preprocessor(spec)
    if spec is not None:
        output_suffix = f"_{model}_{spec.variant_id}"
        target_label = spec.variant_id
    else:
        output_suffix = f"_{model}"
        target_label = "none"

    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_dir / f"tuning_results{output_suffix}.json"

    print(
        f"\nIniciando busca de hiperparâmetros para: {model.upper()} "
        f"(Variante: {target_label} | Magnitude: {config.ANALYSIS_MAGNITUDE_COLUMN})"
    )
    print(f"Máximo de iterações definidas: {n_trials}")

    study = tuner_fn(
        X_train,
        y_train,
        groups,
        preprocessor,
        n_trials=n_trials,
        random_state=random_state,
    )
    results = {
        "objective_metric": "neg_log_rmse",
        "best_score_neg_log_rmse": study.best_value,
        "best_params": study.best_params,
    }

    if model == "dnn":
        print("\nMelhores parâmetros encontrados para o DNN:")
        print(results["best_params"])

    with results_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print("\nBusca finalizada com sucesso!")
    print(f"Os melhores hiperparâmetros foram salvos em: {results_file}")

    return {
        "results": results,
        "results_file": results_file,
    }


def run_tuning_flow(
    *,
    model: str,
    cluster: str = "none",
    encoding: str | None = None,
    variant: str | None = None,
    trials: int | None = None,
    pga_path: str | Path | None = None,
    psa_v2_dir: str | Path | None = None,
    prep_config: dict[str, Any] | None = None,
    results_dir: str | Path | None = None,
    random_state: int | None = None,
    tuners: dict[str, Callable[..., Any]] | None = None,
) -> dict[str, Any]:
    """Executa o fluxo de busca de hiperparâmetros sobre ``prepare_data(use_v2=True)``.

    Parâmetros
    ----------
    model:
        Identificador do modelo (``'rf'``, ``'xgb'`` ou ``'dnn'``).
    cluster:
        Alias retrocompatível para ``'none'`` (padrão), ``'all'`` ou um ``variant_id``.
    encoding:
        Filtro opcional de codificação (``'none'``, ``'hard_kmeans'``,
        ``'kmeans_dist'``, ``'wpca'``, ``'soil_class'`` ou ``'all'``).
    variant:
        Identificador específico de variante (``clusters_<rep>``,
        ``kmeans_dist_<rep>``, ``wpca_<rep>`` ou ``'soil_class'``).
    trials:
        Número máximo de iterações; quando omitido, usa o padrão do modelo.
    pga_path, psa_v2_dir, prep_config, random_state:
        Sobrescritas opcionais encaminhadas para ``prepare_data(use_v2=True)``
        (incluindo ``prep_config["use_lof"]`` como booleano estrito; padrão
        herdado de ``config.USE_LOF_OUTLIER_REMOVAL = False``, ADR 0007).
        Os arquivos ``tuning_results_*.json`` mantêm o formato atual sem
        registrar ou validar ``use_lof``.
    results_dir:
        Diretório onde ``tuning_results_<modelo>[_<variant_id>].json`` será gravado.
    tuners:
        Mapeamento opcional ``model -> callable`` substituto para testes de integração.

    Retorno
    -------
    dict[str, Any]
        Para chamadas unitárias (baseline ou variante específica), retorna
        ``{'prepared', 'results', 'results_file'}``. Para execuções em lote
        (``encoding='all'``, ``encoding=<modo>`` ou ``cluster='all'``), retorna
        ``{'prepared', 'runs'}``, com ``runs`` indexado por ``variant_id`` na
        ordem canônica.

    Exceções
    --------
    ValueError, FileNotFoundError, RuntimeError
        Levantadas para modelo/encoding/variante inválido, combinação
        incompatível, coluna ausente, falha na preparação ou ausência de ``train_df``.
    """
    if model not in _DEFAULT_TRIALS:
        raise ValueError(f"Modelo inválido para tuning: '{model}'.")

    prepare_target, target_variants, is_batch = _resolve_tuning_targets(
        encoding=encoding,
        variant=variant,
        cluster=cluster,
    )

    resolved_random_state = (
        config.RANDOM_STATE if random_state is None else random_state
    )
    resolved_results_dir = Path(results_dir or config.RESULTS_DIR)
    resolved_trials = trials if trials is not None else _DEFAULT_TRIALS[model]

    prepared = prepare_data(
        cluster_col=prepare_target,
        pga_path=pga_path,
        psa_v2_dir=psa_v2_dir,
        random_state=resolved_random_state,
        use_v2=True,
        prep_config=prep_config,
    )
    if prepared.train_df is None:
        raise ValueError("prepare_data(use_v2=True) não retornou train_df.")

    print(format_preparation_summary(prepared))

    df_train = prepared.train_df
    specs = prepared.site_encoding_specs or {}
    if target_variants is not None:
        missing_specs = [vid for vid in target_variants if vid not in specs]
        if missing_specs:
            raise ValueError(
                "Variante(s) ausente(s) na preparação: "
                f"{', '.join(missing_specs)}."
            )
        missing_cols = [
            col
            for vid in target_variants
            for col in specs[vid].feature_cols
            if col not in df_train.columns
        ]
        if missing_cols:
            raise ValueError(
                "Coluna(s) de codificação ausente(s) no conjunto de treino preparado: "
                f"{', '.join(missing_cols)}."
            )

    X_train = df_train.drop(columns=["peak_ground_acceleration"])
    y_train = df_train["peak_ground_acceleration"]
    groups = df_train["seismic_id"]

    tuner_map = tuners or {
        "rf": tune_random_forest,
        "xgb": tune_xgboost,
        "dnn": tune_dnn,
    }
    tuner_fn = tuner_map[model]

    if is_batch and target_variants is not None:
        runs = {
            vid: _run_single_target_tuning(
                model=model,
                spec=specs[vid],
                X_train=X_train,
                y_train=y_train,
                groups=groups,
                tuner_fn=tuner_fn,
                n_trials=resolved_trials,
                random_state=resolved_random_state,
                results_dir=resolved_results_dir,
            )
            for vid in target_variants
        }
        return {
            "prepared": prepared,
            "runs": runs,
        }

    single_spec = specs[target_variants[0]] if target_variants is not None else None
    single_run = _run_single_target_tuning(
        model=model,
        spec=single_spec,
        X_train=X_train,
        y_train=y_train,
        groups=groups,
        tuner_fn=tuner_fn,
        n_trials=resolved_trials,
        random_state=resolved_random_state,
        results_dir=resolved_results_dir,
    )
    return {
        "prepared": prepared,
        **single_run,
    }


def main() -> None:
    """Ponto de entrada CLI para busca de hiperparâmetros."""
    parser = argparse.ArgumentParser(
        description="Executa a busca de hiperparâmetros por modelo."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["rf", "xgb", "dnn"],
        help="Modelo para otimizar: 'rf', 'xgb' ou 'dnn'",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Número de iterações máximas (Padrão: 500 para RF/XGB, 100 para DNN)",
    )
    parser.add_argument(
        "--encoding",
        type=str,
        default=None,
        choices=list(_VALID_ENCODINGS),
        help=(
            "Modo de codificação de sítio ('none', 'hard_kmeans', "
            "'kmeans_dist', 'wpca', 'soil_class' ou 'all')"
        ),
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        choices=list(CANONICAL_SITE_VARIANT_IDS),
        help="Variante específica de codificação de sítio para otimizar",
    )
    parser.add_argument(
        "--cluster",
        type=str,
        default="none",
        choices=["none", "all"] + list(CANONICAL_SITE_VARIANT_IDS),
        help=(
            "Alias retrocompatível: variante/coluna de cluster, 'soil_class', "
            "'all' para todas as 10 variantes ou 'none' para modelo base (padrão: 'none')"
        ),
    )
    args = parser.parse_args()

    flow_kwargs: dict[str, Any] = {
        "model": args.model,
        "cluster": args.cluster,
        "trials": args.trials,
    }
    if args.encoding is not None:
        flow_kwargs["encoding"] = args.encoding
    if args.variant is not None:
        flow_kwargs["variant"] = args.variant

    run_tuning_flow(**flow_kwargs)


if __name__ == "__main__":
    main()
