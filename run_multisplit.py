"""Validação multi-split determinística em partições MILP distintas.

Objetivo
--------
Avaliar a estabilidade dos regressores, da variante de Classe de solo reportada
(``soil_class``) e das Codificações espectrais de estação em ``n_splits``
(padrão: ``5``) partições determinísticas distintas sob o protocolo MILP
``known_stations_mw_stratified_v3``, usando cortes de exclusão
(*no-good cuts*) para impedir repetição de conjuntos de Eventos de teste e
recalculando os três Perfis espectrais de estação e todas as codificações
exclusivamente no ``train_pre_lof_df`` de cada split (zero vazamento).

Pré-requisitos e entradas
-------------------------
- Catálogo PGA (padrão: ``config.RAW_EARTHQUAKES_PGA_PATH``) e publicação PSA v2
  (padrão: ``config.DEFAULT_PSA_V2_DIR`` = ``publicacoes_psa/v0005``).
- Opcionalmente, arquivos ``tuning_results_<modelo>[_<variant_id>].json`` já
  gerados no diretório de resultados para o split oficial (reutilizados quando
  ``use_tuned_params=True``, sem reexecutar Optuna dentro dos splits).

Como executar
-------------
.. code-block:: bash

    python run_multisplit.py --n-splits 5 --initial-seed 42

Ou programaticamente:

.. code-block:: python

    from run_multisplit import run_multisplit_validation

    result = run_multisplit_validation(n_splits=5, initial_seed=42)

Saída e efeitos observáveis
---------------------------
Grava no diretório de resultados (padrão: ``config.RESULTS_DIR``):
- ``multisplit_validation_per_split.csv`` com métricas e decomposição de
  resíduos (``sigma_total``, ``tau``, ``phi_s2s``, ``phi_ss``) por split e modelo.
- ``multisplit_validation_summary.csv`` com média e desvio-padrão amostral
  (``ddof=1``) entre splits por modelo e métrica.

Falhas relevantes
-----------------
- ``ValueError`` se ``n_splits < 1``, ``initial_seed < 0`` ou alguma variante em
  ``variants`` for desconhecida.
- ``RuntimeError`` se não existirem ``n_splits`` partições viáveis distintas
  sob as restrições duras do protocolo MILP (sem relaxar cobertura ou duplicar).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

import config
from data_preparation import prepare_data
from evaluation import (
    compute_regression_metrics,
    compute_residual_decomposition,
    predict_linear_pga,
)
from main import (
    _get_tuned_params,
    _resolve_suite_tuned_params,
    _train_regression_suite,
    _variant_name_suffix,
    set_global_seeds,
)
from modeling import get_variant_preprocessor
from psa_v2 import CANONICAL_SITE_VARIANT_IDS

METRIC_COLUMNS: tuple[str, ...] = (
    "test_rmse",
    "r2",
    "test_log_rmse",
    "log_r2",
    "sigma_total",
    "tau",
    "phi_s2s",
    "phi_ss",
)

PER_SPLIT_COLUMNS: list[str] = [
    "split_index",
    "seed",
    "test_events",
    "model_name",
    *METRIC_COLUMNS,
]


def _validate_multisplit_args(
    n_splits: int,
    initial_seed: int,
    variants: Sequence[str] | None,
) -> list[str]:
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 1:
        raise ValueError(
            f"'n_splits' deve ser um inteiro >= 1; recebido {n_splits!r}."
        )
    if (
        isinstance(initial_seed, bool)
        or not isinstance(initial_seed, int)
        or initial_seed < 0
    ):
        raise ValueError(
            f"'initial_seed' deve ser um inteiro >= 0; recebido {initial_seed!r}."
        )
    resolved_variants = (
        list(CANONICAL_SITE_VARIANT_IDS) if variants is None else list(variants)
    )
    unknown = [v for v in resolved_variants if v not in CANONICAL_SITE_VARIANT_IDS]
    if unknown:
        raise ValueError(
            f"Variante(s) desconhecida(s) em run_multisplit_validation: {', '.join(unknown)}."
        )
    return resolved_variants


def _train_single_split(
    df_train_clean: pd.DataFrame,
    df_test: pd.DataFrame,
    *,
    specs: dict[str, Any],
    resolved_variants: list[str],
    results_dir: Path,
    split_seed: int,
    train_fn: Callable[[pd.DataFrame, pd.DataFrame, Any, str, str | None], Pipeline]
    | None,
    use_tuned_params: bool,
) -> dict[str, Pipeline]:
    """Treina baseline e variantes selecionadas em um único split isolado."""
    trained_pipelines: dict[str, Pipeline] = {}
    experiments: dict[str, list[float]] = {}

    def _empty_params() -> dict[str, dict[str, Any]]:
        return {"rf": {}, "xgb": {}, "dnn": {}}

    if use_tuned_params and train_fn is None:
        base_params = {
            model_key: _get_tuned_params(model_key, results_dir)
            for model_key in ("rf", "xgb", "dnn")
        }
    else:
        base_params = _empty_params()

    preprocessor_base = get_variant_preprocessor(None)
    if train_fn is not None:
        trained_pipelines["Base Surrogate"] = train_fn(
            df_train_clean, df_test, preprocessor_base, "Base Surrogate", None
        )
    else:
        _train_regression_suite(
            df_train_clean,
            df_test,
            preprocessor_base,
            name_suffix="",
            rf_params=base_params["rf"],
            xgb_params=base_params["xgb"],
            dnn_params=base_params["dnn"],
            random_state=split_seed,
            experiments=experiments,
            trained_pipelines=trained_pipelines,
        )

    for variant_id in resolved_variants:
        spec = specs.get(variant_id)
        if spec is None or any(
            col not in df_train_clean.columns for col in spec.feature_cols
        ):
            continue

        preprocessor_variant = get_variant_preprocessor(spec)
        suffix = _variant_name_suffix(variant_id)
        if train_fn is not None:
            model_name = f"Surrogate{suffix}"
            trained_pipelines[model_name] = train_fn(
                df_train_clean,
                df_test,
                preprocessor_variant,
                model_name,
                variant_id,
            )
            continue

        var_params = (
            _resolve_suite_tuned_params(variant_id, results_dir, base_params)
            if use_tuned_params
            else _empty_params()
        )
        _train_regression_suite(
            df_train_clean,
            df_test,
            preprocessor_variant,
            name_suffix=suffix,
            rf_params=var_params["rf"],
            xgb_params=var_params["xgb"],
            dnn_params=var_params["dnn"],
            random_state=split_seed,
            experiments=experiments,
            trained_pipelines=trained_pipelines,
        )

    return trained_pipelines


def _build_summary_df(per_split_df: pd.DataFrame) -> pd.DataFrame:
    """Agrega média e desvio-padrão amostral (ddof=1) por modelo entre splits."""
    summary_rows: list[dict[str, Any]] = []
    for model_name, grp in per_split_df.groupby("model_name", sort=False):
        row: dict[str, Any] = {
            "model_name": model_name,
            "n_splits": int(len(grp)),
        }
        for col in METRIC_COLUMNS:
            values = pd.to_numeric(grp[col], errors="coerce")
            row[f"{col}_mean"] = float(values.mean())
            row[f"{col}_std"] = float(values.std(ddof=1))
        summary_rows.append(row)

    summary_cols = ["model_name", "n_splits"] + [
        f"{col}_{stat}" for col in METRIC_COLUMNS for stat in ("mean", "std")
    ]
    return pd.DataFrame(summary_rows, columns=summary_cols)


def run_multisplit_validation(
    *,
    n_splits: int = 5,
    initial_seed: int = 42,
    variants: Sequence[str] | None = None,
    results_dir: str | Path | None = None,
    pga_path: str | Path | None = None,
    psa_v2_dir: str | Path | None = None,
    prep_config: dict[str, Any] | None = None,
    train_fn: Callable[[pd.DataFrame, pd.DataFrame, Any, str, str | None], Pipeline]
    | None = None,
    use_tuned_params: bool = True,
) -> dict[str, Any]:
    """Executa validação multi-split determinística em ``n_splits`` partições MILP.

    Parâmetros
    ----------
    n_splits:
        Quantidade de partições MILP distintas a gerar e avaliar (padrão: ``5``).
    initial_seed:
        Semente do split 1 (que reproduz exatamente o split oficial); os splits
        subsequentes utilizam ``initial_seed + (split_index - 1)``.
    variants:
        Lista opcional de ``variant_id`` avaliadas além do baseline (padrão:
        todas as dez variantes canônicas de ``CANONICAL_SITE_VARIANT_IDS``,
        incluindo ``soil_class``).
    results_dir:
        Diretório onde são gravados ``multisplit_validation_per_split.csv`` e
        ``multisplit_validation_summary.csv`` (padrão: ``config.RESULTS_DIR``).
    pga_path, psa_v2_dir, prep_config:
        Sobrescritas opcionais encaminhadas para ``prepare_data(use_v2=True)``.
    train_fn:
        Treinador substituto opcional ``(df_train, df_test, preprocessor, model_name, variant_id) -> Pipeline``
        para testes em fixtures sintéticas.
    use_tuned_params:
        Quando ``True`` (padrão), reutiliza hiperparâmetros tunados já salvos
        em ``results_dir`` (com fallback aos defaults), sem reexecutar Optuna.

    Retorno
    -------
    dict[str, Any]
        Dicionário contendo ``per_split_df``, ``summary_df``,
        ``per_split_path``, ``summary_path`` e ``splits``.
    """
    resolved_variants = _validate_multisplit_args(n_splits, initial_seed, variants)
    resolved_results_dir = Path(results_dir or config.RESULTS_DIR)
    resolved_results_dir.mkdir(parents=True, exist_ok=True)

    excluded_test_event_sets: list[frozenset[str]] = []
    per_split_rows: list[dict[str, Any]] = []
    split_records: list[dict[str, Any]] = []

    for split_index in range(1, n_splits + 1):
        split_seed = initial_seed + (split_index - 1)
        set_global_seeds(split_seed)

        split_prep_cfg = dict(prep_config or {})
        if excluded_test_event_sets:
            split_prep_cfg["excluded_test_event_sets"] = list(excluded_test_event_sets)

        prepared = prepare_data(
            cluster_col="all",
            pga_path=pga_path,
            psa_v2_dir=psa_v2_dir,
            random_state=split_seed,
            use_v2=True,
            prep_config=split_prep_cfg,
        )
        if (
            prepared.train_df is None
            or prepared.test_df is None
            or prepared.train_pre_lof_df is None
        ):
            raise ValueError(
                "prepare_data(use_v2=True, cluster_col='all') não retornou split completo."
            )

        df_train_clean = prepared.train_df
        df_test = prepared.test_df
        test_event_ids = sorted(
            df_test["seismic_id"].astype(str).str.strip().unique().tolist()
        )
        test_event_frozenset = frozenset(test_event_ids)
        excluded_test_event_sets.append(test_event_frozenset)

        print(
            f"\n[Multi-Split {split_index}/{n_splits}] seed={split_seed} | "
            f"test_events={len(test_event_ids)} | "
            f"train_rows={len(df_train_clean)} | test_rows={len(df_test)}"
        )

        trained_pipelines = _train_single_split(
            df_train_clean,
            df_test,
            specs=prepared.site_encoding_specs or {},
            resolved_variants=resolved_variants,
            results_dir=resolved_results_dir,
            split_seed=split_seed,
            train_fn=train_fn,
            use_tuned_params=use_tuned_params,
        )

        y_true = df_test["peak_ground_acceleration"]
        seismic_ids = df_test["seismic_id"]
        station_keys = df_test["station_key"]
        test_events_str = ";".join(test_event_ids)

        for model_name, pipeline in trained_pipelines.items():
            preds = predict_linear_pga(model_name, pipeline, df_test)
            test_rmse, r2, _ci_low, _ci_high, test_log_rmse, log_r2 = (
                compute_regression_metrics(y_true, preds)
            )
            decomp = compute_residual_decomposition(
                y_true, preds, seismic_ids, station_keys
            )
            per_split_rows.append(
                {
                    "split_index": split_index,
                    "seed": split_seed,
                    "test_events": test_events_str,
                    "model_name": model_name,
                    "test_rmse": float(test_rmse),
                    "r2": float(r2),
                    "test_log_rmse": float(test_log_rmse),
                    "log_r2": float(log_r2),
                    "sigma_total": float(decomp["sigma_total"]),
                    "tau": float(decomp["tau"]),
                    "phi_s2s": float(decomp["phi_s2s"]),
                    "phi_ss": float(decomp["phi_ss"]),
                }
            )

        split_records.append(
            {
                "split_index": split_index,
                "seed": split_seed,
                "test_event_ids": test_event_ids,
                "prepared": prepared,
            }
        )

    per_split_df = pd.DataFrame(per_split_rows, columns=PER_SPLIT_COLUMNS)
    summary_df = _build_summary_df(per_split_df)

    per_split_path = resolved_results_dir / "multisplit_validation_per_split.csv"
    summary_path = resolved_results_dir / "multisplit_validation_summary.csv"
    per_split_df.to_csv(per_split_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print(f"\nMulti-split salvo em:\n  - {per_split_path}\n  - {summary_path}")
    return {
        "per_split_df": per_split_df,
        "summary_df": summary_df,
        "per_split_path": per_split_path,
        "summary_path": summary_path,
        "splits": split_records,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validação multi-split determinística em partições MILP distintas."
    )
    parser.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Número de partições MILP distintas (padrão: 5).",
    )
    parser.add_argument(
        "--initial-seed",
        type=int,
        default=config.RANDOM_STATE,
        help=f"Semente inicial do split 1 (padrão: {config.RANDOM_STATE}).",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Lista opcional de variant_id a avaliar além do baseline.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Diretório de saída dos CSVs (padrão: config.RESULTS_DIR).",
    )
    parser.add_argument(
        "--pga-path",
        type=Path,
        default=None,
        help="Caminho opcional do catálogo PGA.",
    )
    parser.add_argument(
        "--psa-v2-dir",
        type=Path,
        default=None,
        help="Diretório opcional da publicação PSA v2.",
    )
    parser.add_argument(
        "--no-tuned-params",
        action="store_true",
        help="Ignora JSONs de tuning e usa apenas defaults dos construtores.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Ponto de entrada CLI para a validação multi-split."""
    args = _parse_args(argv)
    run_multisplit_validation(
        n_splits=args.n_splits,
        initial_seed=args.initial_seed,
        variants=args.variants,
        results_dir=args.results_dir,
        pga_path=args.pga_path,
        psa_v2_dir=args.psa_v2_dir,
        use_tuned_params=not args.no_tuned_params,
    )


if __name__ == "__main__":
    main()
