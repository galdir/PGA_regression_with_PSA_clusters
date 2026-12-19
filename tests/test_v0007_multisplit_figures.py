"""Testes v7: validação multi-split e figuras comparativas (fig_15/fig_16) com soil_class."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from test_v0005_training_tuning import _make_training_fixture


def _surrogate_train_fn(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    preprocessor: Any,
    model_name: str,
    variant_id: str | None,
) -> Pipeline:
    del df_test, model_name, variant_id
    pipe = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", DummyRegressor(strategy="mean")),
        ]
    )
    pipe.fit(df_train, df_train["peak_ground_acceleration"])
    return pipe


def test_multisplit_default_variants_include_soil_class_and_consolidate_csvs(
    tmp_path: Path,
) -> None:
    """run_multisplit_validation inclui soil_class por padrão e consolida métricas e resíduos."""
    from psa_v2 import CANONICAL_SITE_VARIANT_IDS, SOIL_CLASS_VARIANT_ID
    from run_multisplit import run_multisplit_validation

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    results_dir = tmp_path / "results_multisplit_v7"

    out = run_multisplit_validation(
        n_splits=2,
        initial_seed=42,
        variants=None,
        results_dir=results_dir,
        pga_path=pga_path,
        psa_v2_dir=psa_dir,
        prep_config=cfg,
        train_fn=_surrogate_train_fn,
        use_tuned_params=False,
    )

    per_split_df = pd.read_csv(results_dir / "multisplit_validation_per_split.csv")
    summary_df = pd.read_csv(results_dir / "multisplit_validation_summary.csv")

    assert SOIL_CLASS_VARIANT_ID in CANONICAL_SITE_VARIANT_IDS
    # 1 baseline + 10 variantes canônicas (9 PSA + soil_class) = 11 modelos por split
    expected_models = 1 + len(CANONICAL_SITE_VARIANT_IDS)
    assert len(per_split_df) == expected_models * 2
    assert "Surrogate with reported soil_class" in set(per_split_df["model_name"])
    assert "Surrogate with PSA soil_class" not in set(per_split_df["model_name"])
    assert "Surrogate with reported soil_class" in set(summary_df["model_name"])

    soil_rows = per_split_df.loc[
        per_split_df["model_name"] == "Surrogate with reported soil_class"
    ]
    summary_row = summary_df.loc[
        summary_df["model_name"] == "Surrogate with reported soil_class"
    ].iloc[0]
    assert np.isclose(summary_row["test_log_rmse_mean"], soil_rows["test_log_rmse"].mean())
    assert np.isclose(summary_row["phi_s2s_std"], soil_rows["phi_s2s"].std(ddof=1))
    assert "per_split_df" in out and "summary_df" in out


def test_multisplit_loads_soil_class_tuned_params_when_enabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Com use_tuned_params=True, _train_single_split usa tuning_results_<modelo>_soil_class.json."""
    import run_multisplit as rm

    results_dir = tmp_path / "results_tuned"
    results_dir.mkdir(parents=True, exist_ok=True)
    for model_key, marker_value in (("rf", 111), ("xgb", 222), ("dnn", 333)):
        payload = {
            "objective_metric": "neg_log_rmse",
            "best_score_neg_log_rmse": -0.5,
            "best_params": {"marker": marker_value},
        }
        (results_dir / f"tuning_results_{model_key}_soil_class.json").write_text(
            json.dumps(payload), encoding="utf-8"
        )

    captured_calls: list[dict[str, Any]] = []

    def fake_train_suite(
        df_train,
        df_test,
        preprocessor,
        *,
        name_suffix,
        rf_params,
        xgb_params,
        dnn_params,
        random_state,
        experiments,
        trained_pipelines,
    ):
        del df_train, df_test, preprocessor, random_state, experiments, trained_pipelines
        captured_calls.append(
            {
                "name_suffix": name_suffix,
                "rf_params": rf_params,
                "xgb_params": xgb_params,
                "dnn_params": dnn_params,
            }
        )

    monkeypatch.setattr(rm, "_train_regression_suite", fake_train_suite)

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path / "pub")
    from data_preparation import prepare_data
    from psa_v2 import SOIL_CLASS_VARIANT_ID

    prepared = prepare_data(
        cluster_col="all",
        pga_path=pga_path,
        psa_v2_dir=psa_dir,
        random_state=42,
        use_v2=True,
        prep_config=cfg,
    )
    rm._train_single_split(
        prepared.train_df,
        prepared.test_df,
        specs=prepared.site_encoding_specs,
        resolved_variants=[SOIL_CLASS_VARIANT_ID],
        results_dir=results_dir,
        split_seed=42,
        train_fn=None,
        use_tuned_params=True,
    )

    soil_call = [c for c in captured_calls if c["name_suffix"] == " with reported soil_class"]
    assert len(soil_call) == 1
    assert soil_call[0]["rf_params"] == {"marker": 111}
    assert soil_call[0]["xgb_params"] == {"marker": 222}
    assert soil_call[0]["dnn_params"] == {"marker": 333}


def test_generate_figures_fig15_and_fig16_render_reported_soil_between_baseline_and_psa(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fig_15 e fig_16 renderizam 'Reported Soil' entre 'Baseline (No Site)' e codificações espectrais."""
    import matplotlib.pyplot as plt

    import config
    from data_preparation import build_experiment_context, prepare_data
    from evaluation import save_pipelines
    import generate_figures as gf
    from modeling import get_preprocessor
    from test_v0005_figures_clustering import _StubWorldGDF, _make_figures_fixture

    pga_path, psa_dir, cfg = _make_figures_fixture(tmp_path / "pub")
    cfg["k_values"] = {
        "spectral_coefs": 2,
        "spectral_means": 2,
        "spectral_horiz_means": 2,
    }
    prepared = prepare_data(
        cluster_col="all",
        pga_path=pga_path,
        psa_v2_dir=psa_dir,
        random_state=42,
        use_v2=True,
        prep_config=cfg,
    )
    ctx = build_experiment_context(prepared)

    def make_ttr_pipe(num_cols, cat_cols=None):
        pipe = Pipeline(
            [
                (
                    "preprocessor",
                    get_preprocessor(num_attributes=num_cols, cat_attributes=cat_cols),
                ),
                (
                    "model",
                    TransformedTargetRegressor(
                        regressor=DummyRegressor(strategy="mean"),
                        func=np.log,
                        inverse_func=np.exp,
                    ),
                ),
            ]
        )
        pipe.fit(prepared.train_df, prepared.train_df["peak_ground_acceleration"])
        return pipe

    pipelines_to_save = {
        "Random Forest": make_ttr_pipe(config.V2_MODEL_NUM_FEATURES),
        "Random Forest with reported soil_class": make_ttr_pipe(
            config.V2_MODEL_NUM_FEATURES, ["soil_class"]
        ),
        "Random Forest with PSA clusters_spectral_horiz_means": make_ttr_pipe(
            config.V2_MODEL_NUM_FEATURES, ["clusters_spectral_horiz_means"]
        ),
        "Random Forest with PSA kmeans_dist_spectral_horiz_means": make_ttr_pipe(
            config.V2_MODEL_NUM_FEATURES
            + list(
                prepared.site_encoding_specs[
                    "kmeans_dist_spectral_horiz_means"
                ].feature_cols
            )
        ),
        "Random Forest with PSA wpca_spectral_horiz_means": make_ttr_pipe(
            config.V2_MODEL_NUM_FEATURES
            + list(
                prepared.site_encoding_specs["wpca_spectral_horiz_means"].feature_cols
            )
        ),
    }
    pipelines_dir = tmp_path / "pipelines"
    save_pipelines(pipelines_to_save, str(pipelines_dir), experiment_context=ctx)

    captured_legends: dict[str, list[str]] = {}
    orig_savefig = plt.savefig

    def spy_savefig(fname, *args, **kwargs):
        name = Path(fname).name
        if name in (
            "fig_15_comparacao_codificacoes_log_rmse.png",
            "fig_16_comparacao_codificacoes_phi_s2s.png",
        ):
            ax = plt.gcf().get_axes()[0]
            legend = ax.get_legend()
            captured_legends[name] = (
                [t.get_text() for t in legend.get_texts()] if legend is not None else []
            )
        return orig_savefig(fname, *args, **kwargs)

    monkeypatch.setattr(plt, "savefig", spy_savefig)

    noop = lambda *args, **kwargs: None
    figures_dir = tmp_path / "figures_v7"
    gf.run_figures_pipeline(
        pga_path=pga_path,
        psa_v2_dir=psa_dir,
        prep_config=cfg,
        results_dir=tmp_path / "res_v7",
        figures_dir=figures_dir,
        trained_pipelines_dir=pipelines_dir,
        random_state=42,
        world_gdf=_StubWorldGDF(),
        load_models=True,
        plot_handlers={
            "eda": noop,
            "psa": noop,
            "clustering": noop,
            "regression": noop,
            "regionalization": noop,
        },
    )

    expected_order = [
        "Baseline (No Site)",
        "Reported Soil",
        "Hard K-Means",
        "K-Means Dist",
        "wPCA",
    ]
    for fig_name in (
        "fig_15_comparacao_codificacoes_log_rmse.png",
        "fig_16_comparacao_codificacoes_phi_s2s.png",
    ):
        assert (figures_dir / fig_name).is_file()
        assert captured_legends[fig_name] == expected_order

