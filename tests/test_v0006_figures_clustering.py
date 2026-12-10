"""Testes Seam 3 (v6): diagnósticos wPCA, gerador de figuras v6 e comparação de codificações."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from test_v0005_figures_clustering import (
    _StubWorldGDF,
    _make_cluster_analysis_fixture,
    _make_figures_fixture,
)


def test_cluster_analysis_v6_operates_on_three_profiles_and_generates_wpca_scree(
    tmp_path: Path,
):
    """Seam 3: run_cluster_analysis_flow opera nos 3 perfis ativos, gera wpca_scree_<rep>.png e retorna wpca_explained_variance."""
    import run_cluster_analysis as rca

    pga_path, psa_dir, cfg = _make_cluster_analysis_fixture(tmp_path / "pub")
    # Remove spectral_vert_means da config do fixture para refletir o contrato v6
    cfg["k_values"] = {
        "spectral_coefs": 2,
        "spectral_means": 2,
        "spectral_horiz_means": 2,
    }

    scree_calls: list[dict[str, Any]] = []

    def spy_scree(
        df_train_mean: pd.DataFrame,
        title: str,
        output_path: str | Path,
        *,
        k_configured: int,
        max_components: int = 15,
    ) -> list[float]:
        scree_calls.append(
            {
                "title": title,
                "output_path": Path(output_path),
                "k_configured": k_configured,
                "max_components": max_components,
                "n_periods": len(df_train_mean.index),
                "n_stations": len(df_train_mean.columns),
            }
        )
        return rca.plot_wpca_scree(
            df_train_mean,
            title,
            output_path,
            k_configured=k_configured,
            max_components=max_components,
        )

    results_dir = tmp_path / "rca_results"
    res = rca.run_cluster_analysis_flow(
        pga_path=pga_path,
        psa_v2_dir=psa_dir,
        prep_config=cfg,
        results_dir=results_dir,
        random_state=42,
        k_range=range(2, 4),
        silhouette_ks=[2],
        metrics_plot_fn=lambda *a, **kw: (2, 2),
        silhouette_plot_fn=lambda *a, **kw: None,
        scree_plot_fn=spy_scree,
    )

    assert set(res["prepared"].profiles.keys()) == {
        "spectral_coefs",
        "spectral_means",
        "spectral_horiz_means",
    }
    assert "wpca_explained_variance" in res
    assert set(res["wpca_explained_variance"].keys()) == {
        "spectral_coefs",
        "spectral_means",
        "spectral_horiz_means",
    }
    assert len(scree_calls) == 3
    for rep in ("spectral_coefs", "spectral_means", "spectral_horiz_means"):
        assert (results_dir / f"wpca_scree_{rep}.png").is_file()
    assert not (results_dir / "wpca_scree_spectral_vert_means.png").exists()
    for call in scree_calls:
        assert call["k_configured"] == 2
        assert call["max_components"] == 15


def test_figures_v6_fig05_layout_1x3_and_no_fig10(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Seam 3: fig_05 usa layout 1x3 com 3 perfis ativos e fig_10 é removida."""
    import matplotlib.pyplot as plt

    from data_preparation import prepare_data
    import generate_figures as gf
    from psa_v2 import load_and_validate_psa_v2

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
        prep_config=cfg,
    )
    psa_bundle = load_and_validate_psa_v2(psa_dir)

    captured_fig5: dict[str, Any] = {}
    orig_savefig = plt.savefig

    def spy_savefig(fname, *args, **kwargs):
        if Path(fname).name == "fig_05_vetores_pre_processamento.png":
            fig = plt.gcf()
            axes = fig.get_axes()
            captured_fig5["n_axes"] = len(axes)
            captured_fig5["titles"] = [ax.get_title() for ax in axes]
            captured_fig5["xlabels"] = [ax.get_xlabel() for ax in axes]
            captured_fig5["ylabels"] = [ax.get_ylabel() for ax in axes]
        return orig_savefig(fname, *args, **kwargs)

    monkeypatch.setattr(plt, "savefig", spy_savefig)

    figures_dir = tmp_path / "figures"
    gf.plot_psa_signals(
        psa_bundle,
        prepared.profiles,
        eligible_df=prepared.eligible_df,
        support_counts=prepared.support_counts,
        figures_dir=figures_dir,
    )
    # SilhouetteVisualizer (K=2..5) exige ao menos 6 estações
    six_station_profiles = {
        rep: pd.DataFrame(
            {
                "STA1": [-0.5, 0.0, 0.4, 0.8],
                "STA2": [0.8, 0.4, 0.0, -0.5],
                "STA3": [-0.2, 0.6, 0.6, -0.2],
                "STA4": [0.1, -0.3, 0.2, 0.5],
                "STA5": [-0.4, -0.1, 0.3, 0.6],
                "STA6": [0.6, 0.2, -0.2, -0.4],
            },
            index=[0.1, 0.2, 0.5, 2.0],
        )
        for rep in ("spectral_means", "spectral_coefs", "spectral_horiz_means")
    }
    gf.plot_clustering_results(
        six_station_profiles,
        k_values={"spectral_coefs": 3, "spectral_means": 4, "spectral_horiz_means": 2},
        cluster_maps=None,
        random_state=42,
        figures_dir=figures_dir,
    )

    assert captured_fig5["n_axes"] == 3
    assert len(captured_fig5["titles"]) == 3
    assert all(lbl == "Period (s)" for lbl in captured_fig5["xlabels"])
    assert captured_fig5["ylabels"] == [
        "ln(H/V)",
        "ln(PSA) Site Residual (δS2S)",
        "ln(PSA) Site Residual (δS2S)",
    ]
    assert (figures_dir / "fig_06_silhouette_spectral_means.png").is_file()
    assert (figures_dir / "fig_07_kmeans_spectral_means.png").is_file()
    assert (figures_dir / "fig_08_kmeans_spectral_coefs.png").is_file()
    assert (figures_dir / "fig_09_kmeans_spectral_horiz_means.png").is_file()
    assert not (figures_dir / "fig_10_kmeans_spectral_vert_means.png").exists()


def test_figures_v6_fig14_no_double_exp_and_regression_uses_predict_linear_pga(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Seam 3: fig_14 evita dupla exponencial em TTR e plot_regression_results usa predict_linear_pga (incl. DNN)."""
    import matplotlib.pyplot as plt
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.dummy import DummyRegressor
    from sklearn.pipeline import Pipeline

    import config
    from data_preparation import prepare_data
    import generate_figures as gf
    from modeling import get_preprocessor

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
        prep_config=cfg,
    )

    # Pipeline TTR retorna PGA linear diretamente (não ln(PGA))
    ttr_pipe = Pipeline(
        [
            (
                "preprocessor",
                get_preprocessor(
                    num_attributes=config.V2_MODEL_NUM_FEATURES,
                    cat_attributes=["clusters_spectral_horiz_means"],
                ),
            ),
            (
                "model",
                TransformedTargetRegressor(
                    regressor=DummyRegressor(strategy="constant", constant=np.log(25.0)),
                    func=np.log,
                    inverse_func=np.exp,
                ),
            ),
        ]
    )
    ttr_pipe.fit(prepared.train_df, prepared.train_df["peak_ground_acceleration"])

    # Pipeline estilo DNN retorna ln(PGA) diretamente
    dnn_pipe = Pipeline(
        [
            (
                "preprocessor",
                get_preprocessor(num_attributes=config.V2_MODEL_NUM_FEATURES),
            ),
            ("model", DummyRegressor(strategy="constant", constant=np.log(25.0))),
        ]
    )
    dnn_pipe.fit(prepared.train_df, np.log(prepared.train_df["peak_ground_acceleration"]))

    captured_fig14_heights: list[float] = []
    captured_scatter_y: dict[str, np.ndarray] = {}
    orig_savefig = plt.savefig

    def spy_savefig(fname, *args, **kwargs):
        name = Path(fname).name
        if name == "fig_14_simulacao_pga_cluster.png":
            fig = plt.gcf()
            for patch in fig.get_axes()[0].patches:
                captured_fig14_heights.append(float(patch.get_height()))
        elif name in ("fig_11_scatter_baseline.png", "fig_12_scatter_com_cluster_horiz.png"):
            fig = plt.gcf()
            collections = fig.get_axes()[0].collections
            if collections:
                offsets = collections[0].get_offsets()
                captured_scatter_y[name] = np.asarray(offsets[:, 1], dtype=float)
        return orig_savefig(fname, *args, **kwargs)

    monkeypatch.setattr(plt, "savefig", spy_savefig)

    figures_dir = tmp_path / "figures"
    gf.plot_regionalization_and_simulation(
        prepared.eligible_df.assign(
            clusters_spectral_horiz_means=0
        ),
        prepared.test_df,
        {"Random Forest with PSA clusters_spectral_horiz_means": ttr_pipe},
        _StubWorldGDF(),
        k_values=cfg["k_values"],
        figures_dir=figures_dir,
    )

    assert len(captured_fig14_heights) == 2
    # Sem dupla exponencial: deve ser ~25.0, e nunca exp(25.0) ~ 7.2e10
    np.testing.assert_allclose(captured_fig14_heights, [25.0, 25.0], rtol=1e-5)

    # Verifica que predict_linear_pga trata DNN (ln(PGA)) e TTR (PGA linear) corretamente
    gf.plot_regression_results(
        prepared.test_df,
        {
            "Random Forest": ttr_pipe,
            "Random Forest with PSA clusters_spectral_horiz_means": ttr_pipe,
        },
        figures_dir=figures_dir,
    )
    np.testing.assert_allclose(
        captured_scatter_y["fig_11_scatter_baseline.png"],
        np.full(len(prepared.test_df), np.log(25.0)),
        rtol=1e-5,
    )

    # Testa diretamente predict_linear_pga com nome Deep Neural Network
    from evaluation import predict_linear_pga

    dnn_linear = predict_linear_pga("Deep Neural Network", dnn_pipe, prepared.test_df)
    np.testing.assert_allclose(dnn_linear, np.full(len(prepared.test_df), 25.0), rtol=1e-5)


def test_figures_v6_encoding_comparison_handler_runs_when_models_loaded_and_skips_when_false(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    """Seam 3: handler 'encoding_comparison' gera fig_15 e fig_16 quando load_models=True e omite com aviso quando load_models=False."""
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.dummy import DummyRegressor
    from sklearn.pipeline import Pipeline

    import config
    from data_preparation import build_experiment_context, prepare_data
    from evaluation import save_pipelines
    import generate_figures as gf
    from modeling import get_preprocessor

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
                ("preprocessor", get_preprocessor(num_attributes=num_cols, cat_attributes=cat_cols)),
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
        "Random Forest with PSA clusters_spectral_horiz_means": make_ttr_pipe(
            config.V2_MODEL_NUM_FEATURES, ["clusters_spectral_horiz_means"]
        ),
        "Random Forest with PSA kmeans_dist_spectral_horiz_means": make_ttr_pipe(
            config.V2_MODEL_NUM_FEATURES
            + list(prepared.site_encoding_specs["kmeans_dist_spectral_horiz_means"].feature_cols)
        ),
        "Random Forest with PSA wpca_spectral_horiz_means": make_ttr_pipe(
            config.V2_MODEL_NUM_FEATURES
            + list(prepared.site_encoding_specs["wpca_spectral_horiz_means"].feature_cols)
        ),
    }
    pipelines_dir = tmp_path / "pipelines"
    save_pipelines(pipelines_to_save, str(pipelines_dir), experiment_context=ctx)

    noop = lambda *args, **kwargs: None

    # 1. load_models=False -> omite encoding_comparison com aviso
    fig_dir_no_models = tmp_path / "figs_no_models"
    called_no_models: list[bool] = []
    gf.run_figures_pipeline(
        pga_path=pga_path,
        psa_v2_dir=psa_dir,
        prep_config=cfg,
        results_dir=tmp_path / "res_no_models",
        figures_dir=fig_dir_no_models,
        trained_pipelines_dir=pipelines_dir,
        random_state=42,
        world_gdf=_StubWorldGDF(),
        load_models=False,
        plot_handlers={
            "eda": noop,
            "psa": noop,
            "clustering": noop,
            "regression": noop,
            "regionalization": noop,
            "encoding_comparison": lambda *a, **kw: called_no_models.append(True),
        },
    )
    out_no_models = capsys.readouterr().out
    assert called_no_models == []
    assert "encoding_comparison" in out_no_models or "fig_15" in out_no_models
    assert not (fig_dir_no_models / "fig_15_comparacao_codificacoes_log_rmse.png").exists()
    assert not (fig_dir_no_models / "fig_16_comparacao_codificacoes_phi_s2s.png").exists()

    # 2. load_models=True -> executa plot_encoding_comparison padrão e gera fig_15 e fig_16
    fig_dir_loaded = tmp_path / "figs_loaded"
    gf.run_figures_pipeline(
        pga_path=pga_path,
        psa_v2_dir=psa_dir,
        prep_config=cfg,
        results_dir=tmp_path / "res_loaded",
        figures_dir=fig_dir_loaded,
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
    assert (fig_dir_loaded / "fig_15_comparacao_codificacoes_log_rmse.png").is_file()
    assert (fig_dir_loaded / "fig_16_comparacao_codificacoes_phi_s2s.png").is_file()


