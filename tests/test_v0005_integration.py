"""Testes de integração completa após retirada dos CSVs PSA legados (v0005)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import config
from data_preparation import (
    assign_clusters_from_context,
    load_experiment_context,
    prepare_data,
    save_experiment_context,
)


REPO_ROOT = Path(__file__).resolve().parent.parent

SNAPSHOT_INPUT_PATHS = [
    REPO_ROOT / "earthquakes_pga.csv",
    REPO_ROOT / "publicacoes_psa" / "v0005" / "psa_manifest.json",
    REPO_ROOT / "publicacoes_psa" / "v0005" / "execution_report.json",
    REPO_ROOT / "publicacoes_psa" / "v0005" / "psa_records.csv",
    REPO_ROOT / "publicacoes_psa" / "v0005" / "psa_series.csv",
    REPO_ROOT / "publicacoes_psa" / "v0005" / "psa_spectra.csv",
    REPO_ROOT / "publicacoes_psa" / "v0005" / "psa_invalid_periods.csv",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_legacy_psa_csvs_and_config_removed():
    """Os dois CSVs PSA legados e a referência RAW_EARTHQUAKES_PSA_PATH foram removidos."""
    assert not (REPO_ROOT / "earthquakes_psa.csv").exists()
    assert not (REPO_ROOT / "earthquakes_psa_earthquakeid.csv").exists()
    assert not hasattr(config, "RAW_EARTHQUAKES_PSA_PATH")

    with pytest.raises(ValueError, match="removidos"):
        prepare_data(use_v2=False)


def test_v0005_snapshot_integrated_preparation_counts_split_profiles_and_hashes(
    tmp_path: Path,
):
    """Validação integrada do snapshot v0005: contagens, split, 380 períodos, hashes e persistência."""
    hashes_before = {str(p): _sha256(p) for p in SNAPSHOT_INPUT_PATHS}

    # Chamada padrão (sem precisar passar use_v2=True) usa publicacoes_psa/v0005
    prepared = prepare_data(cluster_col="all", random_state=config.RANDOM_STATE)

    # 1. Contagens do snapshot copiado (antes do LOF)
    counts = prepared.diagnostics["counts"]
    assert counts["catalog_records"] == 1687
    assert counts["records_with_mw"] == 1650
    assert counts["eligible_records"] == 1647
    assert counts["eligible_events"] == 72
    assert counts["eligible_stations"] == 149

    # 2. Exclusões identificadas com motivos
    assert len(prepared.exclusions_df) == 1687 - 1647
    assert {"record_id", "reasons", "fields"}.issubset(prepared.exclusions_df.columns)

    # 3. Split aprovado: 13 eventos de teste, 59 de treino, 329/1318 registros, estações conhecidas
    assert counts["test_events"] == 13
    assert counts["train_events"] == 59
    assert counts["test_records"] == 329
    assert counts["train_pre_lof_records"] == 1318
    assert counts["train_post_lof_records"] == len(prepared.train_df)
    assert counts["train_post_lof_records"] <= 1318
    assert len(prepared.train_pre_lof_df) == 1318
    assert len(prepared.test_df) == 329
    assert set(prepared.train_pre_lof_df["record_id"]).isdisjoint(
        set(prepared.test_df["record_id"])
    )
    assert len(prepared.train_pre_lof_df) + len(prepared.test_df) == 1647

    train_stations = set(prepared.train_pre_lof_df["station_key"].astype(str))
    test_stations = set(prepared.test_df["station_key"].astype(str))
    assert test_stations.issubset(train_stations)

    # 4. Suporte dos 380 períodos [0.1, 2.0] s e invariantes dos mapas de treino
    assert len(prepared.support_counts) == 380
    periods = pd.Index(prepared.support_counts.index).to_numpy(dtype=float)
    assert (periods >= 0.1).all()
    assert (periods <= 2.0).all()
    assert prepared.diagnostics["clustering"]["period_count"] == 380
    assert set(prepared.cluster_maps.keys()) == set(config.OPTIMAL_K_VALUES.keys())
    for rep in config.OPTIMAL_K_VALUES:
        assert test_stations.issubset(set(prepared.cluster_maps[rep].keys()))

    # 5. Persistência e recarga de contexto sem alteração dos insumos
    ctx_dir = tmp_path / "v0005_context"
    save_experiment_context(prepared, ctx_dir)
    loaded_ctx = load_experiment_context(ctx_dir)
    assert loaded_ctx.publication_version == "v0005"
    assert loaded_ctx.analysis_magnitude_column == "gcmt_mw"

    new_event = prepared.test_df[["record_id", "seismic_id", "station_key"]].head(3).copy()
    labeled = assign_clusters_from_context(new_event, loaded_ctx, cluster_col="all")
    for col in config.CLUSTER_COLUMNS:
        assert (labeled[col].to_numpy() == prepared.test_df[col].head(3).to_numpy()).all()

    # 6. Hashes dos 7 insumos permanecem inalterados e diagnósticos registram fontes e IDs
    hashes_after = {str(p): _sha256(p) for p in SNAPSHOT_INPUT_PATHS}
    assert hashes_before == hashes_after
    assert prepared.diagnostics["publication_version"] == "v0005"
    assert Path(prepared.diagnostics["pga_path"]).name == "earthquakes_pga.csv"
    assert Path(prepared.diagnostics["psa_dir"]).name == "v0005"
    assert len(prepared.diagnostics["input_hashes"]) == 7
    assert len(prepared.split_info["train_event_ids"]) == 59
    assert len(prepared.split_info["test_event_ids"]) == 13
    assert prepared.exclusions_df["record_id"].notna().all()


def test_maintained_consumers_prepare_v0005_without_legacy_csvs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Os 4 CLIs, notebook e determinismo preparam v0005 sem CSVs legados nem treino completo."""
    import generate_figures
    import main as main_module
    import run_cluster_analysis
    import run_tuning
    import test_determinism
    from sklearn.dummy import DummyRegressor
    from sklearn.pipeline import Pipeline

    # 1. Determinismo no snapshot v0005
    det_summary = test_determinism.run_determinism_tests(random_state=config.RANDOM_STATE)
    assert det_summary["status"] == "passed"
    assert det_summary["publication_version"] == "v0005"

    # 2. main.py: preparação v0005 com treinamento substituto leve
    seen_main: dict[str, Any] = {}

    def surrogate_train(
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        preprocessor: Any,
        model_name: str,
        cluster_col: str | None,
    ) -> Pipeline:
        seen_main["n_train"] = len(df_train)
        seen_main["n_test"] = len(df_test)
        pipe = Pipeline([("preprocessor", preprocessor), ("model", DummyRegressor())])
        pipe.fit(df_train, df_train["peak_ground_acceleration"])
        return pipe

    monkeypatch.setattr(main_module, "_train_evaluate_dnn", lambda *a, **kw: None)
    main_res = main_module.run_training_pipeline(
        results_dir=tmp_path / "main_res",
        trained_pipelines_dir=tmp_path / "main_pipes",
        context_dir=tmp_path / "main_ctx",
        cluster_cols=["clusters_spectral_means"],
        load_existing=False,
        generate_plots=False,
        train_fn=surrogate_train,
    )
    assert seen_main["n_test"] == 329
    assert main_res["prepared"].diagnostics["publication_version"] == "v0005"

    # 3. run_tuning.py: preparação v0005 sem otimização completa
    from types import SimpleNamespace

    seen_tuning: dict[str, Any] = {}

    def surrogate_tune(
        X_train: pd.DataFrame,
        y_train: pd.Series,
        groups: pd.Series,
        preprocessor: Any,
        **kwargs: Any,
    ) -> SimpleNamespace:
        seen_tuning["called"] = True
        seen_tuning["groups_name"] = groups.name
        return SimpleNamespace(best_value=0.0, best_params={})

    tuning_res = run_tuning.run_tuning_flow(
        model="rf",
        cluster="clusters_spectral_means",
        results_dir=tmp_path / "tuning_res",
        tuners={"rf": surrogate_tune},
    )
    assert seen_tuning["called"] is True
    assert seen_tuning["groups_name"] == "seismic_id"
    assert tuning_res["prepared"].diagnostics["publication_version"] == "v0005"

    # 4. run_cluster_analysis.py: preparação v0005 sem gerar imagens reais
    cluster_analysis_result = run_cluster_analysis.run_cluster_analysis_flow(
        results_dir=tmp_path / "rca_res",
        k_range=range(2, 4),
        silhouette_ks=[2],
        metrics_plot_fn=lambda *a, **kw: (2, 2),
        silhouette_plot_fn=lambda *a, **kw: None,
    )
    assert cluster_analysis_result["prepared"].diagnostics["publication_version"] == "v0005"
    assert len(cluster_analysis_result["prepared"].support_counts) == 380

    # 5. generate_figures.py: preparação v0005 sem plotar figuras científicas
    noop = lambda *a, **kw: None
    fig_res = generate_figures.run_figures_pipeline(
        figures_dir=tmp_path / "figs",
        results_dir=tmp_path / "main_res",
        trained_pipelines_dir=tmp_path / "main_pipes",
        load_models=False,
        plot_handlers={
            "eda": noop,
            "psa": noop,
            "clustering": noop,
            "regression": noop,
            "regionalization": noop,
        },
    )
    assert fig_res["prepared"].diagnostics["publication_version"] == "v0005"

    # 6. main.ipynb: contrato v0005 sem CSVs legados
    nb = json.loads((REPO_ROOT / "main.ipynb").read_text(encoding="utf-8"))
    nb_code = "\n".join(
        "".join(c.get("source", []))
        for c in nb["cells"]
        if c.get("cell_type") == "code"
    )
    assert "earthquakes_psa" not in nb_code
    assert "prepare_data" in nb_code and "use_v2=True" in nb_code


def test_historical_monolith_and_docs_aligned():
    """Monólito está marcado como histórico e docs compartilham o mesmo contrato v0005."""
    monolith = (
        REPO_ROOT / "peak_ground_acceleration_regression_with_psa_clusters_pre_split.py"
    ).read_text(encoding="utf-8")
    assert "HISTÓRICO" in monolith
    assert "não prometem reprodução" in " ".join(monolith.split())

    arch_doc = (REPO_ROOT / "especificacao_arquitetura_pipeline.md").read_text(
        encoding="utf-8"
    )
    model_doc = (REPO_ROOT / "especificacao_modelagem.md").read_text(encoding="utf-8")
    fig_doc = (REPO_ROOT / "especificacao_gerador_figuras.md").read_text(
        encoding="utf-8"
    )

    for doc in (arch_doc, model_doc, fig_doc):
        assert "v0005" in doc
        assert "gcmt_mw" in doc
        assert "seismic_id" in doc
