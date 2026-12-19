"""Testes de integração completa após retirada dos CSVs PSA legados (v0005)."""

from __future__ import annotations

from fractions import Fraction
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


def _stratum_deviations(
    strata_diag: dict[str, Any],
    stratum_keys: list[str],
    metric: str,
    target_ratio: Fraction,
) -> list[Fraction]:
    return [
        abs(
            Fraction(
                strata_diag[key]["test"][metric],
                strata_diag[key]["eligible"][metric],
            )
            - target_ratio
        )
        for key in stratum_keys
    ]


def test_legacy_psa_csvs_and_config_removed():
    """Os dois CSVs PSA legados e todo o caminho use_v2=False foram removidos."""
    import data_preparation
    import preprocessing

    assert not (REPO_ROOT / "earthquakes_psa.csv").exists()
    assert not (REPO_ROOT / "earthquakes_psa_earthquakeid.csv").exists()
    assert not hasattr(config, "RAW_EARTHQUAKES_PSA_PATH")
    assert not hasattr(config, "MODEL_NUM_FEATURES")
    assert not hasattr(config, "OUTLIER_FEATURES")

    assert not (REPO_ROOT / "data_loader.py").exists()
    assert not (REPO_ROOT / "clustering.py").exists()
    assert not (
        REPO_ROOT / "peak_ground_acceleration_regression_with_psa_clusters_pre_split.py"
    ).exists()
    assert not (REPO_ROOT / "tests" / "test_data_preparation.py").exists()

    assert not hasattr(data_preparation, "prepare_legacy_data")
    assert not hasattr(data_preparation, "LEGACY_CLUSTER_MAPPING")
    assert not hasattr(preprocessing, "create_features")
    assert not hasattr(preprocessing, "split_train_test_by_earthquake")
    assert hasattr(preprocessing, "remove_outliers")

    with pytest.raises(ValueError, match="PSA v2"):
        prepare_data(use_v2=False)

    with pytest.raises(ValueError, match="PSA v2"):
        prepare_data(psa_path="legacy_psa.csv")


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

    # 3. Split estratificado por Mw GCMT com cobertura de extremos (v3)
    split_info = prepared.split_info
    assert split_info is not None
    assert split_info["protocol_id"] == "known_stations_mw_stratified_v3"
    assert split_info["protocol_version"] == "3.0"
    assert split_info["target_test_ratio_rational"] == {
        "numerator": 1,
        "denominator": 5,
        "text": "1/5",
    }

    envelope = split_info["magnitude_envelope"]
    assert envelope["policy"] == "at_least_one_min_and_max_in_train"
    assert envelope["magnitude_column"] == "gcmt_mw"
    assert envelope["eligible_min_mw"] == 5.6
    assert envelope["eligible_max_mw"] == 8.2
    assert envelope["min_event_ids"] == ["20010109014614A"]
    assert envelope["max_event_ids"] == ["20170908044917A"]
    assert envelope["train_pre_lof_min_mw"] == 5.6
    assert envelope["train_pre_lof_max_mw"] == 8.2
    assert envelope["test_min_mw"] == 5.9
    assert envelope["test_max_mw"] == 7.7
    assert split_info["invariants"]["test_mw_within_train_envelope"] is True
    assert split_info["invariants"]["all_passed"] is True
    train_pre_lof_events = set(prepared.train_pre_lof_df["seismic_id"].astype(str))
    assert "20010109014614A" in train_pre_lof_events
    assert "20170908044917A" in train_pre_lof_events

    expected_eligible_by_stratum = {
        "mw_le_6_08": 328,
        "mw_6_08_to_6_5": 482,
        "mw_6_5_to_7_2": 400,
        "mw_gt_7_2": 437,
    }
    expected_test_by_stratum = {
        "mw_le_6_08": 66,
        "mw_6_08_to_6_5": 96,
        "mw_6_5_to_7_2": 80,
        "mw_gt_7_2": 88,
    }
    strata_diag = split_info["strata"]
    stratum_keys = list(expected_eligible_by_stratum.keys())
    assert list(strata_diag.keys()) == stratum_keys
    for stratum_key, expected_eligible in expected_eligible_by_stratum.items():
        stratum_diag = strata_diag[stratum_key]
        assert stratum_diag["eligible"]["records"] == expected_eligible
        assert stratum_diag["test"]["records"] == expected_test_by_stratum[stratum_key]
        assert (
            stratum_diag["train_pre_lof"]["records"]
            == expected_eligible - expected_test_by_stratum[stratum_key]
        )
        assert stratum_diag["train_pre_lof"]["events"] >= 1
        assert stratum_diag["test"]["events"] >= 1

    assert counts["test_records"] == 330
    assert counts["train_pre_lof_records"] == 1317
    assert counts["test_events"] == 15
    assert counts["train_events"] == 57
    assert strata_diag["mw_gt_7_2"]["test"]["events"] == 3
    assert counts["test_events"] == len(split_info["test_event_ids"])
    assert counts["train_events"] == len(split_info["train_event_ids"])
    assert counts["test_events"] + counts["train_events"] == 72
    assert counts["train_post_lof_records"] == len(prepared.train_df)
    assert counts["train_post_lof_records"] <= 1317
    assert counts["lof_removed_records"] == 1317 - len(prepared.train_df)
    assert len(prepared.train_pre_lof_df) == 1317
    assert len(prepared.test_df) == 330
    assert set(prepared.train_pre_lof_df["record_id"]).isdisjoint(
        set(prepared.test_df["record_id"])
    )
    assert set(prepared.train_pre_lof_df["seismic_id"]).isdisjoint(
        set(prepared.test_df["seismic_id"])
    )
    assert len(prepared.train_pre_lof_df) + len(prepared.test_df) == 1647

    train_stations = set(prepared.train_pre_lof_df["station_key"].astype(str))
    test_stations = set(prepared.test_df["station_key"].astype(str))
    assert test_stations.issubset(train_stations)

    # Coerência exata dos seis objetivos racionais e evidências com as contagens efetivas
    target_ratio = Fraction(1, 5)
    record_deviations = _stratum_deviations(strata_diag, stratum_keys, "records", target_ratio)
    event_deviations = _stratum_deviations(strata_diag, stratum_keys, "events", target_ratio)
    expected_objectives = [
        max(record_deviations),
        sum(record_deviations),
        abs(Fraction(counts["test_records"], counts["eligible_records"]) - target_ratio),
        max(event_deviations),
        sum(event_deviations),
        abs(Fraction(counts["test_events"], counts["eligible_events"]) - target_ratio),
    ]
    assert len(split_info["objective_vector_rational"]) == 6
    assert len(split_info["optimization_evidence"]) == 6
    for idx, expected_value in enumerate(expected_objectives):
        recorded = split_info["objective_vector_rational"][idx]
        assert Fraction(recorded["numerator"], recorded["denominator"]) == expected_value
        assert split_info["optimization_evidence"][idx]["certified"] is True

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
    assert loaded_ctx.schema_version == "psa_v2_experiment_context_v7"
    assert loaded_ctx.publication_version == "v0005"
    assert loaded_ctx.analysis_magnitude_column == "gcmt_mw"
    assert loaded_ctx.model_num_features == config.V2_MODEL_NUM_FEATURES
    assert loaded_ctx.outlier_features == config.V2_OUTLIER_FEATURES
    reloaded_split_info = loaded_ctx.split["split_info"]
    assert reloaded_split_info["protocol_id"] == "known_stations_mw_stratified_v3"
    assert reloaded_split_info["protocol_version"] == "3.0"
    assert reloaded_split_info["magnitude_envelope"] == split_info["magnitude_envelope"]
    assert reloaded_split_info["invariants"] == split_info["invariants"]
    assert (
        reloaded_split_info["target_test_ratio_rational"]
        == split_info["target_test_ratio_rational"]
    )
    assert (
        reloaded_split_info["objective_vector_rational"]
        == split_info["objective_vector_rational"]
    )
    assert (
        reloaded_split_info["optimization_evidence"]
        == split_info["optimization_evidence"]
    )
    assert reloaded_split_info["train_event_ids"] == split_info["train_event_ids"]
    assert reloaded_split_info["test_event_ids"] == split_info["test_event_ids"]
    expected_lof_removed = sorted(
        set(prepared.train_pre_lof_df["record_id"].astype(str))
        - set(prepared.train_df["record_id"].astype(str))
    )
    assert loaded_ctx.split["lof_removed_record_ids"] == expected_lof_removed
    assert len(loaded_ctx.split["lof_removed_record_ids"]) == counts["lof_removed_records"]
    assert loaded_ctx.cluster_maps == prepared.cluster_maps
    for rep, df_prof in prepared.profiles.items():
        pd.testing.assert_frame_equal(loaded_ctx.profiles[rep], df_prof)
    pd.testing.assert_frame_equal(loaded_ctx.support_counts, prepared.support_counts)

    new_event = prepared.test_df[["record_id", "seismic_id", "station_key"]].head(3).copy()
    labeled = assign_clusters_from_context(new_event, loaded_ctx, cluster_col="all")
    for col in config.CLUSTER_COLUMNS:
        assert (labeled[col].to_numpy() == prepared.test_df[col].head(3).to_numpy()).all()

    unknown_station_df = pd.DataFrame(
        [{"record_id": "rec_unknown", "seismic_id": "eq_unknown", "station_key": "UNKNOWN_STA_XYZ"}]
    )
    with pytest.raises(ValueError, match="UNKNOWN_STA_XYZ"):
        assign_clusters_from_context(unknown_station_df, loaded_ctx, cluster_col="all")

    # 6. Hashes dos 7 insumos permanecem inalterados e diagnósticos registram fontes e IDs
    hashes_after = {str(p): _sha256(p) for p in SNAPSHOT_INPUT_PATHS}
    assert hashes_before == hashes_after
    assert prepared.diagnostics["publication_version"] == "v0005"
    assert Path(prepared.diagnostics["pga_path"]).name == "earthquakes_pga.csv"
    assert Path(prepared.diagnostics["psa_dir"]).name == "v0005"
    assert len(prepared.diagnostics["input_hashes"]) == 7
    assert len(prepared.split_info["train_event_ids"]) == counts["train_events"]
    assert len(prepared.split_info["test_event_ids"]) == counts["test_events"]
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
    assert seen_main["n_test"] == 330
    assert main_res["prepared"].diagnostics["publication_version"] == "v0005"
    assert main_res["prepared"].split_info["protocol_id"] == "known_stations_mw_stratified_v3"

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
    assert tuning_res["prepared"].split_info["protocol_id"] == "known_stations_mw_stratified_v3"

    # 4. run_cluster_analysis.py: preparação v0005 sem gerar imagens reais
    cluster_analysis_result = run_cluster_analysis.run_cluster_analysis_flow(
        results_dir=tmp_path / "rca_res",
        k_range=range(2, 4),
        silhouette_ks=[2],
        metrics_plot_fn=lambda *a, **kw: (2, 2),
        silhouette_plot_fn=lambda *a, **kw: None,
    )
    assert cluster_analysis_result["prepared"].diagnostics["publication_version"] == "v0005"
    assert (
        cluster_analysis_result["prepared"].split_info["protocol_id"]
        == "known_stations_mw_stratified_v3"
    )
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
    assert fig_res["prepared"].split_info["protocol_id"] == "known_stations_mw_stratified_v3"

    # 6. main.ipynb: contrato v0005 sem CSVs legados
    nb = json.loads((REPO_ROOT / "main.ipynb").read_text(encoding="utf-8"))
    nb_code = "\n".join(
        "".join(c.get("source", []))
        for c in nb["cells"]
        if c.get("cell_type") == "code"
    )
    assert "earthquakes_psa" not in nb_code
    assert "prepare_data" in nb_code and "use_v2=True" in nb_code


def test_maintained_docs_aligned_and_legacy_monolith_removed():
    """Monólito histórico foi removido e docs mantidos compartilham o contrato v4 / log(PGA)."""
    import re

    assert not (
        REPO_ROOT / "peak_ground_acceleration_regression_with_psa_clusters_pre_split.py"
    ).exists()

    readme_doc = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    prep_doc = (REPO_ROOT / "data_preparation.py").read_text(encoding="utf-8")
    main_doc = (REPO_ROOT / "main.py").read_text(encoding="utf-8")
    arch_doc = (REPO_ROOT / "especificacao_arquitetura_pipeline.md").read_text(
        encoding="utf-8"
    )
    model_doc = (REPO_ROOT / "especificacao_modelagem.md").read_text(encoding="utf-8")
    fig_doc = (REPO_ROOT / "especificacao_gerador_figuras.md").read_text(
        encoding="utf-8"
    )
    notebook_text = (REPO_ROOT / "main.ipynb").read_text(encoding="utf-8")

    for doc in (arch_doc, model_doc, fig_doc):
        assert "v0005" in doc
        assert "gcmt_mw" in doc
        assert "seismic_id" in doc

    for doc in (readme_doc, prep_doc, arch_doc, model_doc, notebook_text):
        assert "known_stations_mw_stratified_v3" in doc

    for doc in (readme_doc, prep_doc, arch_doc, main_doc, notebook_text):
        assert "psa_v2_experiment_context_v7" in doc
        assert "psa_v2_model_binding_v7" in doc

    for doc in (readme_doc, prep_doc, arch_doc, model_doc, fig_doc):
        assert "log_hypocentral_distance" in doc
        assert "log_depth" in doc
        assert "peak_ground_acceleration_regression_with_psa_clusters_pre_split" not in doc
        assert not re.search(r"(?<!V2_)MODEL_NUM_FEATURES", doc)
        assert not re.search(r"(?<!V2_)OUTLIER_FEATURES", doc)
        assert "log_incidence_angle" not in doc

    for doc in (readme_doc, model_doc, main_doc):
        assert "test_log_rmse" in doc
        assert "log_r2" in doc
        assert "neg_log_rmse" in doc


def test_existing_v2_scientific_results_preserved_readonly_and_rejected():
    """Artefatos existentes em paper_1_results_revised/ permanecem intactos e respeitam o contrato v5."""
    import json

    from evaluation import load_pipelines

    results_root = REPO_ROOT / "paper_1_results_revised"
    context_dir = results_root / "experiment_context"
    pipelines_dir = results_root / "trained_pipelines"
    tracked_files = sorted(
        p for p in [*context_dir.rglob("*"), *pipelines_dir.rglob("*")] if p.is_file()
    )
    assert tracked_files, "Esperava artefatos existentes em paper_1_results_revised/"
    hashes_before = {str(p): _sha256(p) for p in tracked_files}

    manifest_path = context_dir / "experiment_context.json"
    schema_version = json.loads(manifest_path.read_text(encoding="utf-8")).get("schema_version")
    if schema_version == "psa_v2_experiment_context_v7":
        loaded_ctx = load_experiment_context(context_dir)
        assert loaded_ctx.schema_version == "psa_v2_experiment_context_v7"
        loaded_pipes = load_pipelines(pipelines_dir, require_binding=True)
        assert loaded_pipes
    else:
        with pytest.raises(ValueError, match="psa_v2_experiment_context_v[3456]|incompatível|v7"):
            load_experiment_context(context_dir)

        with pytest.raises(ValueError, match="psa_v2_model_binding_v[3456]|incompatível|v7"):
            load_pipelines(pipelines_dir, require_binding=True)

    hashes_after = {str(p): _sha256(p) for p in tracked_files}
    assert hashes_before == hashes_after
