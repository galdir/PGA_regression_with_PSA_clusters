"""Testes de integração dos fluxos de treinamento e tuning no contrato v0005."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from test_v0005_clustering import _build_custom_v2_fixture
from test_v0005_preparation import _make_pga_row


def _make_training_fixture(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Cria publicação controlada com magnitude original != gcmt_mw e 1 evento de teste."""
    periods = [0.1, 0.5, 1.0, 2.0]
    pga_rows = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", pga=10.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=6.6),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", pga=11.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=6.6),
        _make_pga_row("EV1/STA3_01", "EV1", "STA3", "STA3_01", pga=12.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=6.6),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", pga=13.0, magnitude=5.6, magnitude_type="Ms", gcmt_mw=6.7),
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", pga=14.0, magnitude=5.6, magnitude_type="Ms", gcmt_mw=6.7),
        _make_pga_row("EV2/STA3_01", "EV2", "STA3", "STA3_01", pga=14.5, magnitude=5.6, magnitude_type="Ms", gcmt_mw=6.7),
        _make_pga_row("EV4/STA1_01", "EV4", "STA1", "STA1_01", pga=15.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.8),
        _make_pga_row("EV4/STA2_01", "EV4", "STA2", "STA2_01", pga=16.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.8),
        _make_pga_row("EV4/STA3_01", "EV4", "STA3", "STA3_01", pga=17.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.8),
        _make_pga_row("EV3/STA1_01", "EV3", "STA1", "STA1_01", pga=18.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=6.9),
        _make_pga_row("EV3/STA2_01", "EV3", "STA2", "STA2_01", pga=19.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=6.9),
    ]
    spectra: dict[str, list[float]] = {}
    for r in pga_rows:
        rid = r["record_id"]
        if r["station_key"] == "STA1":
            spectra[f"{rid}::V"] = [1.0, 2.0, 4.0, 8.0]
            spectra[f"{rid}::H1"] = [2.0, 4.0, 8.0, 16.0]
            spectra[f"{rid}::H2"] = [2.0, 4.0, 8.0, 16.0]
        elif r["station_key"] == "STA2":
            spectra[f"{rid}::V"] = [8.0, 4.0, 2.0, 1.0]
            spectra[f"{rid}::H1"] = [16.0, 8.0, 4.0, 2.0]
            spectra[f"{rid}::H2"] = [16.0, 8.0, 4.0, 2.0]
        else:
            spectra[f"{rid}::V"] = [1.0, 5.0, 5.0, 1.0]
            spectra[f"{rid}::H1"] = [1.0, 10.0, 10.0, 1.0]
            spectra[f"{rid}::H2"] = [1.0, 10.0, 10.0, 1.0]

    pga_path, psa_dir = _build_custom_v2_fixture(
        tmp_path / "pub",
        pga_rows=pga_rows,
        periods=periods,
        spectra_by_series=spectra,
    )
    cfg = {
        "test_event_count": 1,
        "target_test_ratio": 0.2,
        "lof_n_neighbors": 3,
        "k_values": {
            "spectral_coefs": 2,
            "spectral_means": 2,
            "spectral_horiz_means": 2,
            "spectral_vert_means": 2,
        },
    }
    return pga_path, psa_dir, cfg


def test_training_seam1_uses_prepare_data_v2_gcmt_mw_seismic_id_and_shared_partition(
    tmp_path: Path,
):
    """Seam 1: main.run_training_pipeline consome prepare_data(use_v2=True), gcmt_mw e seismic_id."""
    import main as main_module
    from data_preparation import prepare_data

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    expected_prepared = prepare_data(
        cluster_col="all",
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        random_state=42,
        prep_config=cfg,
    )

    observed_calls: list[dict[str, Any]] = []

    def surrogate_train(
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        preprocessor: Any,
        model_name: str,
        cluster_col: str | None,
    ) -> Pipeline:
        by_name = {name: list(cols) for name, _, cols in preprocessor.transformers}
        num_cols = by_name.get("num", [])
        cat_cols = by_name.get("cat", [])
        observed_calls.append(
            {
                "model_name": model_name,
                "cluster_col": cluster_col,
                "num_cols": num_cols,
                "cat_cols": cat_cols,
                "train_ids": set(df_train["record_id"].astype(str)),
                "test_ids": set(df_test["record_id"].astype(str)),
                "train_seismic_ids": set(df_train["seismic_id"].astype(str)),
                "test_seismic_ids": set(df_test["seismic_id"].astype(str)),
                "preserved_mag": df_train["magnitude"].tolist(),
                "preserved_mag_type": df_train["magnitude_type"].tolist(),
                "analysis_mag": df_train["gcmt_mw"].tolist(),
                "mag_cats": df_train["magnitude_cat"].astype(int).tolist(),
            }
        )
        pipe = Pipeline([("preprocessor", preprocessor), ("model", DummyRegressor(strategy="mean"))])
        pipe.fit(df_train, df_train["peak_ground_acceleration"])
        return pipe

    results_dir = tmp_path / "results"
    pipelines_dir = tmp_path / "pipelines"
    context_dir = tmp_path / "context"

    output = main_module.run_training_pipeline(
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(results_dir),
        trained_pipelines_dir=str(pipelines_dir),
        context_dir=str(context_dir),
        random_state=42,
        train_fn=surrogate_train,
    )

    assert len(observed_calls) >= 2
    expected_train_ids = set(expected_prepared.train_df["record_id"].astype(str))
    expected_test_ids = set(expected_prepared.test_df["record_id"].astype(str))
    expected_train_events = set(expected_prepared.train_df["seismic_id"].astype(str))
    expected_test_events = set(expected_prepared.test_df["seismic_id"].astype(str))

    base_calls = [c for c in observed_calls if c["cluster_col"] is None]
    cluster_calls = [c for c in observed_calls if c["cluster_col"] is not None]
    assert len(base_calls) >= 1
    assert {c["cluster_col"] for c in cluster_calls} == {
        "clusters_spectral_coefs",
        "clusters_spectral_means",
        "clusters_spectral_horiz_means",
        "clusters_spectral_vert_means",
    }

    for call in observed_calls:
        assert "gcmt_mw" in call["num_cols"]
        assert "magnitude" not in call["num_cols"]
        assert call["train_ids"] == expected_train_ids
        assert call["test_ids"] == expected_test_ids
        assert call["train_seismic_ids"] == expected_train_events
        assert call["test_seismic_ids"] == expected_test_events
        assert call["train_seismic_ids"].isdisjoint(call["test_seismic_ids"])
        assert all(m < 6.0 for m in call["preserved_mag"])
        assert all(mt == "Ms" for mt in call["preserved_mag_type"])
        assert all(m >= 6.6 for m in call["analysis_mag"])
        # gcmt_mw >= 6.6 -> categoria 3 (6.5, 7.2], ao contrário de magnitude < 6.0 -> categoria 1
        assert all(cat == 3 for cat in call["mag_cats"])
        if call["cluster_col"] is not None:
            assert call["cat_cols"] == [call["cluster_col"]]
        else:
            assert call["cat_cols"] == []

    assert output["prepared"].diagnostics["input_hashes"] == expected_prepared.diagnostics["input_hashes"]
    assert (results_dir / "experiments_results.csv").is_file()
    assert (context_dir / "experiment_context.json").is_file()


def test_tuning_seam2_uses_prepare_data_v2_gcmt_mw_seismic_id_and_consistent_split(
    tmp_path: Path,
):
    """Seam 2: run_tuning.run_tuning_flow usa prepare_data(use_v2=True), gcmt_mw e seismic_id."""
    import json

    import run_tuning
    from data_preparation import prepare_data

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    expected_prepared = prepare_data(
        cluster_col="all",
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        random_state=42,
        prep_config=cfg,
    )

    recorded: list[dict[str, Any]] = []

    class _FakeStudy:
        def __init__(self, best_value: float, best_params: dict[str, Any]):
            self.best_value = best_value
            self.best_params = best_params

    def make_surrogate_tuner(tag: str):
        def _tuner(
            X_train: pd.DataFrame,
            y_train: pd.Series,
            groups: pd.Series,
            preprocessor: Any,
            n_trials: int = 10,
            random_state: int = 42,
        ) -> _FakeStudy:
            by_name = {name: list(cols) for name, _, cols in preprocessor.transformers}
            recorded.append(
                {
                    "tag": tag,
                    "num_cols": by_name.get("num", []),
                    "cat_cols": by_name.get("cat", []),
                    "train_ids": set(X_train["record_id"].astype(str)),
                    "groups_name": groups.name,
                    "groups": groups.astype(str).tolist(),
                    "y_len": len(y_train),
                    "preserved_mag": X_train["magnitude"].tolist(),
                    "analysis_mag": X_train["gcmt_mw"].tolist(),
                }
            )
            return _FakeStudy(-1.25, {"n_estimators": 100})

        return _tuner

    results_dir = tmp_path / "tuning_results"
    surrogates = {
        "rf": make_surrogate_tuner("rf"),
        "xgb": make_surrogate_tuner("xgb"),
        "dnn": make_surrogate_tuner("dnn"),
    }

    run_tuning.run_tuning_flow(
        model="rf",
        cluster="none",
        trials=5,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(results_dir),
        random_state=42,
        tuners=surrogates,
    )
    run_tuning.run_tuning_flow(
        model="xgb",
        cluster="clusters_spectral_means",
        trials=5,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(results_dir),
        random_state=42,
        tuners=surrogates,
    )

    assert len(recorded) == 2
    expected_train_ids = set(expected_prepared.train_df["record_id"].astype(str))
    expected_groups = expected_prepared.train_df["seismic_id"].astype(str).tolist()

    for item in recorded:
        assert "gcmt_mw" in item["num_cols"]
        assert "magnitude" not in item["num_cols"]
        assert item["train_ids"] == expected_train_ids
        assert item["groups_name"] == "seismic_id"
        assert item["groups"] == expected_groups
        assert all(m < 6.0 for m in item["preserved_mag"])
        assert all(m >= 6.6 for m in item["analysis_mag"])

    assert recorded[0]["cat_cols"] == []
    assert recorded[1]["cat_cols"] == ["clusters_spectral_means"]

    base_json = json.loads((results_dir / "tuning_results_rf.json").read_text(encoding="utf-8"))
    cluster_json = json.loads(
        (results_dir / "tuning_results_xgb_clusters_spectral_means.json").read_text(encoding="utf-8")
    )
    assert base_json["best_params"] == {"n_estimators": 100}
    assert cluster_json["best_params"] == {"n_estimators": 100}


def test_binding_seam3_save_reload_and_reject_incompatible_or_legacy(tmp_path: Path):
    """Seam 3: run_training_pipeline vincula modelos ao contexto e rejeita incompatíveis/legados."""
    import main as main_module
    from data_preparation import load_experiment_context
    from evaluation import load_pipelines, save_pipelines

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)

    def surrogate_train(
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        preprocessor: Any,
        model_name: str,
        cluster_col: str | None,
    ) -> Pipeline:
        pipe = Pipeline([("preprocessor", preprocessor), ("model", DummyRegressor(strategy="mean"))])
        pipe.fit(df_train, df_train["peak_ground_acceleration"])
        return pipe

    results_dir = tmp_path / "results"
    pipelines_dir = tmp_path / "pipelines"
    context_dir = tmp_path / "context"

    main_module.run_training_pipeline(
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(results_dir),
        trained_pipelines_dir=str(pipelines_dir),
        context_dir=str(context_dir),
        cluster_cols=["clusters_spectral_means"],
        random_state=42,
        train_fn=surrogate_train,
    )

    ctx = load_experiment_context(context_dir)
    assert (pipelines_dir / "Base Surrogate.meta.json").is_file()
    assert (pipelines_dir / "Surrogate with PSA clusters_spectral_means.meta.json").is_file()

    # Recarga via run_training_pipeline(load_existing=True) valida vínculo com sucesso
    reloaded_out = main_module.run_training_pipeline(
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(results_dir),
        trained_pipelines_dir=str(pipelines_dir),
        context_dir=str(context_dir),
        cluster_cols=["clusters_spectral_means"],
        random_state=42,
        load_existing=True,
        generate_plots=False,
    )
    assert set(reloaded_out["trained_pipelines"].keys()) == {
        "Base Surrogate",
        "Surrogate with PSA clusters_spectral_means",
    }

    # Diagnóstico de incompatibilidade quando a configuração do contexto muda (ex: lof_n_neighbors)
    cfg_other = {**cfg, "lof_n_neighbors": 2}
    with pytest.raises(ValueError, match="context_hash"):
        main_module.run_training_pipeline(
            pga_path=str(pga_path),
            psa_v2_dir=str(psa_dir),
            prep_config=cfg_other,
            results_dir=str(tmp_path / "results_other"),
            trained_pipelines_dir=str(pipelines_dir),
            context_dir=str(tmp_path / "context_other"),
            cluster_cols=["clusters_spectral_means"],
            random_state=42,
            load_existing=True,
            generate_plots=False,
        )

    # Artefato legado sem .meta.json é rejeitado com orientação clara
    legacy_dir = tmp_path / "legacy_pipelines"
    dummy_pipe = Pipeline([("model", DummyRegressor(strategy="mean"))])
    dummy_pipe.fit([[0.0], [1.0]], [1.0, 2.0])
    save_pipelines({"Legacy Model": dummy_pipe}, str(legacy_dir))
    with pytest.raises(ValueError, match="histórico|vínculo"):
        load_pipelines(str(legacy_dir), experiment_context=ctx, require_binding=True)
