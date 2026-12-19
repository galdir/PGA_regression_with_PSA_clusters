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
    """Cria publicação controlada com magnitude original != gcmt_mw e 4 estratos."""
    periods = [0.1, 0.5, 1.0, 2.0]
    pga_rows = [
        # Estrato 1: Mw <= 6.08 (EV2 é forçado ao treino por ser o único com STA4 e M_min=5.8)
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", pga=10.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=6.0),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", pga=11.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=6.0),
        _make_pga_row("EV1/STA3_01", "EV1", "STA3", "STA3_01", pga=12.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=6.0),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", pga=13.0, magnitude=5.6, magnitude_type="Ms", gcmt_mw=5.8),
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", pga=14.0, magnitude=5.6, magnitude_type="Ms", gcmt_mw=5.8),
        # Outlier extremo em PGA para ser removido pelo LOF sem sair do histórico pré-LOF
        _make_pga_row("EV2/STA3_01", "EV2", "STA3", "STA3_01", pga=5000.0, magnitude=5.6, magnitude_type="Ms", gcmt_mw=5.8),
        _make_pga_row("EV2/STA4_01", "EV2", "STA4", "STA4_01", pga=14.5, magnitude=5.6, magnitude_type="Ms", gcmt_mw=5.8),
        # Estrato 2: 6.08 < Mw <= 6.5
        _make_pga_row("EV3/STA1_01", "EV3", "STA1", "STA1_01", pga=15.0, magnitude=5.7, magnitude_type="Ms", gcmt_mw=6.3),
        _make_pga_row("EV3/STA2_01", "EV3", "STA2", "STA2_01", pga=16.0, magnitude=5.7, magnitude_type="Ms", gcmt_mw=6.3),
        _make_pga_row("EV4/STA1_01", "EV4", "STA1", "STA1_01", pga=17.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.5),
        _make_pga_row("EV4/STA2_01", "EV4", "STA2", "STA2_01", pga=18.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.5),
        _make_pga_row("EV4/STA3_01", "EV4", "STA3", "STA3_01", pga=19.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.5),
        # Estrato 3: 6.5 < Mw <= 7.2
        _make_pga_row("EV5/STA1_01", "EV5", "STA1", "STA1_01", pga=20.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.8),
        _make_pga_row("EV5/STA2_01", "EV5", "STA2", "STA2_01", pga=21.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.8),
        _make_pga_row("EV5/STA3_01", "EV5", "STA3", "STA3_01", pga=22.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.8),
        _make_pga_row("EV6/STA1_01", "EV6", "STA1", "STA1_01", pga=23.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.1),
        _make_pga_row("EV6/STA2_01", "EV6", "STA2", "STA2_01", pga=24.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.1),
        # Estrato 4: Mw > 7.2
        _make_pga_row("EV7/STA1_01", "EV7", "STA1", "STA1_01", pga=25.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.5),
        _make_pga_row("EV7/STA2_01", "EV7", "STA2", "STA2_01", pga=26.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.5),
        _make_pga_row("EV7/STA3_01", "EV7", "STA3", "STA3_01", pga=27.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.5),
        _make_pga_row("EV8/STA1_01", "EV8", "STA1", "STA1_01", pga=28.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.8),
        _make_pga_row("EV8/STA2_01", "EV8", "STA2", "STA2_01", pga=29.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.8),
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
        elif r["station_key"] == "STA4":
            spectra[f"{rid}::V"] = [3.0, 3.0, 6.0, 6.0]
            spectra[f"{rid}::H1"] = [6.0, 6.0, 12.0, 12.0]
            spectra[f"{rid}::H2"] = [6.0, 6.0, 12.0, 12.0]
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
        "target_test_ratio": 0.2,
        "lof_n_neighbors": 3,
        "use_lof": True,
        "k_values": {
            "spectral_coefs": 2,
            "spectral_means": 2,
            "spectral_horiz_means": 2,
        },
    }
    return pga_path, psa_dir, cfg


def _assert_protocol_summary_stdout(stdout: str, *, use_lof: bool = True) -> None:
    """Confere que o resumo impresso expõe protocolo, objetivos, estado do LOF e estratos."""
    assert "known_stations_mw_stratified_v3" in stdout
    if use_lof:
        assert "Pré-LOF" in stdout or "pré-LOF" in stdout
        assert "Pós-LOF" in stdout or "pós-LOF" in stdout
    else:
        assert "LOF: desativado" in stdout
        assert "pós-LOF" not in stdout
        assert "Pós-LOF" not in stdout
    assert "max_record_stratum_dev" in stdout
    assert "total_event_dev" in stdout
    assert "Mw <= 6.08" in stdout
    assert "Mw > 7.2" in stdout


def test_training_seam1_uses_prepare_data_v2_gcmt_mw_seismic_id_and_shared_partition(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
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

    from psa_v2 import CANONICAL_SITE_VARIANT_IDS

    base_calls = [c for c in observed_calls if c["cluster_col"] is None]
    cluster_calls = [c for c in observed_calls if c["cluster_col"] is not None]
    assert len(base_calls) >= 1
    assert {c["cluster_col"] for c in cluster_calls} == set(CANONICAL_SITE_VARIANT_IDS)

    specs = expected_prepared.site_encoding_specs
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
        assert min(call["analysis_mag"]) <= 6.08
        assert max(call["analysis_mag"]) > 7.2
        # gcmt_mw abrange os 4 estratos (1..4), ao contrário de magnitude < 6.0 -> apenas categoria 1
        assert set(call["mag_cats"]) == {1, 2, 3, 4}
        if call["cluster_col"] is not None:
            spec = specs[call["cluster_col"]]
            if spec.is_categorical:
                assert call["cat_cols"] == list(spec.feature_cols)
            else:
                assert call["cat_cols"] == []
                for col in spec.feature_cols:
                    assert col in call["num_cols"]
        else:
            assert call["cat_cols"] == []

    assert output["prepared"].split_info["protocol_id"] == expected_prepared.split_info["protocol_id"]
    assert output["prepared"].split_info["objective_vector"] == expected_prepared.split_info["objective_vector"]
    assert set(output["prepared"].train_pre_lof_df["record_id"].astype(str)) == set(
        expected_prepared.train_pre_lof_df["record_id"].astype(str)
    )
    assert len(output["prepared"].train_pre_lof_df) > len(output["prepared"].train_df)
    assert output["prepared"].diagnostics["input_hashes"] == expected_prepared.diagnostics["input_hashes"]
    assert (results_dir / "experiments_results.csv").is_file()
    assert (context_dir / "experiment_context.json").is_file()

    train_stdout = capsys.readouterr().out
    _assert_protocol_summary_stdout(train_stdout, use_lof=True)
    assert "Categorias de Profundidade (treino pós-LOF):" in train_stdout


def test_tuning_seam2_uses_prepare_data_v2_gcmt_mw_seismic_id_and_consistent_split(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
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

    tuning_out_base = run_tuning.run_tuning_flow(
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
    tuning_out_cluster = run_tuning.run_tuning_flow(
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

    for tuning_out in (tuning_out_base, tuning_out_cluster):
        prep = tuning_out["prepared"]
        assert prep.split_info["protocol_id"] == expected_prepared.split_info["protocol_id"]
        assert prep.split_info["objective_vector"] == expected_prepared.split_info["objective_vector"]
        assert set(prep.train_pre_lof_df["record_id"].astype(str)) == set(
            expected_prepared.train_pre_lof_df["record_id"].astype(str)
        )
        assert set(prep.test_df["record_id"].astype(str)) == set(
            expected_prepared.test_df["record_id"].astype(str)
        )

    for item in recorded:
        assert "gcmt_mw" in item["num_cols"]
        assert "magnitude" not in item["num_cols"]
        assert item["train_ids"] == expected_train_ids
        assert item["groups_name"] == "seismic_id"
        assert item["groups"] == expected_groups
        assert all(m < 6.0 for m in item["preserved_mag"])
        assert min(item["analysis_mag"]) <= 6.08
        assert max(item["analysis_mag"]) > 7.2

    _assert_protocol_summary_stdout(capsys.readouterr().out, use_lof=True)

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

    # Diagnóstico de incompatibilidade quando parâmetro do protocolo muda (ex: target_test_ratio)
    cfg_other_ratio = {**cfg, "target_test_ratio": 0.25}
    with pytest.raises(ValueError, match="context_hash|split_protocol|target_test_ratio"):
        main_module.run_training_pipeline(
            pga_path=str(pga_path),
            psa_v2_dir=str(psa_dir),
            prep_config=cfg_other_ratio,
            results_dir=str(tmp_path / "results_other_ratio"),
            trained_pipelines_dir=str(pipelines_dir),
            context_dir=str(tmp_path / "context_other_ratio"),
            cluster_cols=["clusters_spectral_means"],
            random_state=42,
            load_existing=True,
            generate_plots=False,
        )

    # Configuração legada com test_event_count é rejeitada no treinamento
    with pytest.raises(ValueError, match="test_event_count"):
        main_module.run_training_pipeline(
            pga_path=str(pga_path),
            psa_v2_dir=str(psa_dir),
            prep_config={**cfg, "test_event_count": 1},
            results_dir=str(tmp_path / "results_legacy_cfg"),
            trained_pipelines_dir=str(pipelines_dir),
            context_dir=str(tmp_path / "context_legacy_cfg"),
            cluster_cols=["clusters_spectral_means"],
            random_state=42,
            load_existing=True,
            generate_plots=False,
        )

    # Artefato com vínculo de protocolo incompatível (ex: rótulo de outro protocolo) é rejeitado
    import json
    import shutil

    tampered_dir = tmp_path / "tampered_pipelines"
    shutil.copytree(pipelines_dir, tampered_dir)
    meta_file = tampered_dir / "Base Surrogate.meta.json"
    meta_payload = json.loads(meta_file.read_text(encoding="utf-8"))
    meta_payload["split_protocol"]["protocol_id"] = "legacy_fixed_13"
    meta_file.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="protocol_id|vínculo|incompatível"):
        load_pipelines(str(tampered_dir), experiment_context=ctx, require_binding=True)

    # Artefato legado sem .meta.json é rejeitado com orientação clara
    legacy_dir = tmp_path / "legacy_pipelines"
    dummy_pipe = Pipeline([("model", DummyRegressor(strategy="mean"))])
    dummy_pipe.fit([[0.0], [1.0]], [1.0, 2.0])
    save_pipelines({"Legacy Model": dummy_pipe}, str(legacy_dir))
    with pytest.raises(ValueError, match="histórico|vínculo"):
        load_pipelines(str(legacy_dir), experiment_context=ctx, require_binding=True)


def test_training_and_tuning_inherit_default_use_lof_false_and_cross_rejection(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
):
    """Treino e tuning herdam USE_LOF_OUTLIER_REMOVAL=False, rejeitam modelos cruzados e mantêm JSON de tuning."""
    import json

    import config
    import main as main_module
    import run_tuning

    pga_path, psa_dir, cfg_on = _make_training_fixture(tmp_path)
    cfg_default = {k: v for k, v in cfg_on.items() if k != "use_lof"}

    train_calls: list[set[str]] = []

    def surrogate_train(
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        preprocessor: Any,
        model_name: str,
        cluster_col: str | None,
    ) -> Pipeline:
        train_calls.append(set(df_train["record_id"].astype(str)))
        pipe = Pipeline([("preprocessor", preprocessor), ("model", DummyRegressor(strategy="mean"))])
        pipe.fit(df_train, df_train["peak_ground_acceleration"])
        return pipe

    results_off = tmp_path / "results_off"
    pipelines_off = tmp_path / "pipelines_off"
    context_off = tmp_path / "context_off"

    out_off = main_module.run_training_pipeline(
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg_default,
        results_dir=str(results_off),
        trained_pipelines_dir=str(pipelines_off),
        context_dir=str(context_off),
        cluster_cols=["clusters_spectral_means"],
        random_state=42,
        train_fn=surrogate_train,
    )
    train_stdout = capsys.readouterr().out

    prep_off = out_off["prepared"]
    pre_lof_ids = set(prep_off.train_pre_lof_df["record_id"].astype(str))
    assert prep_off.diagnostics["config"]["use_lof"] is False
    assert prep_off.diagnostics["counts"]["lof_removed_records"] == 0
    assert "EV2/STA3_01" in pre_lof_ids
    assert set(prep_off.train_df["record_id"].astype(str)) == pre_lof_ids
    assert all(ids == pre_lof_ids for ids in train_calls)
    _assert_protocol_summary_stdout(train_stdout, use_lof=False)
    assert "Categorias de Profundidade (treino, LOF desativado):" in train_stdout
    assert "treino pós-LOF" not in train_stdout

    # Tuning herda use_lof=False e gera JSON sem chave use_lof
    tuning_calls: list[set[str]] = []

    class _FakeStudy:
        def __init__(self, best_value: float, best_params: dict[str, Any]):
            self.best_value = best_value
            self.best_params = best_params

    def fake_rf_tuner(
        X_train: pd.DataFrame,
        y_train: pd.Series,
        groups: pd.Series,
        preprocessor: Any,
        n_trials: int = 10,
        random_state: int = 42,
    ) -> _FakeStudy:
        tuning_calls.append(set(X_train["record_id"].astype(str)))
        return _FakeStudy(-1.1, {"n_estimators": 50})

    tuning_out = run_tuning.run_tuning_flow(
        model="rf",
        cluster="none",
        trials=5,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg_default,
        results_dir=str(results_off),
        random_state=42,
        tuners={"rf": fake_rf_tuner},
    )
    tuning_stdout = capsys.readouterr().out

    assert tuning_out["prepared"].diagnostics["config"]["use_lof"] is False
    assert tuning_out["prepared"].diagnostics["counts"]["lof_removed_records"] == 0
    assert tuning_calls == [pre_lof_ids]
    _assert_protocol_summary_stdout(tuning_stdout, use_lof=False)

    tuning_payload = json.loads((results_off / "tuning_results_rf.json").read_text(encoding="utf-8"))
    assert set(tuning_payload.keys()) == {
        "objective_metric",
        "best_score_neg_log_rmse",
        "best_params",
    }
    assert "use_lof" not in tuning_payload
    assert main_module._get_tuned_params("rf", results_off) == {"n_estimators": 50}
    monkeypatch.setattr(config, "USE_LOF_OUTLIER_REMOVAL", True)
    assert main_module._get_tuned_params("rf", results_off) == {"n_estimators": 50}
    monkeypatch.setattr(config, "USE_LOF_OUTLIER_REMOVAL", False)

    def _assert_cross_rejected(prep_cfg: dict[str, Any], saved_dir: Path, tag: str) -> None:
        with pytest.raises(ValueError, match="context_hash"):
            main_module.run_training_pipeline(
                pga_path=str(pga_path),
                psa_v2_dir=str(psa_dir),
                prep_config=prep_cfg,
                results_dir=str(tmp_path / f"results_{tag}"),
                trained_pipelines_dir=str(saved_dir),
                context_dir=str(tmp_path / f"context_{tag}"),
                cluster_cols=["clusters_spectral_means"],
                random_state=42,
                load_existing=True,
                generate_plots=False,
            )

    # Rejeição cruzada: modelo salvo com use_lof=False é rejeitado sob use_lof=True
    _assert_cross_rejected(cfg_on, pipelines_off, "cross_1")

    # Rejeição cruzada inversa: modelo salvo com use_lof=True é rejeitado sob use_lof=False
    pipelines_on = tmp_path / "pipelines_on"
    main_module.run_training_pipeline(
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg_on,
        results_dir=str(tmp_path / "results_on"),
        trained_pipelines_dir=str(pipelines_on),
        context_dir=str(tmp_path / "context_on"),
        cluster_cols=["clusters_spectral_means"],
        random_state=42,
        train_fn=surrogate_train,
    )
    _assert_cross_rejected(cfg_default, pipelines_on, "cross_2")
