"""Testes públicos de persistência, rastreabilidade e vínculo de atributos (v0005)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from data_preparation import (
    assign_clusters_from_context,
    load_experiment_context,
    prepare_data,
    save_experiment_context,
    trace_contributing_records,
)
from test_v0005_clustering import _build_custom_v2_fixture
from test_v0005_preparation import _make_pga_row


def _make_controlled_experiment(tmp_path: Path) -> tuple[Any, Path, Path]:
    """Cria publicação controlada com LOF removendo 1 registro de treino."""
    periods = [0.1, 0.5, 1.0, 2.0]
    pga_rows = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", pga=10.0),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", pga=11.0),
        _make_pga_row("EV1/STA3_01", "EV1", "STA3", "STA3_01", pga=12.0),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", pga=13.0),
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", pga=14.0),
        # Outlier extremo em PGA para ser removido pelo LOF sem sair do histórico pré-LOF
        _make_pga_row("EV2/STA3_01", "EV2", "STA3", "STA3_01", pga=5000.0),
        _make_pga_row("EV4/STA1_01", "EV4", "STA1", "STA1_01", pga=15.0),
        _make_pga_row("EV4/STA2_01", "EV4", "STA2", "STA2_01", pga=16.0),
        _make_pga_row("EV4/STA3_01", "EV4", "STA3", "STA3_01", pga=17.0),
        _make_pga_row("EV3/STA1_01", "EV3", "STA1", "STA1_01", pga=18.0),
        _make_pga_row("EV3/STA2_01", "EV3", "STA2", "STA2_01", pga=19.0),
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
        invalid_entries=[("EV2/STA1_01::H1", 1, "temporal_resolution")],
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
    prepared = prepare_data(
        cluster_col="all",
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        random_state=42,
        prep_config=cfg,
    )
    return prepared, pga_path, psa_dir


def test_persistence_seam1_roundtrip_preserves_split_hashes_profiles_and_maps(
    tmp_path: Path,
):
    """Seam 1: salvar e recarregar preserva split pré/pós-LOF, hashes, grade, perfis, suportes e mapas."""
    prepared, _, _ = _make_controlled_experiment(tmp_path)
    context_dir = tmp_path / "saved_context"

    saved = save_experiment_context(prepared, context_dir)
    reloaded = load_experiment_context(context_dir)

    assert reloaded.publication_version == "v0005"
    assert reloaded.analysis_magnitude_column == "gcmt_mw"
    assert reloaded.context_hash == saved.context_hash
    assert len(reloaded.input_hashes) == 7
    assert reloaded.input_hashes == prepared.diagnostics["input_hashes"]
    assert reloaded.period_grid == [0.1, 0.5, 1.0, 2.0]
    assert reloaded.history_policy["history_scope"] == "train_pre_lof"
    assert reloaded.config["random_state"] == 42
    assert reloaded.config["test_event_count"] == 1
    assert reloaded.config["lof_n_neighbors"] == 3

    # Distinção explícita entre treino anterior e posterior ao LOF
    pre_ids = reloaded.split["train_pre_lof_record_ids"]
    post_ids = reloaded.split["train_post_lof_record_ids"]
    removed_ids = reloaded.split["lof_removed_record_ids"]
    test_ids = reloaded.split["test_record_ids"]
    assert len(removed_ids) >= 1
    assert set(post_ids) | set(removed_ids) == set(pre_ids)
    assert set(pre_ids).isdisjoint(set(test_ids))
    assert set(post_ids) == set(prepared.train_df["record_id"].astype(str))
    assert set(pre_ids) == set(prepared.train_pre_lof_df["record_id"].astype(str))
    assert set(test_ids) == set(prepared.test_df["record_id"].astype(str))

    pd.testing.assert_frame_equal(reloaded.support_counts, prepared.support_counts)
    for rep in (
        "spectral_coefs",
        "spectral_means",
        "spectral_horiz_means",
        "spectral_vert_means",
    ):
        pd.testing.assert_frame_equal(reloaded.profiles[rep], prepared.profiles[rep])
        assert reloaded.cluster_maps[rep] == prepared.cluster_maps[rep]
        rep_meta = reloaded.representations[rep]
        assert rep_meta["k"] == 2
        assert rep_meta["random_state"] == 42
        assert rep_meta["train_pre_lof_record_ids"] == pre_ids
        assert rep_meta["cluster_map"] == prepared.cluster_maps[rep]


def test_persistence_seam2_trace_contributing_records_from_hashes_and_mask(
    tmp_path: Path,
):
    """Seam 2: rastreia record_id contribuintes via IDs pré-LOF e máscara sem incluir teste."""
    from dataclasses import replace

    from psa_v2 import load_and_validate_psa_v2

    prepared, _, psa_dir = _make_controlled_experiment(tmp_path)
    context_dir = tmp_path / "saved_context"
    save_experiment_context(prepared, context_dir)
    reloaded = load_experiment_context(context_dir)
    psa_bundle = load_and_validate_psa_v2(psa_dir)

    contributions = trace_contributing_records(reloaded, psa_bundle)

    test_ids = set(reloaded.split["test_record_ids"])
    for station, by_period in contributions.items():
        for period_s, record_ids in by_period.items():
            assert len(record_ids) == int(reloaded.support_counts.loc[period_s, station])
            assert set(record_ids).isdisjoint(test_ids)

    # STA1 em 0.5 s exclui EV2/STA1_01 (máscara em H1) e EV3/STA1_01 (teste)
    assert contributions["STA1"][0.5] == ["EV1/STA1_01", "EV4/STA1_01"]
    assert contributions["STA1"][0.1] == ["EV1/STA1_01", "EV2/STA1_01", "EV4/STA1_01"]
    # STA3 mantém EV2/STA3_01 (removido pelo LOF na regressão, preservado no histórico)
    assert "EV2/STA3_01" in contributions["STA3"][0.1]

    # Bundle com hash divergente é rejeitado
    tampered_bundle = replace(
        psa_bundle,
        artifact_hashes={**psa_bundle.artifact_hashes, "matrix": "0" * 64},
    )
    with pytest.raises(ValueError, match="hash"):
        trace_contributing_records(reloaded, tampered_bundle)


def test_persistence_seam3_assign_new_event_known_station_without_psa_and_reject_unknown(
    tmp_path: Path,
):
    """Seam 3: novo Evento em estação conhecida recebe rótulo sem PSA; desconhecida falha."""
    prepared, _, _ = _make_controlled_experiment(tmp_path)
    context_dir = tmp_path / "saved_context"
    save_experiment_context(prepared, context_dir)
    reloaded = load_experiment_context(context_dir)

    df_new_event = pd.DataFrame(
        [
            {"record_id": "EV_NEW/STA1_01", "seismic_id": "EV_NEW", "station_key": "STA1"},
            {"record_id": "EV_NEW/STA2_01", "seismic_id": "EV_NEW", "station_key": "STA2"},
            {"record_id": "EV_NEW/STA3_01", "seismic_id": "EV_NEW", "station_key": "STA3"},
        ]
    )

    assigned_all = assign_clusters_from_context(df_new_event, reloaded, cluster_col="all")
    for rep, col in (
        ("spectral_coefs", "clusters_spectral_coefs"),
        ("spectral_means", "clusters_spectral_means"),
        ("spectral_horiz_means", "clusters_spectral_horiz_means"),
        ("spectral_vert_means", "clusters_spectral_vert_means"),
    ):
        expected = [reloaded.cluster_maps[rep][s] for s in ("STA1", "STA2", "STA3")]
        assert assigned_all[col].tolist() == expected

    assigned_single = assign_clusters_from_context(
        df_new_event, reloaded, cluster_col="clusters_spectral_means"
    )
    assert "clusters_spectral_means" in assigned_single.columns
    assert "clusters_spectral_coefs" not in assigned_single.columns

    df_unknown = pd.DataFrame(
        [{"record_id": "EV_NEW/UNK_01", "seismic_id": "EV_NEW", "station_key": "STA_UNKNOWN"}]
    )
    with pytest.raises(ValueError, match="STA_UNKNOWN"):
        assign_clusters_from_context(
            df_unknown, reloaded, cluster_col="clusters_spectral_means"
        )


def test_persistence_seam4_model_binding_compatibility_and_legacy_rejection(
    tmp_path: Path,
):
    """Seam 4: vincula modelos ao contexto, diagnostica incompatibilidade e rejeita legado."""
    from dataclasses import replace

    from sklearn.dummy import DummyRegressor
    from sklearn.pipeline import Pipeline

    from evaluation import (
        build_model_binding,
        load_pipelines,
        save_pipelines,
        validate_model_binding,
    )

    prepared, _, _ = _make_controlled_experiment(tmp_path)
    context_dir = tmp_path / "saved_context"
    save_experiment_context(prepared, context_dir)
    reloaded = load_experiment_context(context_dir)

    pipe = Pipeline([("model", DummyRegressor(strategy="mean"))])
    pipe.fit([[0.0], [1.0]], [1.0, 2.0])

    bound_dir = tmp_path / "bound_pipelines"
    save_pipelines(
        {"Dummy with PSA clusters_spectral_means": pipe},
        str(bound_dir),
        experiment_context=reloaded,
    )
    loaded = load_pipelines(
        str(bound_dir),
        experiment_context=reloaded,
        require_binding=True,
    )
    assert "Dummy with PSA clusters_spectral_means" in loaded

    # Diagnóstico de incompatibilidade por magnitude, semente/context_hash ou K
    binding = build_model_binding(reloaded, cluster_col="clusters_spectral_means")
    validate_model_binding(binding, reloaded)

    wrong_mag = replace(reloaded, analysis_magnitude_column="magnitude")
    with pytest.raises(ValueError, match="magnitude"):
        validate_model_binding(binding, wrong_mag)

    wrong_hash = replace(reloaded, context_hash="f" * 64)
    with pytest.raises(ValueError, match="context_hash"):
        load_pipelines(str(bound_dir), experiment_context=wrong_hash, require_binding=True)

    # Artefato antigo sem vínculo (.meta.json ausente) é rejeitado com orientação clara
    legacy_dir = tmp_path / "legacy_pipelines"
    save_pipelines({"Legacy Model": pipe}, str(legacy_dir))
    with pytest.raises(ValueError, match="histórico|vínculo"):
        load_pipelines(str(legacy_dir), experiment_context=reloaded, require_binding=True)
