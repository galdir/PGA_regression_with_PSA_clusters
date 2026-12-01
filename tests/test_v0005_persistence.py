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
    """Cria publicação controlada com 4 estratos e LOF removendo 1 registro de treino."""
    periods = [0.1, 0.5, 1.0, 2.0]
    pga_rows = [
        # Estrato 1: Mw <= 6.08 (EV2 é forçado ao treino por ser o único com STA4)
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", gcmt_mw=5.8, pga=10.0),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", gcmt_mw=5.8, pga=11.0),
        _make_pga_row("EV1/STA3_01", "EV1", "STA3", "STA3_01", gcmt_mw=5.8, pga=12.0),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", gcmt_mw=6.0, pga=13.0),
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", gcmt_mw=6.0, pga=14.0),
        # Outlier extremo em PGA para ser removido pelo LOF sem sair do histórico pré-LOF
        _make_pga_row("EV2/STA3_01", "EV2", "STA3", "STA3_01", gcmt_mw=6.0, pga=5000.0),
        _make_pga_row("EV2/STA4_01", "EV2", "STA4", "STA4_01", gcmt_mw=6.0, pga=14.5),
        # Estrato 2: 6.08 < Mw <= 6.5
        _make_pga_row("EV3/STA1_01", "EV3", "STA1", "STA1_01", gcmt_mw=6.3, pga=15.0),
        _make_pga_row("EV3/STA2_01", "EV3", "STA2", "STA2_01", gcmt_mw=6.3, pga=16.0),
        _make_pga_row("EV4/STA1_01", "EV4", "STA1", "STA1_01", gcmt_mw=6.5, pga=17.0),
        _make_pga_row("EV4/STA2_01", "EV4", "STA2", "STA2_01", gcmt_mw=6.5, pga=18.0),
        _make_pga_row("EV4/STA3_01", "EV4", "STA3", "STA3_01", gcmt_mw=6.5, pga=19.0),
        # Estrato 3: 6.5 < Mw <= 7.2
        _make_pga_row("EV5/STA1_01", "EV5", "STA1", "STA1_01", gcmt_mw=6.8, pga=20.0),
        _make_pga_row("EV5/STA2_01", "EV5", "STA2", "STA2_01", gcmt_mw=6.8, pga=21.0),
        _make_pga_row("EV5/STA3_01", "EV5", "STA3", "STA3_01", gcmt_mw=6.8, pga=22.0),
        _make_pga_row("EV6/STA1_01", "EV6", "STA1", "STA1_01", gcmt_mw=7.1, pga=23.0),
        _make_pga_row("EV6/STA2_01", "EV6", "STA2", "STA2_01", gcmt_mw=7.1, pga=24.0),
        # Estrato 4: Mw > 7.2
        _make_pga_row("EV7/STA1_01", "EV7", "STA1", "STA1_01", gcmt_mw=7.5, pga=25.0),
        _make_pga_row("EV7/STA2_01", "EV7", "STA2", "STA2_01", gcmt_mw=7.5, pga=26.0),
        _make_pga_row("EV7/STA3_01", "EV7", "STA3", "STA3_01", gcmt_mw=7.5, pga=27.0),
        _make_pga_row("EV8/STA1_01", "EV8", "STA1", "STA1_01", gcmt_mw=7.8, pga=28.0),
        _make_pga_row("EV8/STA2_01", "EV8", "STA2", "STA2_01", gcmt_mw=7.8, pga=29.0),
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
        invalid_entries=[("EV2/STA1_01::H1", 1, "temporal_resolution")],
    )
    cfg = {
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
    """Seam 1: salvar e recarregar preserva protocolo, estratos, alvo racional, objetivos, evidências, pré/pós-LOF, hashes, perfis e mapas."""
    prepared, _, _ = _make_controlled_experiment(tmp_path)
    context_dir = tmp_path / "saved_context"

    saved = save_experiment_context(prepared, context_dir)
    reloaded = load_experiment_context(context_dir)

    assert reloaded.schema_version == "psa_v2_experiment_context_v2"
    assert reloaded.publication_version == "v0005"
    assert reloaded.analysis_magnitude_column == "gcmt_mw"
    assert reloaded.context_hash == saved.context_hash
    assert len(reloaded.input_hashes) == 7
    assert reloaded.input_hashes == prepared.diagnostics["input_hashes"]
    assert reloaded.period_grid == [0.1, 0.5, 1.0, 2.0]
    assert reloaded.history_policy["history_scope"] == "train_pre_lof"
    assert reloaded.config["random_state"] == 42
    assert "test_event_count" not in reloaded.config
    assert reloaded.config["lof_n_neighbors"] == 3

    # Identidade do protocolo, faixas com fechamento, alvo racional, desempate e controles numéricos
    split_info = reloaded.split["split_info"]
    assert split_info["protocol_id"] == "known_stations_mw_stratified_v2"
    assert split_info["protocol_version"] == "2.0"
    assert split_info["target_test_ratio"] == pytest.approx(0.2)
    assert split_info["target_test_ratio_rational"] == {
        "numerator": 1,
        "denominator": 5,
        "text": "1/5",
    }
    assert split_info["random_state"] == 42
    assert len(split_info["strata_definitions"]) == 4
    assert split_info["strata_definitions"][0]["upper_inclusive"] is True
    assert split_info["strata_definitions"][1]["lower_inclusive"] is False
    assert split_info["strata_definitions"][1]["upper_inclusive"] is True
    assert split_info["criteria_hierarchy"] == [
        "max_record_stratum_dev",
        "sum_record_stratum_dev",
        "total_record_dev",
        "max_event_stratum_dev",
        "sum_event_stratum_dev",
        "total_event_dev",
    ]
    assert split_info["tie_breaker_policy"] == {
        "order": "sorted_seismic_id_permuted_pcg64",
        "preference": "train_if_optima_preserved",
        "random_state": 42,
    }
    assert split_info["numerical_controls"]["target_interpretation"] == "canonical_decimal_rational"
    assert split_info["numerical_controls"]["certification_method"] == "exact_integer_lcm_grid_with_dual_bound"

    # Objetivos, evidências, contagens por faixa, IDs, estações e invariantes
    assert len(split_info["objective_vector"]) == 6
    assert len(split_info["objective_vector_rational"]) == 6
    assert len(split_info["optimization_evidence"]) == 6
    assert split_info["invariants"] == prepared.split_info["invariants"]
    assert split_info["strata"] == prepared.split_info["strata"]
    assert reloaded.split["train_event_ids"] == prepared.split_info["train_event_ids"]
    assert reloaded.split["test_event_ids"] == prepared.split_info["test_event_ids"]
    assert reloaded.split["train_stations"] == prepared.split_info["train_stations"]
    assert reloaded.split["test_stations"] == prepared.split_info["test_stations"]
    # Quantidade observada de Eventos preservada como resultado (não como restrição de entrada)
    assert reloaded.split["counts"]["test_events"] == len(reloaded.split["test_event_ids"])
    assert reloaded.split["counts"]["train_events"] == len(reloaded.split["train_event_ids"])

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
    assert "train_post_lof_by_stratum" in reloaded.split["counts"]
    assert reloaded.split["counts"]["train_pre_lof_records"] == len(pre_ids)
    assert reloaded.split["counts"]["train_post_lof_records"] == len(post_ids)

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


def test_persistence_seam1_rejects_legacy_context_removed_param_and_tampering(
    tmp_path: Path,
):
    """Seam 1: rejeita contexto v1, presença de test_event_count e adulteração de metadados/artefatos."""
    import json

    prepared, _, _ = _make_controlled_experiment(tmp_path)
    context_dir = tmp_path / "saved_context"
    save_experiment_context(prepared, context_dir)
    manifest_path = context_dir / "experiment_context.json"
    original_raw = manifest_path.read_text(encoding="utf-8")
    original_payload = json.loads(original_raw)

    # 1) Contexto anterior (v1) é rejeitado sem migração silenciosa
    v1_dir = tmp_path / "legacy_v1_context"
    v1_dir.mkdir(parents=True)
    for item in context_dir.iterdir():
        if item.name != "experiment_context.json":
            (v1_dir / item.name).write_bytes(item.read_bytes())
    v1_payload = json.loads(original_raw)
    v1_payload["schema_version"] = "psa_v2_experiment_context_v1"
    (v1_dir / "experiment_context.json").write_text(
        json.dumps(v1_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="esquema|protocolo|v1"):
        load_experiment_context(v1_dir)
    assert "known_stations_mw_stratified_v2" not in (
        json.loads((v1_dir / "experiment_context.json").read_text(encoding="utf-8"))
        .get("schema_version", "")
    )

    # 2) Presença de test_event_count na configuração do contexto gera erro de contrato
    with_test_event_count = json.loads(original_raw)
    with_test_event_count["config"]["test_event_count"] = None
    manifest_path.write_text(
        json.dumps(with_test_event_count, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="test_event_count"):
        load_experiment_context(context_dir)

    # 3) Adulteração no alvo racional, objetivos ou protocolo é detectada por context_hash
    for field_path in ("target_test_ratio_rational", "objective_vector", "protocol_id"):
        tampered = json.loads(original_raw)
        if field_path == "target_test_ratio_rational":
            tampered["split"]["split_info"]["target_test_ratio_rational"]["numerator"] = 2
        elif field_path == "objective_vector":
            tampered["split"]["split_info"]["objective_vector"][0] = 0.0
        else:
            tampered["split"]["split_info"]["protocol_id"] = "other_protocol"
        manifest_path.write_text(
            json.dumps(tampered, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="context_hash"):
            load_experiment_context(context_dir)

    # 4) Adulteração em artefato associado (support_counts.csv) também é detectada
    manifest_path.write_text(original_raw, encoding="utf-8")
    support_path = context_dir / "support_counts.csv"
    support_df = pd.read_csv(support_path, index_col="period_s")
    support_df.iloc[0, 0] = int(support_df.iloc[0, 0]) + 1
    support_df.to_csv(support_path, index_label="period_s")
    with pytest.raises(ValueError, match="context_hash"):
        load_experiment_context(context_dir)
    assert original_payload["schema_version"] == "psa_v2_experiment_context_v2"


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

    # STA1 em 0.5 s exclui EV2/STA1_01 (máscara em H1) e qualquer registro de teste
    train_sta1 = sorted(
        rid for rid in reloaded.split["train_pre_lof_record_ids"] if "/STA1_" in rid
    )
    assert "EV2/STA1_01" in train_sta1
    assert contributions["STA1"][0.1] == train_sta1
    assert contributions["STA1"][0.5] == [rid for rid in train_sta1 if rid != "EV2/STA1_01"]
    # STA3 mantém EV2/STA3_01 (removido pelo LOF na regressão, preservado no histórico)
    assert "EV2/STA3_01" in reloaded.split["lof_removed_record_ids"]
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
    """Seam 4: vincula modelos ao protocolo e contexto, diagnostica incompatibilidade, rejeita v1/legado e adulteração."""
    import json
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

    # Diagnóstico de incompatibilidade por protocolo, alvo racional, semente, magnitude ou context_hash
    binding = build_model_binding(reloaded, cluster_col="clusters_spectral_means")
    assert binding["binding_schema_version"] == "psa_v2_model_binding_v2"
    assert binding["context_schema_version"] == "psa_v2_experiment_context_v2"
    assert binding["split_protocol"]["protocol_id"] == "known_stations_mw_stratified_v2"
    assert binding["split_protocol"]["protocol_version"] == "2.0"
    assert binding["split_protocol"]["target_test_ratio_rational"] == {
        "numerator": 1,
        "denominator": 5,
        "text": "1/5",
    }
    assert binding["split_protocol"]["random_state"] == 42
    assert "test_event_count" not in binding
    assert "test_event_count" not in binding["split_protocol"]
    validate_model_binding(binding, reloaded)

    wrong_mag = replace(reloaded, analysis_magnitude_column="magnitude")
    with pytest.raises(ValueError, match="magnitude"):
        validate_model_binding(binding, wrong_mag)

    wrong_hash = replace(reloaded, context_hash="f" * 64)
    with pytest.raises(ValueError, match="context_hash"):
        load_pipelines(str(bound_dir), experiment_context=wrong_hash, require_binding=True)

    # Alteração no vínculo (.meta.json) de protocolo, alvo racional, semente ou parâmetro removido é detectada
    meta_path = bound_dir / "Dummy with PSA clusters_spectral_means.meta.json"
    original_meta_raw = meta_path.read_text(encoding="utf-8")

    tamper_cases = [
        ("protocol_id", "legacy_fixed_13", r"(?i)protocolo|protocol_id"),
        ("test_event_count", 13, r"test_event_count"),
        ("random_state", 99, r"(?i)random_state|semente"),
    ]
    for key, value, pattern in tamper_cases:
        tampered = json.loads(original_meta_raw)
        tampered["split_protocol"][key] = value
        meta_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            load_pipelines(str(bound_dir), experiment_context=reloaded, require_binding=True)

    tampered_ratio = json.loads(original_meta_raw)
    tampered_ratio["split_protocol"]["target_test_ratio_rational"]["numerator"] = 3
    meta_path.write_text(json.dumps(tampered_ratio, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)target_test_ratio_rational|alvo"):
        load_pipelines(str(bound_dir), experiment_context=reloaded, require_binding=True)

    # Vínculo v1 anterior (sem split_protocol ou binding_schema_version v1) é rejeitado
    v1_meta = json.loads(original_meta_raw)
    v1_meta["binding_schema_version"] = "psa_v2_model_binding_v1"
    v1_meta.pop("split_protocol", None)
    meta_path.write_text(json.dumps(v1_meta, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)vínculo|protocolo|v1"):
        load_pipelines(str(bound_dir), require_binding=True)

    # Artefato antigo sem vínculo (.meta.json ausente) é rejeitado com orientação clara
    legacy_dir = tmp_path / "legacy_pipelines"
    save_pipelines({"Legacy Model": pipe}, str(legacy_dir))
    with pytest.raises(ValueError, match="histórico|vínculo"):
        load_pipelines(str(legacy_dir), experiment_context=reloaded, require_binding=True)
