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
        # Estrato 1: Mw <= 6.08 (EV1 é mínimo global, EV2 é forçado ao treino por STA4, EV1B pode ir ao teste)
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", gcmt_mw=5.8, pga=10.0),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", gcmt_mw=5.8, pga=11.0),
        _make_pga_row("EV1/STA3_01", "EV1", "STA3", "STA3_01", gcmt_mw=5.8, pga=12.0),
        _make_pga_row("EV1B/STA1_01", "EV1B", "STA1", "STA1_01", gcmt_mw=5.9, pga=12.5),
        _make_pga_row("EV1B/STA2_01", "EV1B", "STA2", "STA2_01", gcmt_mw=5.9, pga=12.8),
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
        "use_lof": True,
        "k_values": {
            "spectral_coefs": 2,
            "spectral_means": 2,
            "spectral_horiz_means": 2,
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

    # Chamada direta com instância de ExperimentContext também valida e preserva integralmente
    direct_dir = tmp_path / "saved_context_direct"
    saved_direct = save_experiment_context(reloaded, direct_dir)
    reloaded_direct = load_experiment_context(direct_dir)
    assert saved_direct.context_hash == saved.context_hash
    assert reloaded_direct.context_hash == saved.context_hash

    import config

    assert reloaded.schema_version == "psa_v2_experiment_context_v7"
    assert reloaded.publication_version == "v0005"
    assert reloaded.analysis_magnitude_column == "gcmt_mw"
    assert reloaded.model_num_features == config.V2_MODEL_NUM_FEATURES
    assert reloaded.outlier_features == config.V2_OUTLIER_FEATURES
    expected_policy = {
        "active_representations": [
            "spectral_coefs",
            "spectral_means",
            "spectral_horiz_means",
        ],
        "encoding_modes": ["hard_kmeans", "kmeans_dist", "wpca"],
        "k_values": {
            "spectral_coefs": 2,
            "spectral_means": 2,
            "spectral_horiz_means": 2,
        },
        "profile_method": "log_hv_and_gmpe_ols_s2s_v1",
        "period_weighting": "sqrt_delta_log_period",
        "scaling_policy": "none",
        "n_init": 50,
        "s2s_covariates": list(config.V2_MODEL_NUM_FEATURES),
        "wpca_n_components_policy": "match_optimal_k",
        "wpca_sign_policy": "max_abs_loading_positive",
    }
    assert reloaded.site_encoding_policy == expected_policy
    assert "hv_epsilon" not in reloaded.config
    assert "hv_epsilon" not in reloaded.history_policy
    assert "hv_epsilon" not in reloaded.site_encoding_policy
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
    assert split_info["protocol_id"] == "known_stations_mw_stratified_v3"
    assert split_info["protocol_version"] == "3.0"
    assert split_info["magnitude_envelope"] == prepared.split_info["magnitude_envelope"]
    assert split_info["train_event_ids"] == reloaded.split["train_event_ids"]
    assert split_info["test_event_ids"] == reloaded.split["test_event_ids"]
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
    expected_profile_methods = {
        "spectral_coefs": "log_hv_geometric_mean",
        "spectral_means": "gmpe_ols_s2s_residual",
        "spectral_horiz_means": "gmpe_ols_s2s_residual",
    }
    for rep in (
        "spectral_coefs",
        "spectral_means",
        "spectral_horiz_means",
    ):
        pd.testing.assert_frame_equal(reloaded.profiles[rep], prepared.profiles[rep])
        assert reloaded.cluster_maps[rep] == prepared.cluster_maps[rep]
        rep_meta = reloaded.representations[rep]
        assert rep_meta["profile_method"] == expected_profile_methods[rep]
        assert rep_meta["period_weighting"] == "sqrt_delta_log_period"
        assert rep_meta["scaling_policy"] == "none"
        assert rep_meta["k"] == 2
        assert rep_meta["random_state"] == 42
        assert rep_meta["n_init"] == 50
        if rep == "spectral_coefs":
            assert "s2s_covariates" not in rep_meta
        else:
            assert rep_meta["s2s_covariates"] == config.V2_MODEL_NUM_FEATURES
        assert rep_meta["train_pre_lof_record_ids"] == pre_ids
        assert rep_meta["cluster_map"] == prepared.cluster_maps[rep]


def _recompute_manifest_hash(context_dir: Path, manifest_payload: dict[str, Any]) -> str:
    """Recalcula o SHA-256 canônico de um contexto em disco para testes de adulteração."""
    import hashlib
    import json

    support_df = pd.read_csv(
        context_dir / "support_counts.csv",
        index_col="period_s",
        float_precision="round_trip",
    )
    profiles: dict[str, pd.DataFrame] = {}
    reps: dict[str, dict[str, Any]] = {}
    for rep, meta in sorted(manifest_payload["representations"].items()):
        profile_file = meta.get("profile_file", f"profile_{rep}.csv")
        profiles[rep] = pd.read_csv(
            context_dir / profile_file,
            index_col="period_s",
            float_precision="round_trip",
        )
        reps[rep] = {
            k: v
            for k, v in meta.items()
            if k not in {"profile_file", "support_file"}
        }
    canonical = {
        "schema_version": str(manifest_payload["schema_version"]),
        "publication_version": str(manifest_payload["publication_version"]),
        "analysis_magnitude_column": str(manifest_payload["analysis_magnitude_column"]),
        "model_num_features": list(manifest_payload["model_num_features"]),
        "outlier_features": list(manifest_payload["outlier_features"]),
        "site_encoding_policy": manifest_payload["site_encoding_policy"],
        "reported_soil_policy": manifest_payload["reported_soil_policy"],
        "input_hashes": dict(sorted(manifest_payload["input_hashes"].items())),
        "config": manifest_payload["config"],
        "period_grid": [float(p) for p in manifest_payload["period_grid"]],
        "history_policy": manifest_payload["history_policy"],
        "split": manifest_payload["split"],
        "representations": reps,
        "site_encodings": manifest_payload["site_encodings"],
        "support_counts": {
            "columns": [str(c) for c in support_df.columns],
            "values": [[int(v) for v in row] for row in support_df.to_numpy()],
        },
        "profiles": {
            rep: {
                "columns": [str(c) for c in profiles[rep].columns],
                "values": [[float(v) for v in row] for row in profiles[rep].to_numpy()],
            }
            for rep in sorted(profiles.keys())
        },
    }
    raw = json.dumps(
        canonical,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def test_persistence_seam1_rejects_legacy_context_removed_param_and_tampering(
    tmp_path: Path,
):
    """Seam 1: rejeita contexto v1/v2, test_event_count e adulteração com ou sem recálculo de hash."""
    import copy
    from dataclasses import replace
    import json

    prepared, _, _ = _make_controlled_experiment(tmp_path)
    context_dir = tmp_path / "saved_context"
    saved = save_experiment_context(prepared, context_dir)
    manifest_path = context_dir / "experiment_context.json"
    original_raw = manifest_path.read_text(encoding="utf-8")
    original_payload = json.loads(original_raw)

    # 1) Contextos anteriores (v1, v2, v3, v4 e v5) são rejeitados sem migração silenciosa
    for legacy_idx, legacy_schema in enumerate(
        (
            "psa_v2_experiment_context_v1",
            "psa_v2_experiment_context_v2",
            "psa_v2_experiment_context_v3",
            "psa_v2_experiment_context_v4",
            "psa_v2_experiment_context_v5",
        )
    ):
        legacy_dir = tmp_path / f"legacy_context_{legacy_idx}"
        legacy_dir.mkdir(parents=True)
        for item in context_dir.iterdir():
            if item.name != "experiment_context.json":
                (legacy_dir / item.name).write_bytes(item.read_bytes())
        legacy_payload = json.loads(original_raw)
        legacy_payload["schema_version"] = legacy_schema
        (legacy_dir / "experiment_context.json").write_text(
            json.dumps(legacy_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="prepare_data\\(use_v2=True\\).*re-treine"):
            load_experiment_context(legacy_dir)

    # 2) Presença de test_event_count tem precedência inclusive sobre versão legada
    v2_with_count_dir = tmp_path / "legacy_v2_with_count"
    v2_with_count_dir.mkdir(parents=True)
    for item in context_dir.iterdir():
        if item.name != "experiment_context.json":
            (v2_with_count_dir / item.name).write_bytes(item.read_bytes())
    v2_with_count = json.loads(original_raw)
    v2_with_count["schema_version"] = "psa_v2_experiment_context_v2"
    v2_with_count["config"]["test_event_count"] = None
    (v2_with_count_dir / "experiment_context.json").write_text(
        json.dumps(v2_with_count, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="test_event_count"):
        load_experiment_context(v2_with_count_dir)

    with_test_event_count = json.loads(original_raw)
    with_test_event_count["config"]["test_event_count"] = None
    manifest_path.write_text(
        json.dumps(with_test_event_count, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="test_event_count"):
        load_experiment_context(context_dir)

    # 3) Adulteração sem recálculo de hash é detectada por context_hash antes das regras internas
    for field_path in (
        "target_test_ratio_rational",
        "objective_vector",
        "protocol_id",
        "site_encoding_policy",
        "profile_method",
    ):
        tampered = json.loads(original_raw)
        if field_path == "target_test_ratio_rational":
            tampered["split"]["split_info"]["target_test_ratio_rational"]["numerator"] = 2
        elif field_path == "objective_vector":
            tampered["split"]["split_info"]["objective_vector"][0] = 0.0
        elif field_path == "site_encoding_policy":
            tampered["site_encoding_policy"]["n_init"] = 10
        elif field_path == "profile_method":
            tampered["representations"]["spectral_coefs"]["profile_method"] = "legacy_hv"
        else:
            tampered["split"]["split_info"]["protocol_id"] = "other_protocol"
        manifest_path.write_text(
            json.dumps(tampered, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="context_hash"):
            load_experiment_context(context_dir)

    # 4) Adulteração COM recálculo de context_hash viola regras de protocolo, envelope e invariantes
    def _write_tampered_rehashed(mutator: Any) -> None:
        tampered = copy.deepcopy(original_payload)
        mutator(tampered)
        tampered["context_hash"] = _recompute_manifest_hash(context_dir, tampered)
        manifest_path.write_text(
            json.dumps(tampered, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    tamper_rehash_cases = [
        (
            lambda p: p["split"]["split_info"].__setitem__(
                "protocol_id", "known_stations_mw_stratified_v2"
            ),
            r"Protocolo de split incompatível",
        ),
        (
            lambda p: p["split"]["split_info"]["magnitude_envelope"].__setitem__(
                "train_pre_lof_min_mw",
                p["split"]["split_info"]["magnitude_envelope"]["eligible_min_mw"] + 0.1,
            ),
            r"Faixas inválidas",
        ),
        (
            lambda p: p["split"]["split_info"]["magnitude_envelope"].__setitem__(
                "magnitude_column", "magnitude"
            ),
            r"Coluna de magnitude",
        ),
        (
            lambda p: p["split"]["split_info"]["magnitude_envelope"].__setitem__(
                "min_event_ids", [p["split"]["test_event_ids"][0]]
            ),
            r"devem intersectar 'train_event_ids'",
        ),
        (
            lambda p: p["split"]["split_info"]["magnitude_envelope"].__setitem__(
                "test_min_mw",
                p["split"]["split_info"]["magnitude_envelope"]["eligible_min_mw"],
            ),
            r"se e somente se 'min_event_ids' intersectar 'test_event_ids'",
        ),
        (
            lambda p: p["split"]["split_info"]["magnitude_envelope"].__setitem__(
                "test_min_mw", True
            ),
            r"número finito não-booleano",
        ),
        (
            lambda p: p["split"]["split_info"]["magnitude_envelope"].__setitem__(
                "test_max_mw", float("inf")
            ),
            r"número finito não-booleano",
        ),
        (
            lambda p: p["split"]["split_info"]["invariants"].__setitem__(
                "test_mw_within_train_envelope", False
            ),
            r"test_mw_within_train_envelope",
        ),
        (
            lambda p: p["split"]["split_info"]["invariants"].__setitem__(
                "test_mw_within_train_envelope", 1
            ),
            r"test_mw_within_train_envelope",
        ),
        (
            lambda p: p["split"]["split_info"].__setitem__(
                "train_event_ids", p["split"]["train_event_ids"][:-1]
            ),
            r"Divergência",
        ),
        (
            lambda p: p.__setitem__(
                "model_num_features", list(reversed(p["model_num_features"]))
            ),
            r"model_num_features",
        ),
        (
            lambda p: p.__setitem__(
                "outlier_features", list(reversed(p["outlier_features"]))
            ),
            r"outlier_features",
        ),
        (
            lambda p: p.__setitem__("model_num_features", []),
            r"model_num_features",
        ),
        (
            lambda p: p.__setitem__(
                "model_num_features", p["model_num_features"][:-1] + [p["model_num_features"][0]]
            ),
            r"model_num_features",
        ),
        (
            lambda p: p.__setitem__("outlier_features", ["gcmt_mw", ""]),
            r"outlier_features",
        ),
        (
            lambda p: p["site_encoding_policy"].__setitem__("profile_method", "legacy_hv"),
            r"site_encoding_policy\.profile_method",
        ),
        (
            lambda p: p["site_encoding_policy"].__setitem__("period_weighting", "uniform"),
            r"site_encoding_policy\.period_weighting",
        ),
        (
            lambda p: p["site_encoding_policy"].__setitem__("scaling_policy", "minmax"),
            r"site_encoding_policy\.scaling_policy",
        ),
        (
            lambda p: p["site_encoding_policy"].__setitem__("n_init", 10),
            r"site_encoding_policy\.n_init",
        ),
        (
            lambda p: p["site_encoding_policy"].__setitem__(
                "s2s_covariates", list(reversed(p["site_encoding_policy"]["s2s_covariates"]))
            ),
            r"site_encoding_policy\.s2s_covariates",
        ),
        (
            lambda p: p["representations"]["spectral_coefs"].__setitem__(
                "profile_method", "gmpe_ols_s2s_residual"
            ),
            r"representations\.spectral_coefs\.profile_method",
        ),
        (
            lambda p: p["representations"]["spectral_means"].__setitem__(
                "profile_method", "log_hv_geometric_mean"
            ),
            r"representations\.spectral_means\.profile_method",
        ),
        (
            lambda p: p["representations"]["spectral_means"].__setitem__(
                "period_weighting", "uniform"
            ),
            r"representations\.spectral_means\.period_weighting",
        ),
        (
            lambda p: p["representations"]["spectral_means"].__setitem__(
                "scaling_policy", "minmax"
            ),
            r"representations\.spectral_means\.scaling_policy",
        ),
        (
            lambda p: p["representations"]["spectral_means"].__setitem__("n_init", 10),
            r"representations\.spectral_means\.n_init",
        ),
        (
            lambda p: p["representations"]["spectral_means"].__setitem__(
                "s2s_covariates", ["gcmt_mw"]
            ),
            r"representations\.spectral_means\.s2s_covariates",
        ),
        (
            lambda p: p["config"].__setitem__("hv_epsilon", 1e-6),
            r"hv_epsilon",
        ),
        (
            lambda p: p["history_policy"].__setitem__("hv_epsilon", 1e-6),
            r"hv_epsilon",
        ),
        (
            lambda p: p["site_encoding_policy"].__setitem__("hv_epsilon", 1e-6),
            r"hv_epsilon",
        ),
    ]
    for mutator, pattern in tamper_rehash_cases:
        _write_tampered_rehashed(mutator)
        with pytest.raises(ValueError, match=pattern):
            load_experiment_context(context_dir)

    # 4b) Omissão de model_num_features / outlier_features / site_encoding_policy e reordenação sem recálculo de hash
    for missing_key in ("model_num_features", "outlier_features", "site_encoding_policy"):
        tampered_missing = copy.deepcopy(original_payload)
        tampered_missing.pop(missing_key, None)
        manifest_path.write_text(
            json.dumps(tampered_missing, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=missing_key):
            load_experiment_context(context_dir)

    # 4b) Reordenação sem recálculo de hash também é rejeitada
    tampered_no_rehash = copy.deepcopy(original_payload)
    tampered_no_rehash["model_num_features"] = list(
        reversed(tampered_no_rehash["model_num_features"])
    )
    manifest_path.write_text(
        json.dumps(tampered_no_rehash, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"context_hash|model_num_features"):
        load_experiment_context(context_dir)

    # 5) Chamada direta a save_experiment_context com instância adulterada também falha
    tampered_split = copy.deepcopy(saved.split)
    tampered_split["split_info"]["invariants"]["test_mw_within_train_envelope"] = False
    tampered_ctx = replace(saved, split=tampered_split)
    with pytest.raises(ValueError, match="test_mw_within_train_envelope"):
        save_experiment_context(tampered_ctx, tmp_path / "tampered_direct_save")

    reordered_features = list(reversed(saved.model_num_features))
    tampered_features_ctx = replace(saved, model_num_features=reordered_features)
    with pytest.raises(ValueError, match="model_num_features"):
        save_experiment_context(tampered_features_ctx, tmp_path / "tampered_direct_features")

    tampered_policy_ctx = replace(
        saved, site_encoding_policy={**saved.site_encoding_policy, "n_init": 10}
    )
    with pytest.raises(ValueError, match="site_encoding_policy"):
        save_experiment_context(tampered_policy_ctx, tmp_path / "tampered_direct_policy")

    tampered_eps_ctx = replace(saved, history_policy={**saved.history_policy, "hv_epsilon": 1e-6})
    with pytest.raises(ValueError, match="hv_epsilon"):
        save_experiment_context(tampered_eps_ctx, tmp_path / "tampered_direct_eps")

    # 6) Adulteração em artefato associado (support_counts.csv) também é detectada
    manifest_path.write_text(original_raw, encoding="utf-8")
    support_path = context_dir / "support_counts.csv"
    support_df = pd.read_csv(support_path, index_col="period_s")
    support_df.iloc[0, 0] = int(support_df.iloc[0, 0]) + 1
    support_df.to_csv(support_path, index_label="period_s")
    with pytest.raises(ValueError, match="context_hash"):
        load_experiment_context(context_dir)
    assert original_payload["schema_version"] == "psa_v2_experiment_context_v7"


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
        {
            "Dummy": pipe,
            "Dummy with PSA clusters_spectral_means": pipe,
            "Dummy with PSA clusters_spectral_coefs": pipe,
        },
        str(bound_dir),
        experiment_context=reloaded,
    )
    loaded = load_pipelines(
        str(bound_dir),
        experiment_context=reloaded,
        require_binding=True,
    )
    assert "Dummy" in loaded
    assert "Dummy with PSA clusters_spectral_means" in loaded
    assert "Dummy with PSA clusters_spectral_coefs" in loaded

    # Diagnóstico de incompatibilidade por protocolo, alvo racional, semente, magnitude, envelope, política ou context_hash
    import config

    expected_policy = {
        "active_representations": [
            "spectral_coefs",
            "spectral_means",
            "spectral_horiz_means",
        ],
        "encoding_modes": ["hard_kmeans", "kmeans_dist", "wpca"],
        "k_values": {
            "spectral_coefs": 2,
            "spectral_means": 2,
            "spectral_horiz_means": 2,
        },
        "profile_method": "log_hv_and_gmpe_ols_s2s_v1",
        "period_weighting": "sqrt_delta_log_period",
        "scaling_policy": "none",
        "n_init": 50,
        "s2s_covariates": list(config.V2_MODEL_NUM_FEATURES),
        "wpca_n_components_policy": "match_optimal_k",
        "wpca_sign_policy": "max_abs_loading_positive",
    }

    baseline_binding = build_model_binding(reloaded, cluster_col=None)
    assert baseline_binding["binding_schema_version"] == "psa_v2_model_binding_v7"
    assert baseline_binding["context_schema_version"] == "psa_v2_experiment_context_v7"
    assert baseline_binding["site_encoding_policy"] == expected_policy
    assert baseline_binding["variant_id"] is None
    assert baseline_binding["variant_binding"] is None
    validate_model_binding(baseline_binding, reloaded)

    coefs_binding = build_model_binding(reloaded, cluster_col="clusters_spectral_coefs")
    assert coefs_binding["variant_binding"]["profile_method"] == "log_hv_geometric_mean"
    validate_model_binding(coefs_binding, reloaded)

    binding = build_model_binding(reloaded, cluster_col="clusters_spectral_means")
    env = reloaded.split["split_info"]["magnitude_envelope"]
    assert binding["binding_schema_version"] == "psa_v2_model_binding_v7"
    assert binding["context_schema_version"] == "psa_v2_experiment_context_v7"
    assert binding["model_num_features"] == config.V2_MODEL_NUM_FEATURES
    assert binding["site_encoding_policy"] == expected_policy
    assert binding["variant_binding"]["profile_method"] == "gmpe_ols_s2s_residual"
    assert binding["split_protocol"]["protocol_id"] == "known_stations_mw_stratified_v3"
    assert binding["split_protocol"]["protocol_version"] == "3.0"
    assert (
        binding["split_protocol"]["magnitude_envelope_policy"]
        == "at_least_one_min_and_max_in_train"
    )
    assert binding["split_protocol"]["train_pre_lof_mw_range"] == [
        env["train_pre_lof_min_mw"],
        env["train_pre_lof_max_mw"],
    ]
    assert binding["split_protocol"]["target_test_ratio_rational"] == {
        "numerator": 1,
        "denominator": 5,
        "text": "1/5",
    }
    assert binding["split_protocol"]["random_state"] == 42
    assert "test_event_count" not in binding
    assert "test_event_count" not in binding["split_protocol"]
    validate_model_binding(binding, reloaded)

    # load_pipelines com require_binding=True sem experiment_context valida estrutura v3
    loaded_without_ctx = load_pipelines(str(bound_dir), require_binding=True)
    assert "Dummy with PSA clusters_spectral_means" in loaded_without_ctx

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

    # Adulteração estrutural de magnitude_envelope_policy e train_pre_lof_mw_range é detectada mesmo sem experiment_context
    structural_cases = [
        (
            lambda m: m["split_protocol"].__setitem__("magnitude_envelope_policy", "none"),
            r"magnitude_envelope_policy",
        ),
        (
            lambda m: m["split_protocol"].pop("magnitude_envelope_policy", None),
            r"ausentes ou inválidos",
        ),
        (
            lambda m: m["split_protocol"].__setitem__("train_pre_lof_mw_range", [7.8, 5.8]),
            r"train_pre_lof_mw_range",
        ),
        (
            lambda m: m["split_protocol"].__setitem__("train_pre_lof_mw_range", [True, 7.8]),
            r"train_pre_lof_mw_range",
        ),
        (
            lambda m: m["split_protocol"].__setitem__("train_pre_lof_mw_range", [5.8, float("inf")]),
            r"train_pre_lof_mw_range",
        ),
        (
            lambda m: m["split_protocol"].__setitem__("train_pre_lof_mw_range", [5.8]),
            r"train_pre_lof_mw_range",
        ),
        (
            lambda m: m.pop("model_num_features", None),
            r"model_num_features",
        ),
        (
            lambda m: m.__setitem__("model_num_features", []),
            r"model_num_features",
        ),
        (
            lambda m: m.__setitem__("model_num_features", ["gcmt_mw", ""]),
            r"model_num_features",
        ),
        (
            lambda m: m.__setitem__("model_num_features", ["gcmt_mw", "gcmt_mw"]),
            r"model_num_features",
        ),
        (
            lambda m: m.pop("site_encoding_policy", None),
            r"site_encoding_policy",
        ),
        (
            lambda m: m["site_encoding_policy"].__setitem__("n_init", 10),
            r"site_encoding_policy\.n_init",
        ),
        (
            lambda m: m["site_encoding_policy"].__setitem__("hv_epsilon", 1e-6),
            r"hv_epsilon",
        ),
        (
            lambda m: m["variant_binding"].pop("profile_method", None),
            r"profile_method|campos ausentes",
        ),
        (
            lambda m: m["variant_binding"].__setitem__(
                "profile_method", "log_hv_geometric_mean"
            ),
            r"profile_method",
        ),
    ]
    for mutator, pattern in structural_cases:
        tampered = json.loads(original_meta_raw)
        mutator(tampered)
        meta_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            load_pipelines(str(bound_dir), require_binding=True)

    # Divergência posicional de model_num_features contra o contexto é diagnosticada ANTES de context_hash
    reordered_meta = json.loads(original_meta_raw)
    reordered_meta["model_num_features"] = list(reversed(reordered_meta["model_num_features"]))
    reordered_meta["context_hash"] = "0" * 64
    meta_path.write_text(json.dumps(reordered_meta, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="model_num_features"):
        load_pipelines(str(bound_dir), experiment_context=reloaded, require_binding=True)

    # Divergência de site_encoding_policy e variant_binding.profile_method é diagnosticada ANTES de context_hash
    divergent_policy_binding = json.loads(original_meta_raw)
    divergent_policy_binding["site_encoding_policy"]["n_init"] = 10
    divergent_policy_binding["context_hash"] = "0" * 64
    with pytest.raises(ValueError, match="site_encoding_policy"):
        validate_model_binding(divergent_policy_binding, reloaded)

    divergent_rep_binding = json.loads(original_meta_raw)
    divergent_rep_binding["variant_binding"]["profile_method"] = "custom_s2s_method"
    divergent_rep_binding["context_hash"] = "0" * 64
    with pytest.raises(ValueError, match="profile_method"):
        validate_model_binding(divergent_rep_binding, reloaded)

    # Divergência de train_pre_lof_mw_range contra o contexto é diagnosticada ANTES de context_hash
    divergent_range = json.loads(original_meta_raw)
    divergent_range["split_protocol"]["train_pre_lof_mw_range"] = [
        env["train_pre_lof_min_mw"],
        env["train_pre_lof_max_mw"] + 0.2,
    ]
    divergent_range["context_hash"] = "0" * 64
    meta_path.write_text(json.dumps(divergent_range, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="train_pre_lof_mw_range"):
        load_pipelines(str(bound_dir), experiment_context=reloaded, require_binding=True)

    tampered_ratio = json.loads(original_meta_raw)
    tampered_ratio["split_protocol"]["target_test_ratio_rational"]["numerator"] = 3
    meta_path.write_text(json.dumps(tampered_ratio, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)target_test_ratio_rational|alvo"):
        load_pipelines(str(bound_dir), experiment_context=reloaded, require_binding=True)

    # Vínculos anteriores (v1, v2, v3, v4 e v5) são rejeitados com orientação de regeneração e retreinamento
    for legacy_version in (
        "psa_v2_model_binding_v1",
        "psa_v2_model_binding_v2",
        "psa_v2_model_binding_v3",
        "psa_v2_model_binding_v4",
        "psa_v2_model_binding_v5",
    ):
        legacy_meta = json.loads(original_meta_raw)
        legacy_meta["binding_schema_version"] = legacy_version
        if legacy_version == "psa_v2_model_binding_v1":
            legacy_meta.pop("split_protocol", None)
        meta_path.write_text(json.dumps(legacy_meta, indent=2), encoding="utf-8")
        with pytest.raises(ValueError, match="prepare_data\\(use_v2=True\\).*re-treine"):
            load_pipelines(str(bound_dir), require_binding=True)

    # Precedência de test_event_count sobre versão legada no vínculo
    legacy_with_count = json.loads(original_meta_raw)
    legacy_with_count["binding_schema_version"] = "psa_v2_model_binding_v2"
    legacy_with_count["split_protocol"]["test_event_count"] = 13
    meta_path.write_text(json.dumps(legacy_with_count, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="test_event_count"):
        load_pipelines(str(bound_dir), require_binding=True)

    # Artefato antigo sem vínculo (.meta.json ausente) é rejeitado com orientação clara
    legacy_dir = tmp_path / "legacy_pipelines"
    save_pipelines({"Legacy Model": pipe}, str(legacy_dir))
    with pytest.raises(ValueError, match="histórico|vínculo"):
        load_pipelines(str(legacy_dir), experiment_context=reloaded, require_binding=True)


def test_persistence_existing_v4_scientific_results_preserved_readonly_and_rejected():
    """Artefatos existentes em paper_1_results_revised/ permanecem intactos e respeitam o contrato v5."""
    import hashlib
    import json

    from evaluation import load_pipelines

    results_root = Path(__file__).resolve().parents[1] / "paper_1_results_revised"
    context_dir = results_root / "experiment_context"
    pipelines_dir = results_root / "trained_pipelines"
    tracked_files = sorted(
        p for p in [*context_dir.rglob("*"), *pipelines_dir.rglob("*")] if p.is_file()
    )
    assert tracked_files, "Esperava artefatos existentes em paper_1_results_revised/"
    hashes_before = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked_files
    }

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

    hashes_after = {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in tracked_files
    }
    assert hashes_before == hashes_after


def test_persistence_use_lof_roundtrip_tampering_and_v5_backcompat(tmp_path: Path):
    """Valida use_lof em ExperimentContext: roundtrip, divergência de hash, rejeição de adulteração e retrocompatibilidade v5."""
    import json
    from dataclasses import replace

    from evaluation import build_model_binding
    from psa_v2 import _compute_context_hash, load_and_validate_psa_v2

    # Prepara experimento controlado com use_lof=True e use_lof=False
    prepared_on, pga_path, psa_dir = _make_controlled_experiment(tmp_path / "on")
    prepared_off = prepare_data(
        cluster_col="all",
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        random_state=42,
        prep_config={
            "target_test_ratio": 0.2,
            "lof_n_neighbors": 3,
            "use_lof": False,
            "k_values": {
                "spectral_coefs": 2,
                "spectral_means": 2,
                "spectral_horiz_means": 2,
            },
        },
    )

    dir_on = tmp_path / "ctx_on"
    dir_off = tmp_path / "ctx_off"
    ctx_on = save_experiment_context(prepared_on, dir_on)
    ctx_off = save_experiment_context(prepared_off, dir_off)
    reloaded_off = load_experiment_context(dir_off)

    assert reloaded_off.schema_version == "psa_v2_experiment_context_v7"
    assert reloaded_off.config["use_lof"] is False
    assert reloaded_off.history_policy["lof_applied_to"] == "none"
    assert reloaded_off.split["lof_removed_record_ids"] == []
    assert reloaded_off.split["counts"]["lof_removed_records"] == 0

    assert ctx_on.config["use_lof"] is True
    assert ctx_on.history_policy["lof_applied_to"] == "train_regression_only"
    assert len(ctx_on.split["lof_removed_record_ids"]) > 0
    assert ctx_on.context_hash != reloaded_off.context_hash
    assert reloaded_off.cluster_maps == ctx_on.cluster_maps
    pd.testing.assert_frame_equal(reloaded_off.support_counts, ctx_on.support_counts)

    binding_off = build_model_binding(reloaded_off, cluster_col="clusters_spectral_means")
    assert binding_off["binding_schema_version"] == "psa_v2_model_binding_v7"

    def _recompute_hash_and_write(manifest_path: Path, payload: dict[str, Any], ctx_ref) -> None:
        representations_clean = {
            rep: {k: v for k, v in meta.items() if k not in {"profile_file", "support_file"}}
            for rep, meta in payload["representations"].items()
        }
        payload["context_hash"] = _compute_context_hash(
            schema_version=payload["schema_version"],
            publication_version=payload["publication_version"],
            analysis_magnitude_column=payload["analysis_magnitude_column"],
            model_num_features=payload["model_num_features"],
            outlier_features=payload["outlier_features"],
            site_encoding_policy=payload["site_encoding_policy"],
            reported_soil_policy=payload["reported_soil_policy"],
            input_hashes=payload["input_hashes"],
            config_payload=payload["config"],
            period_grid=payload["period_grid"],
            history_policy=payload["history_policy"],
            split_payload=payload["split"],
            representations_payload=representations_clean,
            site_encodings_payload=payload["site_encodings"],
            support_counts=ctx_ref.support_counts,
            profiles=ctx_ref.profiles,
        )
        manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    manifest_off_path = dir_off / "experiment_context.json"
    original_off_raw = manifest_off_path.read_text(encoding="utf-8")

    # 1) use_lof não-booleano mesmo com context_hash recalculado
    for bad_val in ("false", 0, None):
        tampered = json.loads(original_off_raw)
        tampered["config"]["use_lof"] = bad_val
        _recompute_hash_and_write(manifest_off_path, tampered, reloaded_off)
        with pytest.raises(ValueError, match="use_lof"):
            load_experiment_context(dir_off)

    # 2) Contradição entre use_lof e history_policy["lof_applied_to"]
    tampered = json.loads(original_off_raw)
    tampered["history_policy"]["lof_applied_to"] = "train_regression_only"
    _recompute_hash_and_write(manifest_off_path, tampered, reloaded_off)
    with pytest.raises(ValueError, match="lof_applied_to|use_lof"):
        load_experiment_context(dir_off)

    # 3) use_lof=False com lof_removed_record_ids não vazio
    tampered = json.loads(original_off_raw)
    tampered["split"]["lof_removed_record_ids"] = ["EV2/STA3_01"]
    _recompute_hash_and_write(manifest_off_path, tampered, reloaded_off)
    with pytest.raises(ValueError, match="lof_removed_record_ids|use_lof"):
        load_experiment_context(dir_off)

    # 4) use_lof=False com lof_removed_records != 0
    tampered = json.loads(original_off_raw)
    tampered["split"]["counts"]["lof_removed_records"] = 1
    _recompute_hash_and_write(manifest_off_path, tampered, reloaded_off)
    with pytest.raises(ValueError, match="lof_removed_records|use_lof"):
        load_experiment_context(dir_off)

    # 5) use_lof ausente com lof_applied_to == "none" é rejeitado
    tampered = json.loads(original_off_raw)
    tampered["config"].pop("use_lof", None)
    _recompute_hash_and_write(manifest_off_path, tampered, reloaded_off)
    with pytest.raises(ValueError, match="use_lof|lof_applied_to"):
        load_experiment_context(dir_off)

    # 6) Retrocompatibilidade: contexto v5 pré-existente sem 'use_lof' com lof_applied_to == 'train_regression_only' é aceito
    manifest_on_path = dir_on / "experiment_context.json"
    legacy_v5_payload = json.loads(manifest_on_path.read_text(encoding="utf-8"))
    legacy_v5_payload["config"].pop("use_lof", None)
    _recompute_hash_and_write(manifest_on_path, legacy_v5_payload, ctx_on)
    loaded_legacy_v5 = load_experiment_context(dir_on)
    assert loaded_legacy_v5.history_policy["lof_applied_to"] == "train_regression_only"
    assert "use_lof" not in loaded_legacy_v5.config
