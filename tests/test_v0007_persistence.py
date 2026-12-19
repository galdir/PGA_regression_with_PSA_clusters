"""Testes de persistência de contexto v7, reported_soil_policy e vínculo de modelos v7 para soil_class."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from data_preparation import (
    assign_site_encodings_from_context,
    build_model_binding,
    load_experiment_context,
    prepare_data,
    save_experiment_context,
    validate_model_binding,
)
from evaluation import load_pipelines, save_pipelines
from psa_v2 import (
    REPORTED_SOIL_MACROCLASSES,
    REPORTED_SOIL_TAXONOMY_VERSION,
    REPORTED_SOIL_TYPE_TO_CLASS,
    _compute_context_hash,
    validate_binding_structure,
)
from test_v0005_site_encodings import _make_site_encoding_fixture


def _recompute_v7_hash(manifest_path: Path, payload: dict[str, Any], ctx_ref: Any) -> None:
    reps_clean = {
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
        representations_payload=reps_clean,
        site_encodings_payload=payload["site_encodings"],
        support_counts=ctx_ref.support_counts,
        profiles=ctx_ref.profiles,
    )
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def test_v7_context_roundtrip_and_assign_soil_class_without_psa(tmp_path: Path):
    """Persiste v7 com reported_soil_policy e site_encodings['soil_class'] e aplica sem PSA."""
    pga_path, psa_dir, cfg = _make_site_encoding_fixture(tmp_path)
    prepared = prepare_data(
        cluster_col="all",
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        random_state=42,
    )

    ctx_dir = tmp_path / "ctx_v7"
    saved = save_experiment_context(prepared, ctx_dir)
    reloaded = load_experiment_context(ctx_dir)

    assert saved.schema_version == "psa_v2_experiment_context_v7"
    assert reloaded.schema_version == "psa_v2_experiment_context_v7"
    assert reloaded.context_hash == saved.context_hash

    # Round-trip direto a partir de ExperimentContext
    direct_dir = tmp_path / "ctx_v7_direct"
    saved_direct = save_experiment_context(reloaded, direct_dir)
    assert saved_direct.context_hash == saved.context_hash

    # reported_soil_policy completo
    soil_policy = reloaded.reported_soil_policy
    assert soil_policy is not None
    assert soil_policy["taxonomy_version"] == REPORTED_SOIL_TAXONOMY_VERSION
    assert soil_policy["macroclasses"] == list(REPORTED_SOIL_MACROCLASSES)
    assert soil_policy["mapping"] == {
        k: REPORTED_SOIL_TYPE_TO_CLASS[k] for k in sorted(REPORTED_SOIL_TYPE_TO_CLASS.keys())
    }
    assert soil_policy["monotonic_transition_required"] is True
    assert soil_policy["unique_valid_macroclass_required"] is True

    # site_encodings contém 9 variantes espectrais + soil_class = 10
    assert len(reloaded.site_encoding_specs) == 10
    assert "soil_class" in reloaded.site_encoding_specs
    assert reloaded.site_encoding_specs["soil_class"] == prepared.site_encoding_specs["soil_class"]
    assert reloaded.site_encoding_maps["soil_class"] == prepared.site_encoding_maps["soil_class"]

    # manifesto JSON registra k = None para soil_class
    manifest = json.loads((ctx_dir / "experiment_context.json").read_text(encoding="utf-8"))
    assert manifest["site_encodings"]["variants"]["soil_class"]["k"] is None
    assert manifest["site_encodings"]["variants"]["soil_class"]["is_categorical"] is True

    # Aplicação sem PSA em novos Eventos de Estações conhecidas
    known_stations = sorted(reloaded.site_encoding_maps["soil_class"].keys())[:2]
    new_event_df = pd.DataFrame(
        {
            "record_id": ["NEW_EV/S1", "NEW_EV/S2"],
            "seismic_id": ["NEW_EV", "NEW_EV"],
            "station_key": known_stations,
            "gcmt_mw": [6.4, 6.4],
        }
    )

    assigned_soil = assign_site_encodings_from_context(
        new_event_df, reloaded, variants="soil_class"
    )
    assert assigned_soil is not new_event_df
    assert "soil_class" in assigned_soil.columns
    assert "clusters_spectral_means" not in assigned_soil.columns
    assert list(assigned_soil["soil_class"]) == [
        reloaded.site_encoding_maps["soil_class"][st] for st in known_stations
    ]

    assigned_all = assign_site_encodings_from_context(new_event_df, reloaded, variants="all")
    assert "soil_class" in assigned_all.columns
    assert "wpca_spectral_means_pc0" in assigned_all.columns

    # Estação desconhecida falha explicitamente
    with pytest.raises(ValueError, match="Estação sem codificação"):
        assign_site_encodings_from_context(
            pd.DataFrame({"station_key": ["STA_UNKNOWN"]}),
            reloaded,
            variants="soil_class",
        )


def test_v7_context_rejects_legacy_v1_v6_tampering_and_soil_contradictions(tmp_path: Path):
    """load_experiment_context rejeita v1-v6, hash adulterado e contradições de soil_class."""
    pga_path, psa_dir, cfg = _make_site_encoding_fixture(tmp_path)
    prepared = prepare_data(
        cluster_col="all",
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        random_state=42,
    )
    ctx_dir = tmp_path / "ctx_v7"
    ctx = save_experiment_context(prepared, ctx_dir)
    manifest_path = ctx_dir / "experiment_context.json"
    original_raw = manifest_path.read_text(encoding="utf-8")

    # 1. Rejeita v1..v6 explicitamente
    for legacy_ver in (
        "psa_v2_experiment_context_v1",
        "psa_v2_experiment_context_v2",
        "psa_v2_experiment_context_v3",
        "psa_v2_experiment_context_v4",
        "psa_v2_experiment_context_v5",
        "psa_v2_experiment_context_v6",
    ):
        tampered = json.loads(original_raw)
        tampered["schema_version"] = legacy_ver
        manifest_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
        with pytest.raises(ValueError, match="prepare_data\\(use_v2=True\\).*re-treine"):
            load_experiment_context(ctx_dir)

    # 2. Adulteração de reported_soil_policy sem recalcular hash dispara erro de hash
    tampered_soil_policy = json.loads(original_raw)
    tampered_soil_policy["reported_soil_policy"]["monotonic_transition_required"] = False
    manifest_path.write_text(json.dumps(tampered_soil_policy, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="context_hash"):
        load_experiment_context(ctx_dir)

    # 3. Adulteração de mapa de soil_class sem recalcular hash dispara erro de hash
    tampered_map = json.loads(original_raw)
    first_station = next(iter(tampered_map["site_encodings"]["variants"]["soil_class"]["map"]))
    tampered_map["site_encodings"]["variants"]["soil_class"]["map"][first_station] = "soft_alluvial"
    manifest_path.write_text(json.dumps(tampered_map, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="context_hash"):
        load_experiment_context(ctx_dir)

    # 4. Contradições internas mesmo com context_hash recalculado
    contradictions: list[tuple[Any, str]] = [
        (
            lambda p: p["reported_soil_policy"].__setitem__("taxonomy_version", "wrong_v0"),
            r"reported_soil_policy|taxonomy_version",
        ),
        (
            lambda p: p["reported_soil_policy"].__setitem__("macroclasses", ["rock"]),
            r"reported_soil_policy|macroclasses",
        ),
        (
            lambda p: p["reported_soil_policy"].__setitem__("monotonic_transition_required", False),
            r"reported_soil_policy|monotonic_transition_required",
        ),
        (
            lambda p: p["reported_soil_policy"]["mapping"].__setitem__("ROCA", "soft_alluvial"),
            r"reported_soil_policy|mapping",
        ),
        (
            lambda p: p["site_encodings"]["variants"]["soil_class"]["map"].__setitem__(
                first_station, "invalid_macroclass"
            ),
            r"soil_class|invalid_macroclass|macroclasse",
        ),
        (
            lambda p: p["site_encodings"]["variants"]["soil_class"].__setitem__("k", 4),
            r"soil_class|k",
        ),
    ]
    for mutator, pattern in contradictions:
        tampered = json.loads(original_raw)
        mutator(tampered)
        _recompute_v7_hash(manifest_path, tampered, ctx)
        with pytest.raises(ValueError, match=pattern):
            load_experiment_context(ctx_dir)


def test_v7_model_binding_soil_class_k_none_and_legacy_v6_rejection(tmp_path: Path):
    """variant_binding para soil_class fixa k=None, infere pelo nome e rejeita v1-v6."""
    pga_path, psa_dir, cfg = _make_site_encoding_fixture(tmp_path)
    prepared = prepare_data(
        cluster_col="all",
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        random_state=42,
    )
    ctx_dir = tmp_path / "ctx_v7"
    save_experiment_context(prepared, ctx_dir)
    ctx = load_experiment_context(ctx_dir)

    X_dummy = prepared.train_df[["gcmt_mw"]].to_numpy()
    y_dummy = np.log(prepared.train_df["peak_ground_acceleration"].to_numpy())

    def _fit_dummy() -> Pipeline:
        pipe = Pipeline([("reg", DummyRegressor(strategy="mean"))])
        pipe.fit(X_dummy, y_dummy)
        return pipe

    pipelines = {
        "Dummy Baseline": _fit_dummy(),
        "Dummy with reported soil_class": _fit_dummy(),
        "Dummy wpca_spectral_coefs": _fit_dummy(),
    }
    pipes_dir = tmp_path / "bound_pipelines_v7"
    save_pipelines(pipelines, str(pipes_dir), experiment_context=ctx)

    # Round-trip de load_pipelines inferindo variant_id="soil_class" pelo nome
    loaded = load_pipelines(str(pipes_dir), experiment_context=ctx, require_binding=True)
    assert set(loaded.keys()) == set(pipelines.keys())

    soil_meta_path = pipes_dir / "Dummy with reported soil_class.meta.json"
    soil_meta = json.loads(soil_meta_path.read_text(encoding="utf-8"))
    assert soil_meta["binding_schema_version"] == "psa_v2_model_binding_v7"
    assert soil_meta["context_schema_version"] == "psa_v2_experiment_context_v7"
    assert soil_meta["variant_id"] == "soil_class"
    assert soil_meta["variant_binding"] == {
        "variant_id": "soil_class",
        "encoding_mode": "soil_class",
        "representation": "reported_soil",
        "feature_cols": ["soil_class"],
        "is_categorical": True,
        "k": None,
        "profile_method": REPORTED_SOIL_TAXONOMY_VERSION,
    }

    # Rejeita k != None em variant_binding de soil_class
    bad_k = build_model_binding(ctx, variant_id="soil_class")
    bad_k["variant_binding"]["k"] = 4
    with pytest.raises(ValueError, match="variant_binding\\.k"):
        validate_binding_structure(bad_k)

    # Rejeita divergência de profile_method em soil_class antes do hash
    bad_method = build_model_binding(ctx, variant_id="soil_class")
    bad_method["variant_binding"]["profile_method"] = "log_hv_geometric_mean"
    bad_method["context_hash"] = "0" * 64
    with pytest.raises(ValueError, match="profile_method"):
        validate_model_binding(bad_method, ctx)

    # Rejeita vínculos legados v1..v6
    original_raw = soil_meta_path.read_text(encoding="utf-8")
    for legacy_ver in (
        "psa_v2_model_binding_v1",
        "psa_v2_model_binding_v2",
        "psa_v2_model_binding_v3",
        "psa_v2_model_binding_v4",
        "psa_v2_model_binding_v5",
        "psa_v2_model_binding_v6",
    ):
        legacy_meta = json.loads(original_raw)
        legacy_meta["binding_schema_version"] = legacy_ver
        soil_meta_path.write_text(json.dumps(legacy_meta, indent=2), encoding="utf-8")
        with pytest.raises(ValueError, match="prepare_data\\(use_v2=True\\).*re-treine"):
            load_pipelines(str(pipes_dir), require_binding=True)
