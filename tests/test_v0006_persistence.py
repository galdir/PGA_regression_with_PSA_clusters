"""Testes de persistência de contexto v6, aplicação sem PSA e vínculo de modelos v6."""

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
    assign_clusters_from_context,
    assign_site_encodings_from_context,
    build_model_binding,
    load_experiment_context,
    prepare_data,
    save_experiment_context,
    validate_model_binding,
)
from evaluation import load_pipelines, save_pipelines
from psa_v2 import _compute_context_hash
from test_v0005_site_encodings import _make_site_encoding_fixture


def _recompute_v6_hash(manifest_path: Path, payload: dict[str, Any], ctx_ref: Any) -> None:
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


def test_v6_context_roundtrip_and_assign_site_encodings_without_psa(tmp_path: Path):
    """Seam 1: contexto v6 persiste site_encoding_policy/site_encodings e aplica variantes sem PSA."""
    pga_path, psa_dir, cfg = _make_site_encoding_fixture(tmp_path)
    prepared = prepare_data(
        cluster_col="all",
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        random_state=42,
    )

    ctx_dir = tmp_path / "ctx_v6"
    saved = save_experiment_context(prepared, ctx_dir)
    reloaded = load_experiment_context(ctx_dir)

    # Roundtrip direto a partir de ExperimentContext
    direct_dir = tmp_path / "ctx_v6_direct"
    saved_direct = save_experiment_context(reloaded, direct_dir)
    reloaded_direct = load_experiment_context(direct_dir)
    assert saved_direct.context_hash == saved.context_hash
    assert reloaded_direct.context_hash == saved.context_hash

    assert saved.schema_version == "psa_v2_experiment_context_v7"
    assert reloaded.schema_version == "psa_v2_experiment_context_v7"
    assert reloaded.context_hash == saved.context_hash

    policy = reloaded.site_encoding_policy
    assert policy["active_representations"] == [
        "spectral_coefs",
        "spectral_means",
        "spectral_horiz_means",
    ]
    assert policy["encoding_modes"] == ["hard_kmeans", "kmeans_dist", "wpca"]
    assert policy["k_values"] == {
        "spectral_coefs": 2,
        "spectral_means": 2,
        "spectral_horiz_means": 2,
    }
    assert policy["wpca_n_components_policy"] == "match_optimal_k"
    assert policy["wpca_sign_policy"] == "max_abs_loading_positive"

    assert len(reloaded.site_encoding_specs) == 10
    assert len(reloaded.site_encoding_maps) == 10
    assert reloaded.wpca_explained_variance == prepared.wpca_explained_variance

    # Apenas os três perfis ativos no disco
    assert (ctx_dir / "support_counts.csv").is_file()
    for rep in ("spectral_coefs", "spectral_means", "spectral_horiz_means"):
        assert (ctx_dir / f"profile_{rep}.csv").is_file()
    assert not (ctx_dir / "profile_spectral_vert_means.csv").exists()

    # Aplicação sem PSA em novo evento de estações conhecidas
    new_event_df = pd.DataFrame(
        {
            "record_id": ["NEW_EV/STA1_01", "NEW_EV/STA2_01"],
            "seismic_id": ["NEW_EV", "NEW_EV"],
            "station_key": ["STA1", "STA2"],
            "gcmt_mw": [6.4, 6.4],
        }
    )

    assigned_all = assign_site_encodings_from_context(new_event_df, reloaded, variants="all")
    assert assigned_all is not new_event_df
    for vid, spec in reloaded.site_encoding_specs.items():
        for col in spec.feature_cols:
            assert col in assigned_all.columns
            if spec.encoding_mode == "soil_class":
                assert pd.api.types.is_string_dtype(assigned_all[col])
            elif spec.is_categorical:
                assert pd.api.types.is_integer_dtype(assigned_all[col])
            else:
                assert assigned_all[col].dtype == np.float64

    # Seleção por encoding_mode, único variant_id e sequência de variant_ids
    assigned_wpca = assign_site_encodings_from_context(new_event_df, reloaded, variants="wpca")
    assert "wpca_spectral_means_pc0" in assigned_wpca.columns
    assert "clusters_spectral_means" not in assigned_wpca.columns

    assigned_single = assign_site_encodings_from_context(
        new_event_df, reloaded, variants="kmeans_dist_spectral_coefs"
    )
    assert "kmdist_spectral_coefs_c0" in assigned_single.columns
    assert "wpca_spectral_means_pc0" not in assigned_single.columns

    assigned_seq = assign_site_encodings_from_context(
        new_event_df,
        reloaded,
        variants=["clusters_spectral_means", "wpca_spectral_horiz_means"],
    )
    assert "clusters_spectral_means" in assigned_seq.columns
    assert "wpca_spectral_horiz_means_pc0" in assigned_seq.columns
    assert "kmdist_spectral_coefs_c0" not in assigned_seq.columns

    # Estação desconhecida e variante inexistente levantam ValueError
    with pytest.raises(ValueError, match="Estação sem codificação"):
        assign_site_encodings_from_context(
            pd.DataFrame({"station_key": ["STA_UNKNOWN"]}), reloaded
        )
    with pytest.raises(ValueError, match="Variante"):
        assign_site_encodings_from_context(
            new_event_df, reloaded, variants="variante_inexistente"
        )

    # assign_clusters_from_context continua funcional sobre hard_kmeans do contexto v6
    clusters_only = assign_clusters_from_context(new_event_df, reloaded, cluster_col="all")
    assert list(clusters_only["clusters_spectral_means"]) == list(
        assigned_all["clusters_spectral_means"]
    )


def test_v6_context_rejects_legacy_versions_tampering_and_internal_contradictions(tmp_path: Path):
    """Seam 2: load_experiment_context rejeita v1-v5, adulteração de hash e contradições mesmo com hash recalculado."""
    pga_path, psa_dir, cfg = _make_site_encoding_fixture(tmp_path)
    prepared = prepare_data(
        cluster_col="all",
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        random_state=42,
    )
    ctx_dir = tmp_path / "ctx_v6"
    ctx = save_experiment_context(prepared, ctx_dir)
    manifest_path = ctx_dir / "experiment_context.json"
    original_raw = manifest_path.read_text(encoding="utf-8")

    # 1. Rejeita v1..v5 explicitamente sem migração silenciosa
    for legacy_ver in (
        "psa_v2_experiment_context_v1",
        "psa_v2_experiment_context_v2",
        "psa_v2_experiment_context_v3",
        "psa_v2_experiment_context_v4",
        "psa_v2_experiment_context_v5",
    ):
        tampered = json.loads(original_raw)
        tampered["schema_version"] = legacy_ver
        manifest_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
        with pytest.raises(ValueError, match="prepare_data\\(use_v2=True\\).*re-treine"):
            load_experiment_context(ctx_dir)

    # 2. Adulteração sem recalcular hash dispara context_hash divergente
    tampered_no_rehash = json.loads(original_raw)
    tampered_no_rehash["site_encodings"]["variants"]["wpca_spectral_means"]["map"]["STA1"][0] += 0.5
    manifest_path.write_text(json.dumps(tampered_no_rehash, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="context_hash"):
        load_experiment_context(ctx_dir)

    # 3. Contradições internas mesmo com context_hash recalculado
    contradictions: list[tuple[Any, str]] = [
        (
            lambda p: p["site_encoding_policy"]["active_representations"].append("spectral_vert_means"),
            r"spectral_vert_means",
        ),
        (
            lambda p: p["site_encoding_policy"]["k_values"].__setitem__("spectral_means", 3),
            r"representations\.spectral_means\.k|k_values",
        ),
        (
            lambda p: p["site_encoding_policy"].__setitem__("wpca_sign_policy", "none"),
            r"wpca_sign_policy",
        ),
        (
            lambda p: p["site_encodings"]["variants"]["wpca_spectral_means"].__setitem__(
                "feature_cols", ["wpca_spectral_means_pc0"]
            ),
            r"Especificação da variante|feature_cols",
        ),
        (
            lambda p: p["site_encodings"]["wpca_explained_variance"].__setitem__(
                "spectral_means", [0.8, 0.5]
            ),
            r"wpca_explained_variance",
        ),
        (
            lambda p: p["site_encodings"].__setitem__("wpca_explained_variance", None),
            r"wpca_explained_variance",
        ),
        (
            lambda p: p["site_encodings"]["variants"]["clusters_spectral_means"]["map"].__setitem__(
                "STA1",
                1 - int(p["site_encodings"]["variants"]["clusters_spectral_means"]["map"]["STA1"]),
            ),
            r"cluster_map|Inconsistência",
        ),
    ]
    for mutator, pattern in contradictions:
        tampered = json.loads(original_raw)
        mutator(tampered)
        _recompute_v6_hash(manifest_path, tampered, ctx)
        with pytest.raises(ValueError, match=pattern):
            load_experiment_context(ctx_dir)


def test_v6_model_binding_save_load_pipelines_and_legacy_rejection(tmp_path: Path):
    """Seam 3: vínculo v6 (.meta.json), inferência pelo maior casamento, validação pré-hash e rejeição v1-v5."""
    pga_path, psa_dir, cfg = _make_site_encoding_fixture(tmp_path)
    prepared = prepare_data(
        cluster_col="all",
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        random_state=42,
    )
    ctx_dir = tmp_path / "ctx_v6"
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
        "Dummy clusters_spectral_means": _fit_dummy(),
        "Dummy kmeans_dist_spectral_horiz_means": _fit_dummy(),
        "Dummy wpca_spectral_coefs": _fit_dummy(),
        "Custom Name Explicit": _fit_dummy(),
    }
    pipes_dir = tmp_path / "bound_pipelines"
    save_pipelines(
        pipelines,
        str(pipes_dir),
        experiment_context=ctx,
        pipeline_variant_ids={"Custom Name Explicit": "wpca_spectral_means"},
    )

    # Carrega validando vínculo v6 com e sem pipeline_variant_ids explícito
    loaded = load_pipelines(
        str(pipes_dir),
        experiment_context=ctx,
        require_binding=True,
        pipeline_variant_ids={"Custom Name Explicit": "wpca_spectral_means"},
    )
    assert set(loaded.keys()) == set(pipelines.keys())

    # Verificar conteúdo de .meta.json para baseline e modos contínuos
    base_meta = json.loads((pipes_dir / "Dummy Baseline.meta.json").read_text(encoding="utf-8"))
    assert base_meta["binding_schema_version"] == "psa_v2_model_binding_v7"
    assert base_meta["context_schema_version"] == "psa_v2_experiment_context_v7"
    assert base_meta["variant_id"] is None
    assert base_meta["variant_binding"] is None
    assert "clustering_policy" not in base_meta
    assert "representation_binding" not in base_meta
    assert base_meta["site_encoding_policy"] == ctx.site_encoding_policy

    dist_meta_path = pipes_dir / "Dummy kmeans_dist_spectral_horiz_means.meta.json"
    dist_meta = json.loads(dist_meta_path.read_text(encoding="utf-8"))
    assert dist_meta["variant_id"] == "kmeans_dist_spectral_horiz_means"
    assert dist_meta["variant_binding"] == {
        "variant_id": "kmeans_dist_spectral_horiz_means",
        "encoding_mode": "kmeans_dist",
        "representation": "spectral_horiz_means",
        "feature_cols": [
            "kmdist_spectral_horiz_means_c0",
            "kmdist_spectral_horiz_means_c1",
        ],
        "is_categorical": False,
        "k": 2,
        "profile_method": "gmpe_ols_s2s_residual",
    }

    wpca_meta = json.loads((pipes_dir / "Dummy wpca_spectral_coefs.meta.json").read_text(encoding="utf-8"))
    assert wpca_meta["variant_binding"]["encoding_mode"] == "wpca"
    assert wpca_meta["variant_binding"]["is_categorical"] is False
    assert wpca_meta["variant_binding"]["profile_method"] == "log_hv_geometric_mean"

    # Validação de site_encoding_policy e variant_binding contra o contexto ocorre ANTES de context_hash
    divergent_policy = build_model_binding(ctx, variant_id="wpca_spectral_coefs")
    divergent_policy["site_encoding_policy"]["n_init"] = 10
    divergent_policy["context_hash"] = "0" * 64
    with pytest.raises(ValueError, match="site_encoding_policy"):
        validate_model_binding(divergent_policy, ctx)

    divergent_vb = build_model_binding(ctx, variant_id="wpca_spectral_coefs")
    divergent_vb["variant_binding"]["profile_method"] = "gmpe_ols_s2s_residual"
    divergent_vb["context_hash"] = "0" * 64
    with pytest.raises(ValueError, match="profile_method"):
        validate_model_binding(divergent_vb, ctx)

    # Rejeição explícita de vínculos v1..v5
    original_dist_raw = dist_meta_path.read_text(encoding="utf-8")
    for legacy_ver in (
        "psa_v2_model_binding_v1",
        "psa_v2_model_binding_v2",
        "psa_v2_model_binding_v3",
        "psa_v2_model_binding_v4",
        "psa_v2_model_binding_v5",
    ):
        legacy_meta = json.loads(original_dist_raw)
        legacy_meta["binding_schema_version"] = legacy_ver
        dist_meta_path.write_text(json.dumps(legacy_meta, indent=2), encoding="utf-8")
        with pytest.raises(ValueError, match="prepare_data\\(use_v2=True\\).*re-treine"):
            load_pipelines(str(pipes_dir), require_binding=True)
