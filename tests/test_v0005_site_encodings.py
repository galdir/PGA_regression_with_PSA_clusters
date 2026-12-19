"""Testes das três representações espectrais e codificações contínuas (Seam 1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import config
from data_preparation import prepare_data
from test_v0005_clustering import _build_custom_v2_fixture
from test_v0005_preparation import _make_pga_row


def _make_site_encoding_fixture(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Cria publicação PSA v2 sintética com 3 estações e 4 estratos para codificações."""
    periods = [0.1, 0.2, 0.5, 1.0, 2.0]
    pga_rows = [
        # Estrato 1: Mw <= 6.08
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", pga=10.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=5.8),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", pga=11.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=5.8),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", pga=13.0, magnitude=5.6, magnitude_type="Ms", gcmt_mw=6.0),
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", pga=14.0, magnitude=5.6, magnitude_type="Ms", gcmt_mw=6.0),
        _make_pga_row("EV2/STA3_01", "EV2", "STA3", "STA3_01", pga=14.5, magnitude=5.6, magnitude_type="Ms", gcmt_mw=6.0),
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
    soil_by_station = {"STA1": "ROCA", "STA2": "ALUVIAL", "STA3": "SUELO DURO"}
    for row in pga_rows:
        row["soil_type"] = soil_by_station[row["station_key"]]
        rid = row["record_id"]
        if row["station_key"] == "STA1":
            spectra[f"{rid}::V"] = [1.0, 2.0, 4.0, 8.0, 16.0]
            spectra[f"{rid}::H1"] = [2.0, 4.0, 8.0, 16.0, 32.0]
            spectra[f"{rid}::H2"] = [2.0, 4.0, 8.0, 16.0, 32.0]
        elif row["station_key"] == "STA2":
            spectra[f"{rid}::V"] = [16.0, 8.0, 4.0, 2.0, 1.0]
            spectra[f"{rid}::H1"] = [32.0, 16.0, 8.0, 4.0, 2.0]
            spectra[f"{rid}::H2"] = [32.0, 16.0, 8.0, 4.0, 2.0]
        else:
            spectra[f"{rid}::V"] = [1.0, 5.0, 10.0, 5.0, 1.0]
            spectra[f"{rid}::H1"] = [1.0, 10.0, 20.0, 10.0, 1.0]
            spectra[f"{rid}::H2"] = [1.0, 10.0, 20.0, 10.0, 1.0]

    pga_path, psa_dir = _build_custom_v2_fixture(
        tmp_path / "pub",
        pga_rows=pga_rows,
        periods=periods,
        spectra_by_series=spectra,
    )
    cfg = {
        "target_test_ratio": 0.2,
        "lof_n_neighbors": 3,
        "k_values": {
            "spectral_coefs": 2,
            "spectral_means": 2,
            "spectral_horiz_means": 2,
        },
    }
    return pga_path, psa_dir, cfg


def test_three_active_profiles_and_reject_spectral_vert_means(tmp_path: Path):
    """Seam 1: apenas os três perfis com respaldo teórico permanecem ativos."""
    assert config.CLUSTER_COLUMNS == [
        "clusters_spectral_coefs",
        "clusters_spectral_means",
        "clusters_spectral_horiz_means",
    ]
    assert config.OPTIMAL_K_VALUES == {
        "spectral_coefs": 4,
        "spectral_means": 4,
        "spectral_horiz_means": 3,
    }

    pga_path, psa_dir, cfg = _make_site_encoding_fixture(tmp_path)
    prepared = prepare_data(
        cluster_col="all",
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        random_state=42,
    )
    assert set(prepared.profiles.keys()) == {
        "spectral_coefs",
        "spectral_means",
        "spectral_horiz_means",
    }

    for invalid_arg in ("spectral_vert_means", "clusters_spectral_vert_means"):
        with pytest.raises(ValueError, match="spectral_vert_means"):
            prepare_data(
                cluster_col=invalid_arg,
                pga_path=str(pga_path),
                psa_v2_dir=str(psa_dir),
                prep_config=cfg,
                random_state=42,
            )

    with pytest.raises(ValueError, match="spectral_vert_means"):
        prepare_data(
            pga_path=str(pga_path),
            psa_v2_dir=str(psa_dir),
            prep_config={**cfg, "representations": ["spectral_vert_means"]},
            random_state=42,
        )


def test_kmeans_dist_shares_centroids_with_hard_kmeans_and_attaches_float64(tmp_path: Path):
    """Seam 1: kmeans_dist e hard_kmeans vêm do mesmo KMeans e argmin das distâncias coincide."""
    from psa_v2 import SITE_ENCODING_MODES, SiteEncodingSpec

    assert SITE_ENCODING_MODES == ("hard_kmeans", "kmeans_dist", "wpca")

    pga_path, psa_dir, cfg = _make_site_encoding_fixture(tmp_path)
    prepared = prepare_data(
        cluster_col="all",
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        random_state=42,
    )

    assert prepared.site_encoding_specs is not None
    assert prepared.site_encoding_maps is not None

    for rep in ("spectral_coefs", "spectral_means", "spectral_horiz_means"):
        k = cfg["k_values"][rep]
        hard_id = f"clusters_{rep}"
        dist_id = f"kmeans_dist_{rep}"

        hard_spec = prepared.site_encoding_specs[hard_id]
        dist_spec = prepared.site_encoding_specs[dist_id]
        assert isinstance(hard_spec, SiteEncodingSpec)
        assert hard_spec.variant_id == hard_id
        assert hard_spec.encoding_mode == "hard_kmeans"
        assert hard_spec.representation == rep
        assert hard_spec.feature_cols == (hard_id,)
        assert hard_spec.is_categorical is True

        assert isinstance(dist_spec, SiteEncodingSpec)
        assert dist_spec.variant_id == dist_id
        assert dist_spec.encoding_mode == "kmeans_dist"
        assert dist_spec.representation == rep
        assert dist_spec.feature_cols == tuple(f"kmdist_{rep}_c{i}" for i in range(k))
        assert dist_spec.is_categorical is False

        # Verificar dtypes em train_df e test_df
        for df_part in (prepared.train_df, prepared.test_df):
            assert pd.api.types.is_integer_dtype(df_part[hard_id])
            for col in dist_spec.feature_cols:
                assert df_part[col].dtype == np.float64

            dists = df_part[list(dist_spec.feature_cols)].to_numpy(dtype=np.float64)
            labels = df_part[hard_id].to_numpy(dtype=np.int64)
            assert np.array_equal(np.argmin(dists, axis=1), labels)


def test_wpca_sign_convention_explained_variance_and_invalid_n_components(tmp_path: Path):
    """Seam 1: wpca aplica PCA(svd_solver='full'), convenção de sinal determinística e valida K."""
    from psa_v2 import prepare_clustering_matrix

    pga_path, psa_dir, cfg = _make_site_encoding_fixture(tmp_path)
    prepared = prepare_data(
        cluster_col="all",
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        random_state=42,
    )

    assert prepared.wpca_explained_variance is not None
    assert set(prepared.wpca_explained_variance.keys()) == {
        "spectral_coefs",
        "spectral_means",
        "spectral_horiz_means",
    }

    for rep in ("spectral_coefs", "spectral_means", "spectral_horiz_means"):
        k = cfg["k_values"][rep]
        wpca_id = f"wpca_{rep}"
        wpca_spec = prepared.site_encoding_specs[wpca_id]
        assert wpca_spec.encoding_mode == "wpca"
        assert wpca_spec.representation == rep
        assert wpca_spec.feature_cols == tuple(f"wpca_{rep}_pc{i}" for i in range(k))
        assert wpca_spec.is_categorical is False

        evr = prepared.wpca_explained_variance[rep]
        assert len(evr) == k
        assert all(isinstance(v, float) and 0.0 <= v <= 1.0 for v in evr)
        assert sum(evr) <= 1.0 + 1e-12

        for df_part in (prepared.train_df, prepared.test_df):
            for col in wpca_spec.feature_cols:
                assert df_part[col].dtype == np.float64

        # Verificar independentemente a convenção de sinal contra SVD centrado na matriz ponderada
        df_weighted_t = prepare_clustering_matrix(prepared.profiles[rep])
        x_centered = df_weighted_t.to_numpy(dtype=np.float64) - df_weighted_t.to_numpy(dtype=np.float64).mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(x_centered, full_matrices=False)
        comps = vt[:k].copy()
        for j in range(k):
            max_idx = int(np.argmax(np.abs(comps[j])))
            if comps[j, max_idx] < 0.0:
                comps[j] *= -1.0
        expected_scores = x_centered @ comps.T
        actual_scores = np.vstack(
            [prepared.site_encoding_maps[wpca_id][str(st)] for st in df_weighted_t.index]
        )
        assert np.allclose(actual_scores, expected_scores, rtol=1e-12, atol=1e-12)

    # Validar n_components < 1 e n_components > min(n_stations, n_periods)
    for bad_k in (0, 4):  # fixture tem 3 estações e 5 períodos -> min = 3
        bad_cfg = {
            **cfg,
            "k_values": {**cfg["k_values"], "spectral_coefs": bad_k},
        }
        with pytest.raises(ValueError, match="n_components|K inválido"):
            prepare_data(
                cluster_col="all",
                pga_path=str(pga_path),
                psa_v2_dir=str(psa_dir),
                prep_config=bad_cfg,
                random_state=42,
            )


def test_prepare_data_variant_selection_encoding_modes_and_no_test_leakage(tmp_path: Path):
    """Seam 1: seleção por variant_id / encoding_modes, estação faltante e zero vazamento de teste."""
    from psa_v2 import apply_site_encoding_map

    pga_path, psa_dir, cfg = _make_site_encoding_fixture(tmp_path / "base")

    # 1. Seleção via prep_config={'run_clusters': True} gera todas as 9 variantes
    all_prep = prepare_data(
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={**cfg, "run_clusters": True},
        random_state=42,
    )
    assert len(all_prep.site_encoding_specs) == 9
    assert len(all_prep.site_encoding_maps) == 9

    # 2. Seleção de um único variant_id em cluster_col
    single_wpca = prepare_data(
        cluster_col="wpca_spectral_means",
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        random_state=42,
    )
    assert list(single_wpca.site_encoding_specs.keys()) == ["wpca_spectral_means"]
    assert single_wpca.cluster_maps is None
    assert set(single_wpca.wpca_explained_variance.keys()) == {"spectral_means"}
    for col in single_wpca.site_encoding_specs["wpca_spectral_means"].feature_cols:
        assert col in single_wpca.train_df.columns
        assert col in single_wpca.test_df.columns
    assert "clusters_spectral_means" not in single_wpca.train_df.columns

    # 3. Filtragem via prep_config["encoding_modes"]
    filtered = prepare_data(
        cluster_col="all",
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={**cfg, "encoding_modes": ["kmeans_dist"]},
        random_state=42,
    )
    assert set(filtered.site_encoding_specs.keys()) == {
        "kmeans_dist_spectral_coefs",
        "kmeans_dist_spectral_means",
        "kmeans_dist_spectral_horiz_means",
    }
    assert filtered.cluster_maps is None
    assert filtered.wpca_explained_variance is None

    # 4. Estação desconhecida levanta ValueError
    spec = all_prep.site_encoding_specs["wpca_spectral_coefs"]
    enc_map = all_prep.site_encoding_maps["wpca_spectral_coefs"]
    unknown_df = pd.DataFrame({"station_key": ["STA_UNKNOWN"]})
    with pytest.raises(ValueError, match="Estação sem codificação"):
        apply_site_encoding_map(unknown_df, enc_map, spec)

    # 5. Alterar apenas PSA e PGA dos Eventos de teste não altera perfis nem codificações
    test_event_ids = set(all_prep.test_df["seismic_id"].astype(str))
    pga_df_mut = pd.read_csv(pga_path)
    test_mask = pga_df_mut["seismic_id"].astype(str).isin(test_event_ids)
    pga_df_mut.loc[test_mask, "peak_ground_acceleration"] *= 5.0
    test_record_ids = set(pga_df_mut.loc[test_mask, "record_id"].astype(str))

    spectra_df = pd.read_csv(psa_dir / "psa_spectra.csv")
    for col in list(spectra_df.columns):
        if col == "period_s":
            continue
        rid = col.split("::", 1)[0]
        if rid in test_record_ids:
            spectra_df[col] = spectra_df[col] * 7.5

    mut_pga_path, mut_psa_dir = _build_custom_v2_fixture(
        tmp_path / "mutated",
        pga_rows=pga_df_mut.to_dict(orient="records"),
        periods=spectra_df["period_s"].tolist(),
        spectra_by_series={
            col: spectra_df[col].tolist()
            for col in spectra_df.columns
            if col != "period_s"
        },
    )
    mut_prep = prepare_data(
        cluster_col="all",
        pga_path=str(mut_pga_path),
        psa_v2_dir=str(mut_psa_dir),
        prep_config=cfg,
        random_state=42,
    )
    for rep in all_prep.profiles:
        pd.testing.assert_frame_equal(all_prep.profiles[rep], mut_prep.profiles[rep])
    for variant_id, enc_map in all_prep.site_encoding_maps.items():
        assert mut_prep.site_encoding_maps[variant_id] == enc_map
    assert all_prep.wpca_explained_variance == mut_prep.wpca_explained_variance


def test_summary_and_determinism_continuous_fields(tmp_path: Path):
    """Seam 1: resumo textual e run_determinism_tests validam campos contínuos."""
    from dataclasses import replace

    from data_preparation import format_preparation_summary
    import test_determinism

    pga_path, psa_dir, cfg = _make_site_encoding_fixture(tmp_path)

    # Sem split e sem codificações: deve ser seguro
    no_split = prepare_data(
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={**cfg, "run_split": False},
        random_state=42,
    )
    summary_no_split = format_preparation_summary(no_split)
    assert "Registros elegíveis" in summary_no_split

    # Com split e codificações: reporta perfis ativos, modos e variância explicada wPCA
    prepared = prepare_data(
        cluster_col="all",
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        random_state=42,
    )
    summary = format_preparation_summary(prepared)
    assert "spectral_coefs" in summary
    assert "spectral_means" in summary
    assert "spectral_horiz_means" in summary
    assert "spectral_vert_means" not in summary
    assert "hard_kmeans" in summary
    assert "kmeans_dist" in summary
    assert "wpca" in summary
    assert "wPCA" in summary

    # Divergência em site_encoding_maps (contínuo) deve propagar AssertionError
    calls_maps = {"n": 0}

    def divergent_maps(**kwargs: Any):
        calls_maps["n"] += 1
        res = prepare_data(**kwargs)
        if calls_maps["n"] == 2:
            mutated = {
                k: {
                    st: ([v[0] + 1e-9, *v[1:]] if isinstance(v, list) else v)
                    for st, v in m.items()
                }
                for k, m in (res.site_encoding_maps or {}).items()
            }
            return replace(res, site_encoding_maps=mutated)
        return res

    with pytest.raises(AssertionError, match="site_encoding_maps|Determinismo"):
        test_determinism.run_determinism_tests(
            pga_path=str(pga_path),
            psa_v2_dir=str(psa_dir),
            prep_config=cfg,
            random_state=42,
            prepare_fn=divergent_maps,
        )

    # Divergência em wpca_explained_variance deve propagar AssertionError
    calls_evr = {"n": 0}

    def divergent_evr(**kwargs: Any):
        calls_evr["n"] += 1
        res = prepare_data(**kwargs)
        if calls_evr["n"] == 2:
            mutated = {
                rep: [vals[0] + 1e-9, *vals[1:]]
                for rep, vals in (res.wpca_explained_variance or {}).items()
            }
            return replace(res, wpca_explained_variance=mutated)
        return res

    with pytest.raises(AssertionError, match="wpca_explained_variance|Determinismo"):
        test_determinism.run_determinism_tests(
            pga_path=str(pga_path),
            psa_v2_dir=str(psa_dir),
            prep_config=cfg,
            random_state=42,
            prepare_fn=divergent_evr,
        )


def test_real_v0005_snapshot_three_profiles_wpca_above_90_percent():
    """Seam 1: no snapshot real v0005, wpca com K={4,4,3} atinge >= 90% de variância explicada."""
    prepared = prepare_data(cluster_col="all", use_v2=True, random_state=42)

    assert len(prepared.eligible_df) == 1647
    assert prepared.eligible_df["seismic_id"].nunique() == 72
    assert len(prepared.support_counts.columns) == 149
    assert prepared.split_info["protocol_id"] == "known_stations_mw_stratified_v3"
    assert set(prepared.profiles.keys()) == {
        "spectral_coefs",
        "spectral_means",
        "spectral_horiz_means",
    }
    assert len(prepared.site_encoding_specs) == 10
    assert len(prepared.site_encoding_maps) == 10
    assert "soil_class" in prepared.site_encoding_specs
    assert prepared.wpca_explained_variance is not None

    for rep, expected_k in (("spectral_coefs", 4), ("spectral_means", 4), ("spectral_horiz_means", 3)):
        evr = prepared.wpca_explained_variance[rep]
        assert len(evr) == expected_k
        assert sum(evr) >= 0.90

