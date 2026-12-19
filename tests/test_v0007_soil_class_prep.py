"""Testes de preparação, validação e auditoria da Classe de solo reportada (soil_class).

Cobre a costura ``prepare_data`` (e ``test_determinism.run_determinism_tests``)
para o baseline de Classe de solo reportada sob o contrato ``v0005`` / ``v7``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import config
from data_preparation import prepare_data
from psa_v2 import (
    CANONICAL_SITE_VARIANT_IDS,
    REPORTED_SOIL_MACROCLASSES,
    REPORTED_SOIL_TYPE_TO_CLASS,
    SITE_ENCODING_MODES,
    SOIL_CLASS_SPEC,
    consolidate_reported_soil_class,
)
from test_determinism import run_determinism_tests
from test_v0005_clustering import _build_custom_v2_fixture
from test_v0005_preparation import _make_pga_row


def _make_soil_fixture(
    tmp_path: Path,
    soil_records: list[tuple[str, str, str, str, float, Any]],
) -> tuple[Path, Path, dict[str, Any]]:
    """Cria publicação PSA v2 sintética com ``soil_type``, ``date`` e ``time`` controlados.

    Cada tupla em ``soil_records`` tem formato:
    ``(record_id, seismic_id, station_key, date_str, gcmt_mw, soil_type)``
    ou se quiser controlar ``time``, o chamador pode ajustar o CSV após criação.
    """
    periods = [0.1, 0.2, 0.5, 1.0, 2.0]
    pga_rows: list[dict[str, Any]] = []
    spectra: dict[str, list[float]] = {}
    for idx, (rid, ev_id, st_key, date_str, mw, soil_val) in enumerate(soil_records):
        row = _make_pga_row(
            rid,
            ev_id,
            st_key,
            f"{st_key}_01",
            pga=10.0 + idx,
            magnitude=mw - 0.1,
            magnitude_type="Ms",
            gcmt_mw=mw,
        )
        row["date"] = date_str
        row["time"] = "10:00:00"
        row["soil_type"] = soil_val
        pga_rows.append(row)
        spectra[f"{rid}::V"] = [1.0, 2.0, 4.0, 8.0, 16.0]
        spectra[f"{rid}::H1"] = [2.0, 4.0, 8.0, 16.0, 32.0]
        spectra[f"{rid}::H2"] = [2.0, 4.0, 8.0, 16.0, 32.0]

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


def _base_four_strata_records() -> list[tuple[str, str, str, str, float, Any]]:
    """Retorna fixture mínima válida com 4 estratos de magnitude e 3 estações."""
    return [
        # Estrato 1: Mw <= 6.08
        ("EV1/STA1_01", "EV1", "STA1", "2000-01-01", 5.8, "ROCA"),
        ("EV1/STA2_01", "EV1", "STA2", "2000-01-01", 5.8, "?"),
        ("EV2/STA1_01", "EV2", "STA1", "2001-01-01", 6.0, None),
        ("EV2/STA2_01", "EV2", "STA2", "2001-01-01", 6.0, "ALUVIAL"),
        ("EV2/STA3_01", "EV2", "STA3", "2001-01-01", 6.0, "SUELO DURO"),
        # Estrato 2: 6.08 < Mw <= 6.5
        ("EV3/STA1_01", "EV3", "STA1", "2002-01-01", 6.3, "ROCA"),
        ("EV3/STA2_01", "EV3", "STA2", "2002-01-01", 6.3, "ALUVIAL"),
        ("EV4/STA1_01", "EV4", "STA1", "2003-01-01", 6.5, "ROCA"),
        ("EV4/STA2_01", "EV4", "STA2", "2003-01-01", 6.5, "ALUVIAL"),
        ("EV4/STA3_01", "EV4", "STA3", "2003-01-01", 6.5, "ZONA DE TRANSICION"),
        # Estrato 3: 6.5 < Mw <= 7.2
        ("EV5/STA1_01", "EV5", "STA1", "2004-01-01", 6.8, "ROCA"),
        ("EV5/STA2_01", "EV5", "STA2", "2004-01-01", 6.8, "SUELO ALUVIAL"),
        ("EV5/STA3_01", "EV5", "STA3", "2004-01-01", 6.8, "ARENA - LIMO - ARCILLA"),
        ("EV6/STA1_01", "EV6", "STA1", "2005-01-01", 7.1, "GRANITO"),
        ("EV6/STA2_01", "EV6", "STA2", "2005-01-01", 7.1, "ZONA DE LAGO"),
        # Estrato 4: Mw > 7.2
        ("EV7/STA1_01", "EV7", "STA1", "2006-01-01", 7.5, "BASALTO"),
        ("EV7/STA2_01", "EV7", "STA2", "2006-01-01", 7.5, "ARCILLA"),
        ("EV7/STA3_01", "EV7", "STA3", "2006-01-01", 7.5, "LIMO ARENOSO"),
        ("EV8/STA1_01", "EV8", "STA1", "2007-01-01", 7.8, "ROCA BASALTICA"),
        ("EV8/STA2_01", "EV8", "STA2", "2007-01-01", 7.8, "TERRENO BLANDO"),
    ]


def test_soil_class_constants_and_spec_contract() -> None:
    """SITE_ENCODING_MODES permanece restrito a PSA; soil_class é variante canônica categórica."""
    assert SITE_ENCODING_MODES == ("hard_kmeans", "kmeans_dist", "wpca")
    assert REPORTED_SOIL_MACROCLASSES == (
        "rock",
        "stiff_transition",
        "soft_alluvial",
        "unclassified_or_generic",
    )
    assert SOIL_CLASS_SPEC.variant_id == "soil_class"
    assert SOIL_CLASS_SPEC.encoding_mode == "soil_class"
    assert SOIL_CLASS_SPEC.representation == "reported_soil"
    assert SOIL_CLASS_SPEC.feature_cols == ("soil_class",)
    assert SOIL_CLASS_SPEC.is_categorical is True
    assert "soil_class" in CANONICAL_SITE_VARIANT_IDS
    assert len(CANONICAL_SITE_VARIANT_IDS) == 10
    # Todos os 37 textos não nulos + NaN = 38 rótulos no catálogo real
    catalog_df = pd.read_csv(config.RAW_EARTHQUAKES_PGA_PATH)
    assert catalog_df["soil_type"].nunique(dropna=False) == 38
    assert all(cls in REPORTED_SOIL_MACROCLASSES for cls in REPORTED_SOIL_TYPE_TO_CLASS.values())


def test_prepare_data_soil_class_only_and_split_invariance(tmp_path: Path) -> None:
    """cluster_col='soil_class' consolida sem exigir K-Means/wPCA e preserva split/elegibilidade."""
    pga_path, psa_dir, cfg = _make_soil_fixture(tmp_path, _base_four_strata_records())

    prep_none = prepare_data(
        cluster_col="none",
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        random_state=42,
    )
    prep_soil = prepare_data(
        cluster_col="soil_class",
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        random_state=42,
    )

    assert prep_soil.profiles is None
    assert prep_soil.cluster_maps is None
    assert prep_soil.wpca_explained_variance is None
    assert prep_soil.site_encoding_specs == {"soil_class": SOIL_CLASS_SPEC}
    assert prep_soil.site_encoding_maps is not None
    assert prep_soil.site_encoding_maps["soil_class"] == {
        "STA1": "rock",
        "STA2": "soft_alluvial",
        "STA3": "stiff_transition",
    }
    assert "soil_class" in prep_soil.train_df.columns
    assert "soil_class" in prep_soil.test_df.columns
    assert prep_soil.split_info == prep_none.split_info
    assert list(prep_soil.eligible_df["record_id"]) == list(prep_none.eligible_df["record_id"])

    audit = prep_soil.soil_class_audit_df
    assert audit is not None
    assert list(audit["station_key"]) == ["STA1", "STA2", "STA3"]
    sta1 = audit.loc[audit["station_key"] == "STA1"].iloc[0]
    assert sta1["soil_class"] == "rock"
    assert int(sta1["n_missing_soil_type"]) == 1
    assert bool(sta1["had_explicit_unknown_transition"]) is False
    assert bool(sta1["monotonic_transition_verified"]) is True

    sta2 = audit.loc[audit["station_key"] == "STA2"].iloc[0]
    assert sta2["soil_class"] == "soft_alluvial"
    assert int(sta2["n_missing_soil_type"]) == 0
    assert bool(sta2["had_explicit_unknown_transition"]) is True
    assert bool(sta2["monotonic_transition_verified"]) is True


def test_prepare_data_fail_fast_unknown_soil_label(tmp_path: Path) -> None:
    """Texto de soil_type fora da tabela canônica levanta ValueError diagnóstico."""
    records = _base_four_strata_records()
    records[0] = ("EV1/STA1_01", "EV1", "STA1", "2000-01-01", 5.8, "SOLO_INEXISTENTE_XYZ")
    pga_path, psa_dir, cfg = _make_soil_fixture(tmp_path, records)

    with pytest.raises(ValueError, match="SOLO_INEXISTENTE_XYZ"):
        prepare_data(
            cluster_col="soil_class",
            pga_path=str(pga_path),
            psa_v2_dir=str(psa_dir),
            prep_config=cfg,
            random_state=42,
        )


def test_prepare_data_fail_fast_conflicting_macroclasses(tmp_path: Path) -> None:
    """Mesma estação com duas macroclasses geotécnicas válidas levanta ValueError."""
    records = _base_four_strata_records()
    records[2] = ("EV2/STA1_01", "EV2", "STA1", "2001-01-01", 6.0, "ARCILLA")
    pga_path, psa_dir, cfg = _make_soil_fixture(tmp_path, records)

    with pytest.raises(ValueError, match="STA1"):
        prepare_data(
            cluster_col="soil_class",
            pga_path=str(pga_path),
            psa_v2_dir=str(psa_dir),
            prep_config=cfg,
            random_state=42,
        )


def test_prepare_data_fail_fast_non_monotonic_explicit_unknown(tmp_path: Path) -> None:
    """Rótulo explícito '?' ou 'NO CLASIFICADO' em timestamp >= primeiro válido levanta ValueError."""
    # Caso 1: estritamente posterior
    records_after = _base_four_strata_records()
    records_after[2] = ("EV2/STA1_01", "EV2", "STA1", "2001-01-01", 6.0, "NO CLASIFICADO")
    pga_path_a, psa_dir_a, cfg_a = _make_soil_fixture(tmp_path / "after", records_after)
    with pytest.raises(ValueError, match="STA1"):
        prepare_data(
            cluster_col="soil_class",
            pga_path=str(pga_path_a),
            psa_v2_dir=str(psa_dir_a),
            prep_config=cfg_a,
            random_state=42,
        )

    # Caso 2: timestamp idêntico ao primeiro válido
    records_same = _base_four_strata_records()
    records_same[0] = ("EV1/STA1_01", "EV1", "STA1", "2001-01-01", 5.8, "ROCA")
    records_same[2] = ("EV2/STA1_01", "EV2", "STA1", "2001-01-01", 6.0, "?")
    pga_path_b, psa_dir_b, cfg_b = _make_soil_fixture(tmp_path / "same", records_same)
    with pytest.raises(ValueError, match="STA1"):
        prepare_data(
            cluster_col="soil_class",
            pga_path=str(pga_path_b),
            psa_v2_dir=str(psa_dir_b),
            prep_config=cfg_b,
            random_state=42,
        )


def test_v0005_soil_class_all_mode_and_train_equivalence() -> None:
    """No acervo real v0005: cluster_col='all' inclui soil_class e equivale ao treino nos 5 splits."""
    prep_all = prepare_data(cluster_col="all", use_v2=True, random_state=42)
    prep_none = prepare_data(cluster_col="none", use_v2=True, random_state=42)

    assert prep_all.split_info == prep_none.split_info
    assert prep_all.site_encoding_specs is not None
    assert prep_all.site_encoding_maps is not None
    assert len(prep_all.site_encoding_specs) == 10
    assert len(prep_all.site_encoding_maps) == 10
    assert "soil_class" in prep_all.site_encoding_specs
    assert prep_all.site_encoding_specs["soil_class"] == SOIL_CLASS_SPEC
    assert "soil_class" in prep_all.train_df.columns
    assert "soil_class" in prep_all.test_df.columns
    assert prep_all.soil_class_audit_df is not None
    assert len(prep_all.soil_class_audit_df) == 149

    full_map = prep_all.site_encoding_maps["soil_class"]
    assert set(full_map.values()).issubset(set(REPORTED_SOIL_MACROCLASSES))

    # Verifica equivalência entre consolidação pré-split e restrita ao treino nos 5 splits MILP
    excluded: list[frozenset[str]] = []
    for split_idx in range(5):
        prep_s = prepare_data(
            cluster_col="soil_class",
            use_v2=True,
            random_state=42,
            prep_config={"excluded_test_event_sets": excluded} if excluded else None,
        )
        train_map, _ = consolidate_reported_soil_class(prep_s.train_pre_lof_df)
        assert train_map == prep_s.site_encoding_maps["soil_class"], (
            f"Divergência entre pré-split e treino no split {split_idx}."
        )
        test_events = frozenset(prep_s.split_info["test_event_ids"])
        excluded.append(test_events)


def test_determinism_checker_validates_soil_class_audit(tmp_path: Path) -> None:
    """run_determinism_tests detecta divergência em soil_class_audit_df."""
    pga_path, psa_dir, cfg = _make_soil_fixture(tmp_path, _base_four_strata_records())
    res = run_determinism_tests(
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        random_state=42,
        cluster_col="soil_class",
    )
    assert res["status"] == "passed"

    call_count = 0

    def _mutated_prepare(**kwargs: Any):
        nonlocal call_count
        call_count += 1
        prepared = prepare_data(**kwargs)
        if call_count == 2 and prepared.soil_class_audit_df is not None:
            mutated = prepared.soil_class_audit_df.copy()
            mutated.loc[0, "soil_class"] = "soft_alluvial"
            return replace(prepared, soil_class_audit_df=mutated)
        return prepared

    with pytest.raises(AssertionError, match="soil_class_audit_df|Determinismo"):
        run_determinism_tests(
            pga_path=str(pga_path),
            psa_v2_dir=str(psa_dir),
            prep_config=cfg,
            random_state=42,
            cluster_col="soil_class",
            prepare_fn=_mutated_prepare,
        )
