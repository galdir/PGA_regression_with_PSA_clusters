"""Testes públicos de perfis espectrais e clusters exclusivos de treino (v0005)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import config
from data_preparation import prepare_data
from test_v0005_preparation import _make_pga_row


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_hash(payload: dict[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != "artifact_hashes"}
    raw = json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return _sha256_bytes(raw)


def _build_custom_v2_fixture(
    root: Path,
    *,
    pga_rows: list[dict[str, Any]],
    periods: list[float],
    spectra_by_series: dict[str, list[float]],
    invalid_entries: list[tuple[str, int, str]] | None = None,
    extra_psa_records: list[dict[str, Any]] | None = None,
    version: str = "v0005",
) -> tuple[Path, Path]:
    """Cria catálogo PGA e publicação PSA v2 válidos com séries controladas."""
    psa_dir = root / version
    psa_dir.mkdir(parents=True, exist_ok=True)

    pga_path = root / "earthquakes_pga.csv"
    pd.DataFrame(pga_rows).to_csv(pga_path, index=False)

    all_psa_records = list(pga_rows) + list(extra_psa_records or [])
    records_rows = [
        {
            "record_id": r["record_id"],
            "seismic_id": r["seismic_id"],
            "event_package": f"pkg/{r['seismic_id']}",
            "station_key": r["station_key"],
            "file": r["file"],
        }
        for r in all_psa_records
    ]
    df_records = pd.DataFrame(records_rows)
    df_records.to_csv(psa_dir / "psa_records.csv", index=False)

    series_rows = []
    spectra_cols: dict[str, list[float]] = {"period_s": list(periods)}
    invalid_set = {(s_id, idx): reason for s_id, idx, reason in (invalid_entries or [])}

    for r in all_psa_records:
        for comp in ("V", "H1", "H2"):
            s_id = f"{r['record_id']}::{comp}"
            series_rows.append(
                {
                    "series_id": s_id,
                    "record_id": r["record_id"],
                    "component": comp,
                }
            )
            vals = list(spectra_by_series[s_id])
            for p_idx in range(len(periods)):
                if (s_id, p_idx) in invalid_set:
                    vals[p_idx] = float("nan")
            spectra_cols[s_id] = vals

    df_series = pd.DataFrame(series_rows)
    df_series.to_csv(psa_dir / "psa_series.csv", index=False)

    df_spectra = pd.DataFrame(spectra_cols)
    df_spectra.to_csv(psa_dir / "psa_spectra.csv", index=False, na_rep="NaN")

    inv_rows = [
        {"series_id": s_id, "period_index": idx, "reason_code": reason}
        for (s_id, idx), reason in invalid_set.items()
    ]
    df_inv = pd.DataFrame(inv_rows, columns=["series_id", "period_index", "reason_code"])
    df_inv.to_csv(psa_dir / "psa_invalid_periods.csv", index=False)

    csv_hashes = {
        "records": _sha256_bytes((psa_dir / "psa_records.csv").read_bytes()),
        "series": _sha256_bytes((psa_dir / "psa_series.csv").read_bytes()),
        "matrix": _sha256_bytes((psa_dir / "psa_spectra.csv").read_bytes()),
        "invalid_periods": _sha256_bytes((psa_dir / "psa_invalid_periods.csv").read_bytes()),
    }
    hash_basis = {
        "execution_report": "canonical_json_without_artifact_hashes",
        "invalid_periods": "file_bytes",
        "manifest": "canonical_json_without_artifact_hashes",
        "matrix": "file_bytes",
        "records": "file_bytes",
        "series": "file_bytes",
    }
    pub_counts = {
        "invalid_period_entries": len(df_inv),
        "nan_cells": int(df_spectra.iloc[:, 1:].isna().sum().sum()),
        "periods": len(periods),
        "psa_cells": len(periods) * len(df_series),
        "records": len(df_records),
        "series": len(df_series),
    }
    serialization_policy = {"finite_format": ".12g", "nan": "NaN"}
    configuration = {
        "algorithm": "newmark_average_acceleration",
        "damping": 0.05,
        "period_count": len(periods),
        "period_start": periods[0],
        "period_end": periods[-1],
    }

    report: dict[str, Any] = {
        "schema": "psa-execution-report-v2",
        "psa_schema": "psa-v2",
        "status": "published",
        "version": version,
        "accepted_records": len(df_records),
        "series_count": len(df_series),
        "period_count": len(periods),
        "invalid_period_entries": len(df_inv),
        "nan_cell_count": pub_counts["nan_cells"],
        "psa_cell_count": pub_counts["psa_cells"],
        "artifact_hash_basis": hash_basis,
        "publication_counts": pub_counts,
        "serialization_policy": serialization_policy,
        "configuration": configuration,
    }
    manifest: dict[str, Any] = {
        "psa_schema": "psa-v2",
        "version": version,
        "accepted_records": len(df_records),
        "artifact_hash_basis": hash_basis,
        "publication_counts": pub_counts,
        "configuration": configuration,
        "period_grid": {
            "count": len(periods),
            "first_period_s": periods[0],
            "last_period_s": periods[-1],
            "period_index_base": 0,
        },
        "artifacts": {
            "invalid_periods": "psa_invalid_periods.csv",
            "matrix": "psa_spectra.csv",
            "records": "psa_records.csv",
            "series": "psa_series.csv",
        },
        "records": [
            {
                "record_id": r["record_id"],
                "seismic_id": r["seismic_id"],
                "station_key": r["station_key"],
                "file": r["file"],
                "status": "accepted",
            }
            for r in all_psa_records
        ],
        "serialization_policy": serialization_policy,
    }
    artifact_hashes = {
        **csv_hashes,
        "manifest": _canonical_json_hash(manifest),
        "execution_report": _canonical_json_hash(report),
    }
    manifest["artifact_hashes"] = artifact_hashes
    report["artifact_hashes"] = artifact_hashes

    (psa_dir / "psa_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (psa_dir / "execution_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return pga_path, psa_dir


def test_clustering_seam1_grid_valid_trios_formulas_and_h1_h2_symmetry(tmp_path: Path):
    """Seam 1: grade [0.1, 2.0] s, suporte por trios válidos, 4 fórmulas e simetria H1/H2."""
    periods = [0.05, 0.1, 0.5, 2.0, 2.5]
    # 2 eventos de treino (EV1, EV2) e 1 de teste (EV3, maior número de registros para desempate)
    # EV1 e EV2 têm STA1 e STA2; EV3 tem STA1 (teste).
    # Também incluímos um registro não elegível (EV_EXCL, sem gcmt_mw) e um registro PSA extra fora do PGA.
    pga_rows = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", pga=10.0),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", pga=11.0),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", pga=12.0),
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", pga=13.0),
        _make_pga_row("EV3/STA1_01", "EV3", "STA1", "STA1_01", pga=14.0),
        # Eventos de preenchimento dos demais estratos em STA_PAD (mantém EV1/EV2 no treino e EV3 no teste)
        _make_pga_row("P0_A/STA_PAD_01", "P0_A", "STA_PAD", "STA_PAD_01", gcmt_mw=5.8, pga=10.1),
        _make_pga_row("P0_B/STA_PAD_01", "P0_B", "STA_PAD", "STA_PAD_01", gcmt_mw=5.9, pga=10.2),
        _make_pga_row("P2_A/STA_PAD_01", "P2_A", "STA_PAD", "STA_PAD_01", gcmt_mw=6.8, pga=10.3),
        _make_pga_row("P2_B/STA_PAD_01", "P2_B", "STA_PAD", "STA_PAD_01", gcmt_mw=7.0, pga=10.4),
        _make_pga_row("P3_A/STA_PAD_01", "P3_A", "STA_PAD", "STA_PAD_01", gcmt_mw=7.4, pga=10.5),
        _make_pga_row("P3_B/STA_PAD_01", "P3_B", "STA_PAD", "STA_PAD_01", gcmt_mw=7.6, pga=10.6),
        {
            **_make_pga_row("EV_EXCL/STA1_01", "EV_EXCL", "STA1", "STA1_01", pga=15.0),
            "gcmt_mw": float("nan"),
        },
    ]
    extra_psa = [_make_pga_row("EXTRA/STA1_01", "EXTRA", "STA1", "STA1_01", pga=99.0)]

    # Valores em cada período [0.05, 0.1, 0.5, 2.0, 2.5]
    # Para STA1 no treino:
    # - EV1/STA1_01: V=[9, 2, 4, 6, 9], H1=[9, 4, 8, 12, 9], H2=[9, 6, 12, 18, 9]
    # - EV2/STA1_01: V=[9, 4, NaN(invalid), 10, 9], H1=[9, 8, 100, 20, 9], H2=[9, 10, 100, 30, 9]
    # Em p=0.1: suporte=2 -> V=(2+4)/2=3, H1=(4+8)/2=6, H2=(6+10)/2=8
    # Em p=0.5: EV2 tem V inválido pela máscara -> suporte=1 (só EV1) -> V=4, H1=8, H2=12
    # Em p=2.0: suporte=2 -> V=(6+10)/2=8, H1=(12+20)/2=16, H2=(18+30)/2=24
    spectra_by_series = {
        "EV1/STA1_01::V": [9.0, 2.0, 4.0, 6.0, 9.0],
        "EV1/STA1_01::H1": [9.0, 4.0, 8.0, 12.0, 9.0],
        "EV1/STA1_01::H2": [9.0, 6.0, 12.0, 18.0, 9.0],
        "EV2/STA1_01::V": [9.0, 4.0, 999.0, 10.0, 9.0],
        "EV2/STA1_01::H1": [9.0, 8.0, 100.0, 20.0, 9.0],
        "EV2/STA1_01::H2": [9.0, 10.0, 100.0, 30.0, 9.0],
        # STA2 no treino: valores diferentes para formar 2 clusters
        "EV1/STA2_01::V": [1.0, 1.0, 1.0, 1.0, 1.0],
        "EV1/STA2_01::H1": [1.0, 10.0, 2.0, 1.0, 1.0],
        "EV1/STA2_01::H2": [1.0, 10.0, 2.0, 1.0, 1.0],
        "EV2/STA2_01::V": [1.0, 1.0, 1.0, 1.0, 1.0],
        "EV2/STA2_01::H1": [1.0, 10.0, 2.0, 1.0, 1.0],
        "EV2/STA2_01::H2": [1.0, 10.0, 2.0, 1.0, 1.0],
        # Teste, excluído e extra com valores extremos que alterariam a média se incluídos
        "EV3/STA1_01::V": [1.0, 5000.0, 5000.0, 5000.0, 1.0],
        "EV3/STA1_01::H1": [1.0, 5000.0, 5000.0, 5000.0, 1.0],
        "EV3/STA1_01::H2": [1.0, 5000.0, 5000.0, 5000.0, 1.0],
        "EV_EXCL/STA1_01::V": [1.0, 6000.0, 6000.0, 6000.0, 1.0],
        "EV_EXCL/STA1_01::H1": [1.0, 6000.0, 6000.0, 6000.0, 1.0],
        "EV_EXCL/STA1_01::H2": [1.0, 6000.0, 6000.0, 6000.0, 1.0],
        "EXTRA/STA1_01::V": [1.0, 7000.0, 7000.0, 7000.0, 1.0],
        "EXTRA/STA1_01::H1": [1.0, 7000.0, 7000.0, 7000.0, 1.0],
        "EXTRA/STA1_01::H2": [1.0, 7000.0, 7000.0, 7000.0, 1.0],
        **{
            f"{ev}/STA_PAD_01::{comp}": [1.0, 2.0, 2.0, 2.0, 1.0]
            for ev in ("P0_A", "P0_B", "P2_A", "P2_B", "P3_A", "P3_B")
            for comp in ("V", "H1", "H2")
        },
    }
    invalid_entries = [("EV2/STA1_01::V", 2, "tail_sensitive")]

    pga_path, psa_dir = _build_custom_v2_fixture(
        tmp_path / "base",
        pga_rows=pga_rows,
        periods=periods,
        spectra_by_series=spectra_by_series,
        invalid_entries=invalid_entries,
        extra_psa_records=extra_psa,
    )

    k_cfg = {
        "spectral_coefs": 2,
        "spectral_means": 2,
        "spectral_horiz_means": 2,
        "spectral_vert_means": 2,
    }
    res = prepare_data(
        cluster_col="all",
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        random_state=42,
        prep_config={
            "target_test_ratio": 0.2,
            "k_values": k_cfg,
        },
    )

    assert res.profiles is not None
    assert res.support_counts is not None
    assert res.cluster_maps is not None

    # Grade analítica: apenas [0.1, 0.5, 2.0] em ordem crescente
    expected_periods = [0.1, 0.5, 2.0]
    assert list(res.support_counts.index) == expected_periods
    assert list(res.support_counts.columns) == ["STA1", "STA2", "STA_PAD"]
    assert res.support_counts["STA1"].tolist() == [2, 1, 2]
    assert res.support_counts["STA2"].tolist() == [2, 2, 2]

    # Fórmulas esperadas para STA1:
    # spectral_coefs = média simples por estação e período de ln(sqrt(H1*H2)/V) sobre trios válidos:
    # - EV1/STA1_01: p=0.1 -> 0.5*(ln 4 + ln 6) - ln 2; p=0.5 -> 0.5*(ln 8 + ln 12) - ln 4; p=2.0 -> 0.5*(ln 12 + ln 18) - ln 6
    # - EV2/STA1_01: p=0.1 -> 0.5*(ln 8 + ln 10) - ln 4; p=0.5 -> inválido; p=2.0 -> 0.5*(ln 20 + ln 30) - ln 10
    expected_hv = [
        0.5 * ((0.5 * (np.log(4.0) + np.log(6.0)) - np.log(2.0)) + (0.5 * (np.log(8.0) + np.log(10.0)) - np.log(4.0))),
        0.5 * (np.log(8.0) + np.log(12.0)) - np.log(4.0),
        0.5 * ((0.5 * (np.log(12.0) + np.log(18.0)) - np.log(6.0)) + (0.5 * (np.log(20.0) + np.log(30.0)) - np.log(10.0))),
    ]
    assert np.allclose(res.profiles["spectral_coefs"]["STA1"].to_numpy(), expected_hv, rtol=1e-12, atol=1e-12)

    # Referência OLS independente para os três perfis δS2S sobre os trios válidos de treino pré-LOF
    train_pre = res.train_pre_lof_df.sort_values("record_id", kind="mergesort").reset_index(drop=True)
    x_cov = train_pre[list(config.V2_MODEL_NUM_FEATURES)].astype(np.float64).to_numpy(dtype=np.float64)
    p_idx_map = {0.1: 1, 0.5: 2, 2.0: 3}
    invalid_set = {(s_id, idx) for s_id, idx, _ in invalid_entries}
    for j, p_val in enumerate(expected_periods):
        p_raw_idx = p_idx_map[p_val]
        valid_mask = []
        y_m, y_h, y_v = [], [], []
        for rid in train_pre["record_id"].astype(str):
            if any((f"{rid}::{c}", p_raw_idx) in invalid_set for c in ("V", "H1", "H2")):
                valid_mask.append(False)
                continue
            valid_mask.append(True)
            v_val = spectra_by_series[f"{rid}::V"][p_raw_idx]
            h1_val = spectra_by_series[f"{rid}::H1"][p_raw_idx]
            h2_val = spectra_by_series[f"{rid}::H2"][p_raw_idx]
            lv, lh1, lh2 = np.log(v_val), np.log(h1_val), np.log(h2_val)
            y_v.append(lv)
            y_h.append(0.5 * (lh1 + lh2))
            y_m.append((lv + lh1 + lh2) / 3.0)
        valid_mask_arr = np.asarray(valid_mask, dtype=bool)
        x_j = np.column_stack([np.ones(int(valid_mask_arr.sum()), dtype=np.float64), x_cov[valid_mask_arr]])
        for rep, y_arr in (
            ("spectral_means", np.asarray(y_m, dtype=np.float64)),
            ("spectral_horiz_means", np.asarray(y_h, dtype=np.float64)),
            ("spectral_vert_means", np.asarray(y_v, dtype=np.float64)),
        ):
            beta, _, _, _ = np.linalg.lstsq(x_j, y_arr, rcond=None)
            resid = y_arr - x_j @ beta
            sta1_mask = train_pre.loc[valid_mask_arr, "station_key"].astype(str).to_numpy() == "STA1"
            assert np.isclose(res.profiles[rep].loc[p_val, "STA1"], float(np.mean(resid[sta1_mask])), rtol=1e-12, atol=1e-12)

    # Trocar H1 e H2 preserva as representações horizontais simétricas e os mapas
    swapped_spectra = dict(spectra_by_series)
    for r in list(pga_rows) + extra_psa:
        rid = r["record_id"]
        swapped_spectra[f"{rid}::H1"], swapped_spectra[f"{rid}::H2"] = (
            spectra_by_series[f"{rid}::H2"],
            spectra_by_series[f"{rid}::H1"],
        )
    pga_swapped, psa_swapped = _build_custom_v2_fixture(
        tmp_path / "swapped",
        pga_rows=pga_rows,
        periods=periods,
        spectra_by_series=swapped_spectra,
        invalid_entries=invalid_entries,
        extra_psa_records=extra_psa,
    )
    res_swapped = prepare_data(
        cluster_col="all",
        use_v2=True,
        pga_path=str(pga_swapped),
        psa_v2_dir=str(psa_swapped),
        random_state=42,
        prep_config={
            "target_test_ratio": 0.2,
            "k_values": k_cfg,
        },
    )
    assert res_swapped.profiles is not None
    assert res_swapped.cluster_maps is not None
    for rep in ("spectral_coefs", "spectral_means", "spectral_horiz_means", "spectral_vert_means"):
        pd.testing.assert_frame_equal(res.profiles[rep], res_swapped.profiles[rep])
        assert res.cluster_maps[rep] == res_swapped.cluster_maps[rep]


def test_clustering_seam2_missing_support_error_and_pre_lof_history(tmp_path: Path):
    """Seam 2: erro por falta completa de suporte e preservação do histórico pré-LOF."""
    periods = [0.1, 0.5, 1.0]

    # Parte A: falta completa de suporte em STA1 no período 0.5 s deve levantar ValueError
    pga_rows_gap = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", pga=10.0),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", pga=11.0),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", pga=12.0),
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", pga=13.0),
        _make_pga_row("EV3/STA2_01", "EV3", "STA2", "STA2_01", pga=14.0),
        _make_pga_row("P0_A/STA2_01", "P0_A", "STA2", "STA2_01", gcmt_mw=5.8, pga=14.1),
        _make_pga_row("P0_B/STA2_01", "P0_B", "STA2", "STA2_01", gcmt_mw=5.9, pga=14.2),
        _make_pga_row("P2_A/STA2_01", "P2_A", "STA2", "STA2_01", gcmt_mw=6.8, pga=14.3),
        _make_pga_row("P2_B/STA2_01", "P2_B", "STA2", "STA2_01", gcmt_mw=7.0, pga=14.4),
        _make_pga_row("P3_A/STA2_01", "P3_A", "STA2", "STA2_01", gcmt_mw=7.4, pga=14.5),
        _make_pga_row("P3_B/STA2_01", "P3_B", "STA2", "STA2_01", gcmt_mw=7.6, pga=14.6),
    ]
    spectra_gap = {
        f"{r['record_id']}::{comp}": [1.0, 2.0, 3.0]
        for r in pga_rows_gap
        for comp in ("V", "H1", "H2")
    }
    # Todos os registros de treino de STA1 ficam inválidos no índice 1 (0.5 s)
    invalid_gap = [
        ("EV1/STA1_01::H1", 1, "temporal_resolution"),
        ("EV2/STA1_01::V", 1, "tail_sensitive"),
    ]
    pga_gap, psa_gap = _build_custom_v2_fixture(
        tmp_path / "gap",
        pga_rows=pga_rows_gap,
        periods=periods,
        spectra_by_series=spectra_gap,
        invalid_entries=invalid_gap,
    )
    with pytest.raises(ValueError, match="STA1.*0.5"):
        prepare_data(
            cluster_col="clusters_spectral_means",
            use_v2=True,
            pga_path=str(pga_gap),
            psa_v2_dir=str(psa_gap),
            prep_config={
                "target_test_ratio": 0.2,
                "k_values": {"spectral_means": 2},
            },
        )

    # Parte B: estação STA_OUT cujo único registro de treino é removido pelo LOF
    # mantém seu PSA válido no histórico pré-LOF e seu mapa de cluster para o teste.
    pga_rows_lof = []
    for idx, ev in enumerate(("EV1", "EV3", "EV4", "EV5")):
        pga_rows_lof.append(
            {
                **_make_pga_row(f"{ev}/STA1_01", ev, "STA1", "STA1_01", pga=10.0 + idx),
                "depth": 15.0 + idx,
                "calculated_epicentral_distance": 50.0 + idx * 2.0,
                "calculated_hypocentral_distance": 52.0 + idx * 2.0,
                "calculated_incidence_angle": 18.0 + idx * 0.5,
            }
        )
        pga_rows_lof.append(
            {
                **_make_pga_row(f"{ev}/STA2_01", ev, "STA2", "STA2_01", pga=10.5 + idx),
                "depth": 15.5 + idx,
                "calculated_epicentral_distance": 51.0 + idx * 2.0,
                "calculated_hypocentral_distance": 53.0 + idx * 2.0,
                "calculated_incidence_angle": 18.5 + idx * 0.5,
            }
        )
    # EV1 tem o único registro de treino de STA_OUT, com valores extremos nas features do LOF.
    pga_rows_lof.append(
        {
            **_make_pga_row("EV1/STA_OUT_01", "EV1", "STA_OUT", "STA_OUT_01", pga=5000.0),
            "depth": 250.0,
            "calculated_epicentral_distance": 1500.0,
            "calculated_hypocentral_distance": 1520.0,
            "calculated_incidence_angle": 85.0,
        }
    )
    # EV2 tem 2 registros (STA1 e STA_OUT); EV1 tem 3, EV3/EV4/EV5 têm 2 -> 20% de 11 = 2.2 -> EV2 é único com 2 ou empate resolvido;
    # para garantir EV2 no teste com ótimo único (3 / 15 = 0.2), adicionamos EV2 com 3 registros (STA1, STA2, STA_OUT) e mais 3 registros em EV3/EV4/EV5.
    pga_rows_lof.append(_make_pga_row("EV3/STA1_02", "EV3", "STA1", "STA1_02", pga=14.2))
    pga_rows_lof.append(_make_pga_row("EV4/STA2_02", "EV4", "STA2", "STA2_02", pga=14.7))
    pga_rows_lof.append(_make_pga_row("EV5/STA1_02", "EV5", "STA1", "STA1_02", pga=15.2))
    # Total = 16 registros; EV1 tem 4 registros, EV2 tem 3 (único mais próximo de 20% = 3.2 -> EV2 no teste).
    pga_rows_lof.append(_make_pga_row("EV1/STA1_02", "EV1", "STA1", "STA1_02", pga=13.5))
    pga_rows_lof.append(_make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", pga=10.2))
    pga_rows_lof.append(_make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", pga=10.3))
    pga_rows_lof.append(_make_pga_row("EV2/STA_OUT_01", "EV2", "STA_OUT", "STA_OUT_01", pga=10.4))
    # Preenche os demais estratos sem afetar EV1/EV2
    for ev, mw in (("P0_A", 5.8), ("P0_B", 5.9), ("P2_A", 6.8), ("P2_B", 7.0), ("P3_A", 7.4), ("P3_B", 7.6)):
        pga_rows_lof.append(_make_pga_row(f"{ev}/STA1_01", ev, "STA1", "STA1_01", gcmt_mw=mw, pga=11.0))

    spectra_lof: dict[str, list[float]] = {}
    for r in pga_rows_lof:
        rid = r["record_id"]
        if r["station_key"] == "STA_OUT":
            spectra_lof[f"{rid}::V"] = [2.0, 4.0, 6.0]
            spectra_lof[f"{rid}::H1"] = [4.0, 8.0, 12.0]
            spectra_lof[f"{rid}::H2"] = [6.0, 12.0, 18.0]
        else:
            spectra_lof[f"{rid}::V"] = [1.0, 1.0, 1.0]
            spectra_lof[f"{rid}::H1"] = [2.0, 1.0, 0.5]
            spectra_lof[f"{rid}::H2"] = [2.0, 1.0, 0.5]

    pga_lof, psa_lof = _build_custom_v2_fixture(
        tmp_path / "lof",
        pga_rows=pga_rows_lof,
        periods=periods,
        spectra_by_series=spectra_lof,
    )
    res_lof = prepare_data(
        cluster_col="clusters_spectral_means",
        use_v2=True,
        pga_path=str(pga_lof),
        psa_v2_dir=str(psa_lof),
        random_state=42,
        prep_config={
            "target_test_ratio": 0.2,
            "lof_n_neighbors": 5,
            "use_lof": True,
            "k_values": {"spectral_means": 2},
        },
    )

    assert res_lof.train_pre_lof_df is not None
    assert res_lof.train_df is not None
    assert res_lof.test_df is not None
    assert res_lof.profiles is not None
    assert res_lof.support_counts is not None
    assert res_lof.cluster_maps is not None

    # EV1/STA_OUT_01 foi removido da regressão pelo LOF, mas está no histórico pré-LOF
    assert "EV1/STA_OUT_01" in set(res_lof.train_pre_lof_df["record_id"])
    assert "EV1/STA_OUT_01" not in set(res_lof.train_df["record_id"])
    assert "STA_OUT" not in set(res_lof.train_df["station_key"])

    # Ainda assim, STA_OUT tem perfil, suporte=1 e rótulo no mapa aplicado ao teste
    assert "STA_OUT" in res_lof.profiles["spectral_means"].columns
    assert res_lof.support_counts["STA_OUT"].tolist() == [1, 1, 1]
    assert "STA_OUT" in res_lof.cluster_maps["spectral_means"]
    test_sta_out = res_lof.test_df[res_lof.test_df["station_key"] == "STA_OUT"]
    assert len(test_sta_out) == 1
    assert int(test_sta_out["clusters_spectral_means"].iloc[0]) == res_lof.cluster_maps["spectral_means"]["STA_OUT"]


def test_clustering_seam3_test_independence_shared_station_reproducibility_and_missing_map(
    tmp_path: Path,
):
    """Seam 3: independência dos espectros de teste, estação compartilhada, reprodutibilidade e erro sem mapa."""
    from psa_v2 import apply_cluster_map

    periods = [0.1, 0.5, 1.0, 2.0]
    # 3 estações no treino (STA1, STA2, STA3) com perfis distintos; EV3 vai para teste com STA1 e STA2.
    pga_rows = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", pga=10.0),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", pga=11.0),
        _make_pga_row("EV1/STA3_01", "EV1", "STA3", "STA3_01", pga=12.0),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", pga=13.0),
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", pga=14.0),
        _make_pga_row("EV2/STA3_01", "EV2", "STA3", "STA3_01", pga=15.0),
        _make_pga_row("EV4/STA1_01", "EV4", "STA1", "STA1_01", pga=16.0),
        _make_pga_row("EV4/STA2_01", "EV4", "STA2", "STA2_01", pga=17.0),
        _make_pga_row("EV3/STA1_01", "EV3", "STA1", "STA1_01", pga=18.0),
        _make_pga_row("EV3/STA2_01", "EV3", "STA2", "STA2_01", pga=19.0),
        _make_pga_row("P0_A/STA_PAD_01", "P0_A", "STA_PAD", "STA_PAD_01", gcmt_mw=5.8, pga=10.1),
        _make_pga_row("P0_B/STA_PAD_01", "P0_B", "STA_PAD", "STA_PAD_01", gcmt_mw=5.9, pga=10.2),
        _make_pga_row("P2_A/STA_PAD_01", "P2_A", "STA_PAD", "STA_PAD_01", gcmt_mw=6.8, pga=10.3),
        _make_pga_row("P2_B/STA_PAD_01", "P2_B", "STA_PAD", "STA_PAD_01", gcmt_mw=7.0, pga=10.4),
        _make_pga_row("P3_A/STA_PAD_01", "P3_A", "STA_PAD", "STA_PAD_01", gcmt_mw=7.4, pga=10.5),
        _make_pga_row("P3_B/STA_PAD_01", "P3_B", "STA_PAD", "STA_PAD_01", gcmt_mw=7.6, pga=10.6),
    ]

    def _base_spectra(test_mult: float) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {}
        for r in pga_rows:
            rid = r["record_id"]
            if r["seismic_id"] == "EV3":
                # No segundo conjunto, STA1 no teste recebe a forma invertida (igual a STA2) e escala extrema
                if r["station_key"] == "STA1" and test_mult != 1.0:
                    out[f"{rid}::V"] = [1000.0, 200.0, 50.0, 10.0]
                    out[f"{rid}::H1"] = [2000.0, 400.0, 100.0, 20.0]
                    out[f"{rid}::H2"] = [2000.0, 400.0, 100.0, 20.0]
                else:
                    out[f"{rid}::V"] = [1.0 * test_mult, 2.0 * test_mult, 4.0 * test_mult, 8.0 * test_mult]
                    out[f"{rid}::H1"] = [2.0 * test_mult, 4.0 * test_mult, 8.0 * test_mult, 16.0 * test_mult]
                    out[f"{rid}::H2"] = [2.0 * test_mult, 4.0 * test_mult, 8.0 * test_mult, 16.0 * test_mult]
            elif r["station_key"] == "STA1":
                out[f"{rid}::V"] = [1.0, 2.0, 4.0, 8.0]
                out[f"{rid}::H1"] = [2.0, 4.0, 8.0, 16.0]
                out[f"{rid}::H2"] = [2.0, 4.0, 8.0, 16.0]
            elif r["station_key"] == "STA2":
                out[f"{rid}::V"] = [8.0, 4.0, 2.0, 1.0]
                out[f"{rid}::H1"] = [16.0, 8.0, 4.0, 2.0]
                out[f"{rid}::H2"] = [16.0, 8.0, 4.0, 2.0]
            else:
                out[f"{rid}::V"] = [1.0, 5.0, 5.0, 1.0]
                out[f"{rid}::H1"] = [1.0, 10.0, 10.0, 1.0]
                out[f"{rid}::H2"] = [1.0, 10.0, 10.0, 1.0]
        return out

    pga_a, psa_a = _build_custom_v2_fixture(
        tmp_path / "pub_a",
        pga_rows=pga_rows,
        periods=periods,
        spectra_by_series=_base_spectra(1.0),
    )
    pga_b, psa_b = _build_custom_v2_fixture(
        tmp_path / "pub_b",
        pga_rows=pga_rows,
        periods=periods,
        spectra_by_series=_base_spectra(500.0),
    )
    cfg = {
        "target_test_ratio": 0.2,
        "k_values": {
            "spectral_coefs": 2,
            "spectral_means": 2,
            "spectral_horiz_means": 2,
            "spectral_vert_means": 2,
        },
    }

    res_a1 = prepare_data(
        cluster_col="all",
        use_v2=True,
        pga_path=str(pga_a),
        psa_v2_dir=str(psa_a),
        random_state=42,
        prep_config=cfg,
    )
    res_a2 = prepare_data(
        cluster_col="all",
        use_v2=True,
        pga_path=str(pga_a),
        psa_v2_dir=str(psa_a),
        random_state=42,
        prep_config=cfg,
    )
    res_b = prepare_data(
        cluster_col="all",
        use_v2=True,
        pga_path=str(pga_b),
        psa_v2_dir=str(psa_b),
        random_state=42,
        prep_config=cfg,
    )

    assert res_a1.profiles is not None and res_b.profiles is not None
    assert res_a1.support_counts is not None and res_b.support_counts is not None
    assert res_a1.cluster_maps is not None and res_a2.cluster_maps is not None and res_b.cluster_maps is not None
    assert res_a1.train_df is not None and res_b.train_df is not None
    assert res_a1.test_df is not None and res_b.test_df is not None

    # Reprodutibilidade com mesma entrada, configuração e semente
    assert res_a1.cluster_maps == res_a2.cluster_maps
    assert res_a1.diagnostics["clustering"]["random_state"] == 42
    assert res_a1.diagnostics["clustering"]["n_init"] == 50

    # Alterar apenas espectros de teste preserva perfis, suportes, mapas e rótulos
    pd.testing.assert_frame_equal(res_a1.support_counts, res_b.support_counts)
    assert res_a1.cluster_maps == res_b.cluster_maps
    for rep, col in (
        ("spectral_coefs", "clusters_spectral_coefs"),
        ("spectral_means", "clusters_spectral_means"),
        ("spectral_horiz_means", "clusters_spectral_horiz_means"),
        ("spectral_vert_means", "clusters_spectral_vert_means"),
    ):
        pd.testing.assert_frame_equal(res_a1.profiles[rep], res_b.profiles[rep])
        pd.testing.assert_series_equal(res_a1.train_df[col], res_b.train_df[col])
        pd.testing.assert_series_equal(res_a1.test_df[col], res_b.test_df[col])

    # Estação compartilhada STA1 no teste mantém exatamente o rótulo do mapa de treino
    sta1_test_label = int(
        res_b.test_df.loc[res_b.test_df["station_key"] == "STA1", "clusters_spectral_means"].iloc[0]
    )
    assert sta1_test_label == res_b.cluster_maps["spectral_means"]["STA1"]

    # Estação sem mapa de treino gera erro identificável
    df_unknown = pd.DataFrame([{"record_id": "NEW/UNK_01", "station_key": "STA_UNKNOWN"}])
    with pytest.raises(ValueError, match="STA_UNKNOWN"):
        apply_cluster_map(df_unknown, res_a1.cluster_maps["spectral_means"], "clusters_spectral_means")


def test_clustering_seam4_snapshot_v0005_380_points_k_and_reproducibility():
    """Seam 4: snapshot v0005 com 380 pontos, 149 estações, K configurados e reprodutibilidade."""
    pga_path = Path("earthquakes_pga.csv")
    psa_dir = Path("publicacoes_psa/v0005")
    before = {
        p.name: _sha256_bytes(p.read_bytes())
        for p in [pga_path, *sorted(psa_dir.iterdir())]
    }

    res1 = prepare_data(cluster_col="all", use_v2=True)
    res2 = prepare_data(cluster_col="all", use_v2=True)

    assert res1.profiles is not None and res2.profiles is not None
    assert res1.support_counts is not None and res2.support_counts is not None
    assert res1.cluster_maps is not None and res2.cluster_maps is not None
    assert res1.train_df is not None and res1.test_df is not None

    # 1.647 registros elegíveis, 72 eventos, split v3, 380 pontos publicados e 149 estações conhecidas
    assert len(res1.eligible_df) == 1647
    assert res1.eligible_df["seismic_id"].nunique() == 72
    assert res1.split_info is not None
    assert res1.split_info["protocol_id"] == "known_stations_mw_stratified_v3"
    assert len(res1.support_counts) == 380
    assert list(res1.support_counts.index) == sorted(res1.support_counts.index.tolist())
    assert float(res1.support_counts.index.min()) >= 0.1
    assert float(res1.support_counts.index.max()) <= 2.0
    assert len(res1.support_counts.columns) == 149
    assert int(res1.support_counts.to_numpy().min()) >= 1
    pd.testing.assert_frame_equal(res1.support_counts, res2.support_counts)
    pd.testing.assert_frame_equal(res1.train_df, res2.train_df)
    pd.testing.assert_frame_equal(res1.test_df, res2.test_df)

    expected_k = dict(config.OPTIMAL_K_VALUES)
    assert res1.diagnostics["clustering"]["k_values"] == expected_k
    assert res1.diagnostics["clustering"]["period_count"] == 380
    assert res1.diagnostics["clustering"]["history_scope"] == "train_pre_lof"
    assert res1.diagnostics["clustering"]["random_state"] == 42
    assert res1.diagnostics["clustering"]["n_init"] == 50

    for rep, k in expected_k.items():
        assert len(res1.profiles[rep]) == 380
        assert len(res1.cluster_maps[rep]) == 149
        assert set(res1.cluster_maps[rep].values()).issubset(set(range(k)))
        assert res1.cluster_maps[rep] == res2.cluster_maps[rep]
        pd.testing.assert_frame_equal(res1.profiles[rep], res2.profiles[rep])

    for col in (
        "clusters_spectral_coefs",
        "clusters_spectral_means",
        "clusters_spectral_horiz_means",
        "clusters_spectral_vert_means",
    ):
        assert col in res1.train_df.columns
        assert col in res1.test_df.columns
        assert not res1.train_df[col].isna().any()
        assert not res1.test_df[col].isna().any()

    after = {
        p.name: _sha256_bytes(p.read_bytes())
        for p in [pga_path, *sorted(psa_dir.iterdir())]
    }
    assert after == before


def test_log_period_weights_and_clustering_matrix_no_minmax():
    """Ponderação em ln(T), validação da grade e matriz sem MinMaxScaler."""
    from psa_v2 import (
        V2_KMEANS_N_INIT,
        compute_log_period_weights,
        prepare_clustering_matrix,
    )

    assert V2_KMEANS_N_INIT == 50

    # Caso degenerado N=1
    w1 = compute_log_period_weights([0.5])
    assert np.allclose(w1, [1.0], rtol=1e-12, atol=1e-12)

    # Grade inválida deve falhar explicitamente
    for bad_grid in (
        [],
        [0.0, 0.5],
        [-0.1, 0.5],
        [0.1, float("nan"), 0.5],
        [0.1, float("inf"), 0.5],
        [0.1, 0.1, 0.5],
        [0.5, 0.2, 1.0],
    ):
        with pytest.raises(ValueError):
            compute_log_period_weights(bad_grid)

    # Progressão geométrica tem passos iguais em ln(T) -> todos os pesos = 1.0
    w_geom = compute_log_period_weights([0.1, 0.2, 0.4, 0.8])
    assert np.allclose(w_geom, np.ones(4), rtol=1e-12, atol=1e-12)

    # Grade linear: média dos pesos quadráticos = 1 e oitava [0.1, 0.2] tem peso
    # agregado maior por ponto que [1.0, 2.0], equilibrando o peso total da oitava.
    linear_grid = np.round(np.linspace(0.1, 2.0, 20), 4)
    w_lin = compute_log_period_weights(linear_grid)
    assert np.isclose(np.mean(w_lin ** 2), 1.0, rtol=1e-12, atol=1e-12)
    assert w_lin[0] > w_lin[-1]

    # Matriz de clusterização transpõe para estação x período e preserva amplitude (sem MinMaxScaler)
    prof = pd.DataFrame(
        {"STA_A": [1.0, 2.0, 3.0, 4.0], "STA_B": [2.0, 4.0, 6.0, 8.0]},
        index=pd.Index([0.1, 0.2, 0.4, 0.8], name="period_s"),
    )
    mat = prepare_clustering_matrix(prof)
    assert list(mat.index) == ["STA_A", "STA_B"]
    assert list(mat.columns) == [0.1, 0.2, 0.4, 0.8]
    assert np.allclose(mat.loc["STA_B"].to_numpy(), 2.0 * mat.loc["STA_A"].to_numpy(), rtol=1e-12)


def test_spectral_coefs_scale_invariance_and_s2s_pga_independence(tmp_path: Path):
    """Invariância de spectral_coefs a escala, recuperação δS2S ortogonal e independência de PGA."""
    periods = [0.1, 0.5, 1.0]
    # 10 registros de treino pareados em STA1 e STA2 (covariáveis balanceadas/ortogonais à estação) e 1 evento de teste (EV_T)
    pga_rows = [
        {**_make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", gcmt_mw=6.1, pga=10.0), "depth": 10.0, "calculated_hypocentral_distance": 30.0, "source_off_shore": False},
        {**_make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", gcmt_mw=6.1, pga=11.0), "depth": 10.0, "calculated_hypocentral_distance": 30.0, "source_off_shore": False},
        {**_make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", gcmt_mw=6.4, pga=12.0), "depth": 20.0, "calculated_hypocentral_distance": 60.0, "source_off_shore": True},
        {**_make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", gcmt_mw=6.4, pga=13.0), "depth": 20.0, "calculated_hypocentral_distance": 60.0, "source_off_shore": True},
        {**_make_pga_row("P0_A/STA1_01", "P0_A", "STA1", "STA1_01", gcmt_mw=5.8, pga=14.0), "depth": 12.0, "calculated_hypocentral_distance": 35.0, "source_off_shore": False},
        {**_make_pga_row("P0_A/STA2_01", "P0_A", "STA2", "STA2_01", gcmt_mw=5.8, pga=14.5), "depth": 12.0, "calculated_hypocentral_distance": 35.0, "source_off_shore": False},
        {**_make_pga_row("P0_B/STA1_01", "P0_B", "STA1", "STA1_01", gcmt_mw=5.9, pga=15.0), "depth": 15.0, "calculated_hypocentral_distance": 50.0, "source_off_shore": True},
        {**_make_pga_row("P0_B/STA2_01", "P0_B", "STA2", "STA2_01", gcmt_mw=5.9, pga=15.5), "depth": 15.0, "calculated_hypocentral_distance": 50.0, "source_off_shore": True},
        {**_make_pga_row("P2_A/STA1_01", "P2_A", "STA1", "STA1_01", gcmt_mw=6.8, pga=16.0), "depth": 25.0, "calculated_hypocentral_distance": 70.0, "source_off_shore": False},
        {**_make_pga_row("P2_A/STA2_01", "P2_A", "STA2", "STA2_01", gcmt_mw=6.8, pga=16.5), "depth": 25.0, "calculated_hypocentral_distance": 70.0, "source_off_shore": False},
        {**_make_pga_row("P2_B/STA1_01", "P2_B", "STA1", "STA1_01", gcmt_mw=7.0, pga=17.0), "depth": 30.0, "calculated_hypocentral_distance": 90.0, "source_off_shore": True},
        {**_make_pga_row("P2_B/STA2_01", "P2_B", "STA2", "STA2_01", gcmt_mw=7.0, pga=17.5), "depth": 30.0, "calculated_hypocentral_distance": 90.0, "source_off_shore": True},
        {**_make_pga_row("P3_A/STA1_01", "P3_A", "STA1", "STA1_01", gcmt_mw=7.4, pga=18.0), "depth": 35.0, "calculated_hypocentral_distance": 110.0, "source_off_shore": False},
        {**_make_pga_row("P3_A/STA2_01", "P3_A", "STA2", "STA2_01", gcmt_mw=7.4, pga=18.5), "depth": 35.0, "calculated_hypocentral_distance": 110.0, "source_off_shore": False},
        {**_make_pga_row("P3_B/STA1_01", "P3_B", "STA1", "STA1_01", gcmt_mw=7.6, pga=19.0), "depth": 40.0, "calculated_hypocentral_distance": 130.0, "source_off_shore": True},
        {**_make_pga_row("P3_B/STA2_01", "P3_B", "STA2", "STA2_01", gcmt_mw=7.6, pga=19.5), "depth": 40.0, "calculated_hypocentral_distance": 130.0, "source_off_shore": True},
        # Evento de teste
        {**_make_pga_row("EV_T/STA1_01", "EV_T", "STA1", "STA1_01", gcmt_mw=6.2, pga=20.0), "depth": 18.0, "calculated_hypocentral_distance": 55.0, "source_off_shore": False},
    ]
    # Efeito de sítio puro (+0.3 em STA1, -0.3 em STA2) ortogonal às covariáveis quando
    # ln(PSA) = 0.4*mw - 0.005*R_hyp + site_term (com pares idênticos de covariáveis em STA1 e STA2).
    spectra_base: dict[str, list[float]] = {}
    for r in pga_rows:
        rid = r["record_id"]
        gmpe_part = 0.4 * float(r["gcmt_mw"]) - 0.005 * float(r["calculated_hypocentral_distance"])
        site = 0.3 if r["station_key"] == "STA1" else -0.3
        base_v = np.exp(gmpe_part + site)
        hv = 2.0 if r["station_key"] == "STA1" else 0.5
        spectra_base[f"{rid}::V"] = [float(base_v), float(base_v), float(base_v)]
        spectra_base[f"{rid}::H1"] = [float(base_v * hv), float(base_v * hv), float(base_v * hv)]
        spectra_base[f"{rid}::H2"] = [float(base_v * hv), float(base_v * hv), float(base_v * hv)]

    pga_1, psa_1 = _build_custom_v2_fixture(
        tmp_path / "s1", pga_rows=pga_rows, periods=periods, spectra_by_series=spectra_base
    )
    # Multiplica todos os componentes de EV1/STA1_01 por 100 e altera PGA reportada de todos os registros
    pga_rows_2 = [{**r, "peak_ground_acceleration": float(r["peak_ground_acceleration"]) * 99.0 + 123.0} for r in pga_rows]
    spectra_scaled = dict(spectra_base)
    for comp in ("V", "H1", "H2"):
        spectra_scaled[f"EV1/STA1_01::{comp}"] = [x * 100.0 for x in spectra_base[f"EV1/STA1_01::{comp}"]]
    pga_2, psa_2 = _build_custom_v2_fixture(
        tmp_path / "s2", pga_rows=pga_rows_2, periods=periods, spectra_by_series=spectra_scaled
    )

    cfg = {"target_test_ratio": 0.2, "k_values": {r: 2 for r in ("spectral_coefs", "spectral_means", "spectral_horiz_means", "spectral_vert_means")}}
    res1 = prepare_data(cluster_col="all", use_v2=True, pga_path=str(pga_1), psa_v2_dir=str(psa_1), random_state=42, prep_config=cfg)
    res2 = prepare_data(cluster_col="all", use_v2=True, pga_path=str(pga_2), psa_v2_dir=str(psa_2), random_state=42, prep_config=cfg)

    assert res1.profiles is not None and res2.profiles is not None
    # spectral_coefs é invariante à multiplicação escalar simultânea de V/H1/H2 e à PGA
    pd.testing.assert_frame_equal(res1.profiles["spectral_coefs"], res2.profiles["spectral_coefs"])
    assert np.allclose(res1.profiles["spectral_coefs"]["STA1"].to_numpy(), np.log(2.0), rtol=1e-12)
    assert np.allclose(res1.profiles["spectral_coefs"]["STA2"].to_numpy(), np.log(0.5), rtol=1e-12)

    # Recuperação exata do efeito de sítio ortogonal (+0.3 em STA1, -0.3 em STA2) em spectral_vert_means;
    # como ln(H) = ln(V) + ln(hv) e ln(hv) também é ortogonal (±ln 2), os três perfis δS2S recuperam
    # exatamente a diferença de sítio após descontar as covariáveis GMPE.
    assert np.allclose(res1.profiles["spectral_vert_means"]["STA1"].to_numpy(), 0.3, rtol=1e-12, atol=1e-12)
    assert np.allclose(res1.profiles["spectral_vert_means"]["STA2"].to_numpy(), -0.3, rtol=1e-12, atol=1e-12)
    assert np.allclose(res1.profiles["spectral_horiz_means"]["STA1"].to_numpy(), 0.3 + np.log(2.0), rtol=1e-12, atol=1e-12)
    assert np.allclose(res1.profiles["spectral_horiz_means"]["STA2"].to_numpy(), -0.3 + np.log(0.5), rtol=1e-12, atol=1e-12)
    assert np.allclose(
        res1.profiles["spectral_means"]["STA1"].to_numpy(),
        0.3 + (2.0 / 3.0) * np.log(2.0),
        rtol=1e-12,
        atol=1e-12,
    )

    # Alterar apenas PGA reportada preserva os quatro perfis e mapas de cluster
    pga_3, psa_3 = _build_custom_v2_fixture(
        tmp_path / "s3", pga_rows=pga_rows_2, periods=periods, spectra_by_series=spectra_base
    )
    res3 = prepare_data(cluster_col="all", use_v2=True, pga_path=str(pga_3), psa_v2_dir=str(psa_3), random_state=42, prep_config=cfg)
    assert res3.profiles is not None
    for rep in ("spectral_coefs", "spectral_means", "spectral_horiz_means", "spectral_vert_means"):
        pd.testing.assert_frame_equal(res1.profiles[rep], res3.profiles[rep])
    assert res1.cluster_maps == res3.cluster_maps


def test_profile_validation_precedence_positivity_and_ols_constraints(tmp_path: Path):
    """Precedência support==0 > positividade > OLS (>=6 válidos) e tolerância a célula mascarada."""
    periods = [0.1, 0.5]
    pga_rows = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", pga=10.0),
        _make_pga_row("EV1/STA1_02", "EV1", "STA1", "STA1_02", pga=10.5),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", pga=11.0),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", pga=12.0),
        _make_pga_row("EV2/STA1_02", "EV2", "STA1", "STA1_02", pga=12.5),
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", pga=13.0),
        _make_pga_row("P0_A/STA1_01", "P0_A", "STA1", "STA1_01", gcmt_mw=5.8, pga=14.0),
        _make_pga_row("P0_B/STA2_01", "P0_B", "STA2", "STA2_01", gcmt_mw=5.9, pga=15.0),
        _make_pga_row("P2_A/STA1_01", "P2_A", "STA1", "STA1_01", gcmt_mw=6.8, pga=16.0),
        _make_pga_row("P2_B/STA2_01", "P2_B", "STA2", "STA2_01", gcmt_mw=7.0, pga=17.0),
        _make_pga_row("P3_A/STA1_01", "P3_A", "STA1", "STA1_01", gcmt_mw=7.4, pga=18.0),
        _make_pga_row("P3_B/STA2_01", "P3_B", "STA2", "STA2_01", gcmt_mw=7.6, pga=19.0),
    ]
    base_spec = {f"{r['record_id']}::{c}": [2.0, 2.0] for r in pga_rows for c in ("V", "H1", "H2")}
    cfg = {"target_test_ratio": 0.2, "k_values": {"spectral_means": 2}}

    # 1. Célula <= 0 em célula MASCARADA como inválida deve ser tolerada normalmente
    spec_masked_neg = dict(base_spec)
    spec_masked_neg["EV1/STA1_01::V"] = [-5.0, 2.0]
    pga_ok, psa_ok = _build_custom_v2_fixture(
        tmp_path / "masked_neg",
        pga_rows=pga_rows,
        periods=periods,
        spectra_by_series=spec_masked_neg,
        invalid_entries=[("EV1/STA1_01::V", 0, "tail_sensitive")],
    )
    res_ok = prepare_data(cluster_col="clusters_spectral_means", use_v2=True, pga_path=str(pga_ok), psa_v2_dir=str(psa_ok), prep_config=cfg)
    assert res_ok.profiles is not None

    # 2. Célula <= 0 em trio VÁLIDO de treino levanta ValueError
    train_rid = str(res_ok.train_pre_lof_df["record_id"].iloc[0])
    spec_valid_zero = dict(base_spec)
    spec_valid_zero[f"{train_rid}::H1"] = [0.0, 2.0]
    pga_z, psa_z = _build_custom_v2_fixture(
        tmp_path / "valid_zero", pga_rows=pga_rows, periods=periods, spectra_by_series=spec_valid_zero
    )
    with pytest.raises(ValueError, match="positivo|positiv"):
        prepare_data(cluster_col="clusters_spectral_means", use_v2=True, pga_path=str(pga_z), psa_v2_dir=str(psa_z), prep_config=cfg)

    # 3. Precedência: support == 0 vence mesmo se houver menos de 6 válidos ou PSA <= 0 em outro lugar
    spec_prec = dict(base_spec)
    spec_prec[f"{train_rid}::V"] = [0.0, 2.0]
    invalid_prec = [(f"{r['record_id']}::V", 1, "tail_sensitive") for r in pga_rows if r["station_key"] == "STA1"]
    pga_p, psa_p = _build_custom_v2_fixture(
        tmp_path / "prec", pga_rows=pga_rows, periods=periods, spectra_by_series=spec_prec, invalid_entries=invalid_prec
    )
    with pytest.raises(ValueError, match="STA1.*0.5"):
        prepare_data(cluster_col="clusters_spectral_means", use_v2=True, pga_path=str(pga_p), psa_v2_dir=str(psa_p), prep_config=cfg)

    # 4. Menos de 6 registros válidos no período para OLS levanta ValueError
    # Mantendo apenas os 4 registros de EV1 e EV2 (1 por estação/evento ou 2 por estação no máximo)
    # em p=0.5 deixa <= 4 válidos na OLS
    invalid_ols = [
        (f"{r['record_id']}::V", 1, "tail_sensitive")
        for r in pga_rows
        if r["record_id"] not in ("EV1/STA1_01", "EV1/STA2_01", "EV2/STA1_01", "EV2/STA2_01")
    ]
    pga_ols, psa_ols = _build_custom_v2_fixture(
        tmp_path / "ols_low", pga_rows=pga_rows, periods=periods, spectra_by_series=base_spec, invalid_entries=invalid_ols
    )
    with pytest.raises(ValueError, match="OLS|6"):
        prepare_data(cluster_col="clusters_spectral_means", use_v2=True, pga_path=str(pga_ols), psa_v2_dir=str(psa_ols), prep_config=cfg)


def test_diagnostics_clustering_policy_and_summary(tmp_path: Path):
    """Diagnósticos registram clustering_policy (sem hv_epsilon) e resumo textual exibe política."""
    from data_preparation import format_preparation_summary

    periods = [0.1, 0.5, 1.0]
    pga_rows = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", pga=10.0),
        _make_pga_row("EV1/STA1_02", "EV1", "STA1", "STA1_02", pga=10.5),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", pga=11.0),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", pga=12.0),
        _make_pga_row("EV2/STA1_02", "EV2", "STA1", "STA1_02", pga=12.5),
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", pga=13.0),
        _make_pga_row("P0_A/STA1_01", "P0_A", "STA1", "STA1_01", gcmt_mw=5.8, pga=14.0),
        _make_pga_row("P0_B/STA2_01", "P0_B", "STA2", "STA2_01", gcmt_mw=5.9, pga=15.0),
        _make_pga_row("P2_A/STA1_01", "P2_A", "STA1", "STA1_01", gcmt_mw=6.8, pga=16.0),
        _make_pga_row("P2_B/STA2_01", "P2_B", "STA2", "STA2_01", gcmt_mw=7.0, pga=17.0),
        _make_pga_row("P3_A/STA1_01", "P3_A", "STA1", "STA1_01", gcmt_mw=7.4, pga=18.0),
        _make_pga_row("P3_B/STA2_01", "P3_B", "STA2", "STA2_01", gcmt_mw=7.6, pga=19.0),
    ]
    base_spec = {f"{r['record_id']}::{c}": [2.0, 2.0, 2.0] for r in pga_rows for c in ("V", "H1", "H2")}
    pga_path, psa_dir = _build_custom_v2_fixture(
        tmp_path / "policy", pga_rows=pga_rows, periods=periods, spectra_by_series=base_spec
    )
    res_clusters = prepare_data(
        cluster_col="clusters_spectral_means",
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={"target_test_ratio": 0.2, "k_values": {"spectral_means": 2}},
    )
    expected_policy = {
        "profile_method": "log_hv_and_gmpe_ols_s2s_v1",
        "period_weighting": "sqrt_delta_log_period",
        "scaling_policy": "none",
        "n_init": 50,
        "s2s_covariates": list(config.V2_MODEL_NUM_FEATURES),
    }
    assert "hv_epsilon" not in res_clusters.diagnostics["config"]
    assert "hv_epsilon" not in res_clusters.diagnostics["clustering"]
    assert res_clusters.diagnostics["config"]["clustering_policy"] == expected_policy
    assert res_clusters.diagnostics["clustering"]["clustering_policy"] == expected_policy

    summary_with = format_preparation_summary(res_clusters)
    assert "log_hv_and_gmpe_ols_s2s_v1" in summary_with
    assert "sqrt_delta_log_period" in summary_with
    assert "n_init=50" in summary_with

    res_no_clusters = prepare_data(
        cluster_col=None,
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={"target_test_ratio": 0.2, "run_clusters": False},
    )
    summary_without = format_preparation_summary(res_no_clusters)
    assert "Política de perfis/clusterização" not in summary_without

    res_no_split = prepare_data(
        cluster_col=None,
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={"run_split": False},
    )
    summary_no_split = format_preparation_summary(res_no_split)
    assert "Política de perfis/clusterização" not in summary_no_split


def test_rank_deficient_ols_deterministic_under_row_reordering(tmp_path: Path):
    """Posto reduzido com >= 6 válidos produz perfis idênticos independente da ordem das linhas."""
    periods = [0.1, 0.5]
    pga_rows = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", gcmt_mw=6.2, pga=10.0),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", gcmt_mw=6.2, pga=11.0),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", gcmt_mw=6.2, pga=12.0),
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", gcmt_mw=6.2, pga=13.0),
        _make_pga_row("P0_A/STA1_01", "P0_A", "STA1", "STA1_01", gcmt_mw=5.8, pga=14.0),
        _make_pga_row("P0_B/STA2_01", "P0_B", "STA2", "STA2_01", gcmt_mw=5.9, pga=15.0),
        _make_pga_row("P2_A/STA1_01", "P2_A", "STA1", "STA1_01", gcmt_mw=6.8, pga=16.0),
        _make_pga_row("P2_B/STA2_01", "P2_B", "STA2", "STA2_01", gcmt_mw=7.0, pga=17.0),
        _make_pga_row("P3_A/STA1_01", "P3_A", "STA1", "STA1_01", gcmt_mw=7.4, pga=18.0),
        _make_pga_row("P3_B/STA2_01", "P3_B", "STA2", "STA2_01", gcmt_mw=7.6, pga=19.0),
        _make_pga_row("P1_C/STA1_01", "P1_C", "STA1", "STA1_01", gcmt_mw=6.3, pga=20.0),
        _make_pga_row("P1_D/STA2_01", "P1_D", "STA2", "STA2_01", gcmt_mw=6.3, pga=21.0),
    ]
    # Todas as demais covariáveis além de gcmt_mw são constantes -> posto reduzido na matriz OLS.
    spectra = {
        f"{r['record_id']}::{c}": (
            [3.0, 5.0] if r["station_key"] == "STA1" else [1.5, 2.5]
        )
        for r in pga_rows
        for c in ("V", "H1", "H2")
    }
    pga_1, psa_1 = _build_custom_v2_fixture(
        tmp_path / "ord1", pga_rows=pga_rows, periods=periods, spectra_by_series=spectra
    )
    pga_2, psa_2 = _build_custom_v2_fixture(
        tmp_path / "ord2", pga_rows=list(reversed(pga_rows)), periods=periods, spectra_by_series=spectra
    )
    cfg = {"target_test_ratio": 0.2, "k_values": {r: 2 for r in ("spectral_coefs", "spectral_means", "spectral_horiz_means", "spectral_vert_means")}}
    res1 = prepare_data(cluster_col="all", use_v2=True, pga_path=str(pga_1), psa_v2_dir=str(psa_1), random_state=42, prep_config=cfg)
    res2 = prepare_data(cluster_col="all", use_v2=True, pga_path=str(pga_2), psa_v2_dir=str(psa_2), random_state=42, prep_config=cfg)
    assert res1.profiles is not None and res2.profiles is not None
    for rep in ("spectral_coefs", "spectral_means", "spectral_horiz_means", "spectral_vert_means"):
        pd.testing.assert_frame_equal(res1.profiles[rep], res2.profiles[rep])


