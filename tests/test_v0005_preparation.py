"""Testes públicos do caminho v0005 em ``prepare_data`` (Seam 1, 2 e 3)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from data_preparation import prepare_data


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


def build_v2_fixture(
    root: Path,
    *,
    pga_rows: list[dict[str, Any]] | None = None,
    periods: list[float] | None = None,
    invalid_entries: list[tuple[str, int, str]] | None = None,
    version: str = "v0005",
) -> tuple[Path, Path]:
    """Cria um catálogo PGA e uma publicação PSA v2 válidos e pequenos."""
    if periods is None:
        periods = [0.1, 0.5, 1.0, 2.0]

    if pga_rows is None:
        pga_rows = [
            {
                "record_id": "EV1/STA1_01",
                "seismic_id": "EV1",
                "date": "2020-01-01",
                "time": "10:00:00",
                "magnitude": 6.4,
                "magnitude_type": "Ms",
                "gcmt_mw": 6.5,
                "station_key": "STA1",
                "file": "STA1_01",
                "peak_ground_acceleration": 12.5,
                "depth": 15.0,
                "latitude": 17.0,
                "longitude": -100.0,
                "station_latitude": 17.1,
                "station_longitude": -100.1,
                "source_off_shore": True,
                "calculated_epicentral_distance": 50.0,
                "calculated_hypocentral_distance": 52.2,
                "calculated_incidence_angle": 18.0,
            },
            {
                "record_id": "EV1/STA2_01",
                "seismic_id": "EV1",
                "date": "2020-01-01",
                "time": "10:00:00",
                "magnitude": 6.4,
                "magnitude_type": "Ms",
                "gcmt_mw": 6.5,
                "station_key": "STA2",
                "file": "STA2_01",
                "peak_ground_acceleration": 8.0,
                "depth": 15.0,
                "latitude": 17.0,
                "longitude": -100.0,
                "station_latitude": 17.2,
                "station_longitude": -100.2,
                "source_off_shore": True,
                "calculated_epicentral_distance": 80.0,
                "calculated_hypocentral_distance": 81.4,
                "calculated_incidence_angle": 22.0,
            },
        ]

    psa_dir = root / version
    psa_dir.mkdir(parents=True, exist_ok=True)

    pga_path = root / "earthquakes_pga.csv"
    pd.DataFrame(pga_rows).to_csv(pga_path, index=False)

    records_rows = [
        {
            "record_id": r["record_id"],
            "seismic_id": r["seismic_id"],
            "event_package": f"pkg/{r['seismic_id']}",
            "station_key": r["station_key"],
            "file": r["file"],
        }
        for r in pga_rows
    ]
    df_records = pd.DataFrame(records_rows)
    df_records.to_csv(psa_dir / "psa_records.csv", index=False)

    series_rows = []
    spectra_cols: dict[str, list[float]] = {"period_s": list(periods)}
    invalid_set = {(s_id, idx): reason for s_id, idx, reason in (invalid_entries or [])}

    for rec_idx, r in enumerate(pga_rows):
        for comp_idx, comp in enumerate(("V", "H1", "H2")):
            s_id = f"{r['record_id']}::{comp}"
            series_rows.append(
                {
                    "series_id": s_id,
                    "record_id": r["record_id"],
                    "component": comp,
                }
            )
            vals = []
            for p_idx in range(len(periods)):
                if (s_id, p_idx) in invalid_set:
                    vals.append(float("nan"))
                else:
                    vals.append(float(1.0 + 0.1 * rec_idx + 0.2 * comp_idx + 0.05 * p_idx))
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
        "configuration": configuration,
        "serialization_policy": serialization_policy,
    }
    manifest: dict[str, Any] = {
        "psa_schema": "psa-v2",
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
            for r in pga_rows
        ],
    }

    all_hashes = {
        **csv_hashes,
        "execution_report": _canonical_json_hash(report),
        "manifest": _canonical_json_hash(manifest),
    }
    report["artifact_hashes"] = all_hashes
    manifest["artifact_hashes"] = all_hashes

    (psa_dir / "execution_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (psa_dir / "psa_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return pga_path, psa_dir


def test_prepare_data_v2_loads_valid_fixture_and_preserves_hashes(tmp_path: Path):
    """Seam 1: carrega publicação v2 válida sem alterar os 7 insumos."""
    pga_path, psa_dir = build_v2_fixture(
        tmp_path,
        invalid_entries=[("EV1/STA1_01::V", 0, "temporal_resolution")],
    )
    before = {
        p.name: _sha256_bytes(p.read_bytes())
        for p in [pga_path, *sorted(psa_dir.iterdir())]
    }

    result = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={"run_split": False},
    )

    assert len(result.eligible_df) == 2
    assert result.diagnostics["counts"]["catalog_records"] == 2
    assert result.diagnostics["counts"]["eligible_records"] == 2
    assert result.diagnostics["publication_version"] == "v0005"

    after = {
        p.name: _sha256_bytes(p.read_bytes())
        for p in [pga_path, *sorted(psa_dir.iterdir())]
    }
    assert after == before


def test_prepare_data_v2_runs_without_modeling_modules(tmp_path: Path):
    """Garante que o caminho v2 de prepare_data não importa modelagem nem CLI."""
    pga_path, psa_dir = build_v2_fixture(tmp_path)
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from data_preparation import prepare_data; "
                f"prepare_data(use_v2=True, pga_path={str(pga_path)!r}, psa_v2_dir={str(psa_dir)!r}, prep_config={{'run_split': False}}); "
                "assert 'modeling' not in sys.modules; "
                "assert 'tensorflow' not in sys.modules; "
                "assert 'run_tuning' not in sys.modules"
            ),
        ],
        check=True,
    )


def test_prepare_data_v2_defaults_to_v0005_without_picking_newer_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Seam 1: seleciona v0005 por padrão sem escolher versão mais recente."""
    pga_path, psa_v5 = build_v2_fixture(tmp_path, version="v0005")
    _, _ = build_v2_fixture(tmp_path, version="v9999")
    monkeypatch.setattr("config.RAW_EARTHQUAKES_PGA_PATH", str(pga_path))
    monkeypatch.setattr("config.DEFAULT_PSA_V2_DIR", str(psa_v5))

    result = prepare_data(use_v2=True, prep_config={"run_split": False})
    assert result.diagnostics["publication_version"] == "v0005"
    assert Path(result.diagnostics["psa_dir"]) == psa_v5


def test_prepare_data_v2_rejects_missing_artifact(tmp_path: Path):
    """Seam 1: falha se faltar qualquer um dos seis artefatos PSA."""
    pga_path, psa_dir = build_v2_fixture(tmp_path)
    (psa_dir / "psa_invalid_periods.csv").unlink()

    with pytest.raises(FileNotFoundError, match="psa_invalid_periods.csv"):
        prepare_data(use_v2=True, pga_path=str(pga_path), psa_v2_dir=str(psa_dir))


def test_prepare_data_v2_rejects_csv_and_manifest_hash_mismatch(tmp_path: Path):
    """Seam 1: detecta adulteração de CSV e de psa_manifest.json."""
    pga_path, psa_dir = build_v2_fixture(tmp_path)
    spectra_file = psa_dir / "psa_spectra.csv"
    spectra_file.write_text(spectra_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="psa_spectra.csv"):
        prepare_data(use_v2=True, pga_path=str(pga_path), psa_v2_dir=str(psa_dir))

    pga_path2, psa_dir2 = build_v2_fixture(tmp_path / "case2")
    manifest_file = psa_dir2 / "psa_manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest["accepted_records"] = 999
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="publication_counts|psa_manifest.json"):
        prepare_data(use_v2=True, pga_path=str(pga_path2), psa_v2_dir=str(psa_dir2))


def _resign_fixture(psa_dir: Path) -> None:
    """Atualiza hashes em manifest e execution_report após mutação estrutural controlada."""
    manifest = json.loads((psa_dir / "psa_manifest.json").read_text(encoding="utf-8"))
    report = json.loads((psa_dir / "execution_report.json").read_text(encoding="utf-8"))
    csv_hashes = {
        "records": _sha256_bytes((psa_dir / "psa_records.csv").read_bytes()),
        "series": _sha256_bytes((psa_dir / "psa_series.csv").read_bytes()),
        "matrix": _sha256_bytes((psa_dir / "psa_spectra.csv").read_bytes()),
        "invalid_periods": _sha256_bytes((psa_dir / "psa_invalid_periods.csv").read_bytes()),
    }
    report.pop("artifact_hashes", None)
    manifest.pop("artifact_hashes", None)
    all_hashes = {
        **csv_hashes,
        "execution_report": _canonical_json_hash(report),
        "manifest": _canonical_json_hash(manifest),
    }
    report["artifact_hashes"] = all_hashes
    manifest["artifact_hashes"] = all_hashes
    (psa_dir / "execution_report.json").write_text(json.dumps(report), encoding="utf-8")
    (psa_dir / "psa_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_prepare_data_v2_rejects_duplicate_matrix_header_and_bad_triad(tmp_path: Path):
    """Seam 1: rejeita cabeçalho duplicado na matriz e tríade de papéis inválida."""
    pga_path, psa_dir = build_v2_fixture(tmp_path / "dup_header")
    spectra_path = psa_dir / "psa_spectra.csv"
    lines = spectra_path.read_text(encoding="utf-8").splitlines()
    cols = lines[0].split(",")
    cols[-1] = cols[1]
    lines[0] = ",".join(cols)
    spectra_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    _resign_fixture(psa_dir)

    with pytest.raises(ValueError, match="Colunas duplicadas"):
        prepare_data(use_v2=True, pga_path=str(pga_path), psa_v2_dir=str(psa_dir))

    pga_path2, psa_dir2 = build_v2_fixture(tmp_path / "bad_triad")
    df_series = pd.read_csv(psa_dir2 / "psa_series.csv")
    df_series.loc[df_series.index[2], "component"] = "H1"
    df_series.to_csv(psa_dir2 / "psa_series.csv", index=False)
    _resign_fixture(psa_dir2)

    with pytest.raises(ValueError, match="tríade exata V, H1, H2"):
        prepare_data(use_v2=True, pga_path=str(pga_path2), psa_v2_dir=str(psa_dir2))


def test_prepare_data_v2_rejects_nan_mask_inconsistency_and_bad_reason(tmp_path: Path):
    """Seam 1: rejeita divergência entre NaN e máscara esparsa ou motivo não suportado."""
    pga_path, psa_dir = build_v2_fixture(
        tmp_path / "bad_mask",
        invalid_entries=[("EV1/STA1_01::V", 0, "temporal_resolution")],
    )
    # Remove entrada da máscara deixando NaN na matriz
    pd.DataFrame(columns=["series_id", "period_index", "reason_code"]).to_csv(
        psa_dir / "psa_invalid_periods.csv", index=False
    )
    _resign_fixture(psa_dir)

    with pytest.raises(ValueError, match="difere de células NaN"):
        prepare_data(use_v2=True, pga_path=str(pga_path), psa_v2_dir=str(psa_dir))

    pga_path2, psa_dir2 = build_v2_fixture(
        tmp_path / "bad_reason",
        invalid_entries=[("EV1/STA1_01::V", 0, "unsupported_reason")],
    )
    with pytest.raises(ValueError, match="reason_code não suportado"):
        prepare_data(use_v2=True, pga_path=str(pga_path2), psa_v2_dir=str(psa_dir2))


def _make_pga_row(
    record_id: str,
    seismic_id: str,
    station_key: str,
    file_name: str,
    *,
    gcmt_mw: float | None = 6.5,
    magnitude: float = 6.1,
    magnitude_type: str = "Mc",
    angle: float = 15.0,
    pga: float = 10.0,
    depth: float = 12.0,
    hypocentral: float = 51.4,
    epicentral: float = 50.0,
    soil_type: str = "ROCA",
) -> dict[str, Any]:
    return {
        "record_id": record_id,
        "seismic_id": seismic_id,
        "date": "2020-01-01",
        "time": "10:00:00",
        "magnitude": magnitude,
        "magnitude_type": magnitude_type,
        "gcmt_mw": gcmt_mw,
        "station_key": station_key,
        "file": file_name,
        "soil_type": soil_type,
        "peak_ground_acceleration": pga,
        "depth": depth,
        "latitude": 17.0,
        "longitude": -100.0,
        "station_latitude": 17.1,
        "station_longitude": -100.1,
        "source_off_shore": True,
        "calculated_epicentral_distance": epicentral,
        "calculated_hypocentral_distance": hypocentral,
        "calculated_incidence_angle": angle,
    }


def test_prepare_data_v2_preserves_distinct_files_same_station_and_event(tmp_path: Path):
    """Seam 2: arquivos distintos da mesma estação e Evento permanecem distintos."""
    rows = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", pga=11.0),
        _make_pga_row("EV1/STA1_02", "EV1", "STA1", "STA1_02", pga=14.0),
    ]
    pga_path, psa_dir = build_v2_fixture(tmp_path, pga_rows=rows)

    result = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={"run_split": False},
    )

    assert list(result.eligible_df["record_id"]) == ["EV1/STA1_01", "EV1/STA1_02"]
    assert result.diagnostics["counts"]["eligible_records"] == 2
    assert result.diagnostics["counts"]["eligible_events"] == 1
    assert result.diagnostics["counts"]["eligible_stations"] == 1


def test_prepare_data_v2_rejects_missing_psa_record_and_identity_conflict(tmp_path: Path):
    """Seam 2: falha se faltar record_id no PSA ou houver conflito de metadados."""
    pga_path, psa_dir = build_v2_fixture(tmp_path / "missing_rec")
    df_pga = pd.read_csv(pga_path)
    extra_row = df_pga.iloc[[0]].copy()
    extra_row["record_id"] = "EV1/MISSING_01"
    pd.concat([df_pga, extra_row], ignore_index=True).to_csv(pga_path, index=False)

    with pytest.raises(ValueError, match="ausentes em psa_records.csv"):
        prepare_data(use_v2=True, pga_path=str(pga_path), psa_v2_dir=str(psa_dir))

    pga_path2, psa_dir2 = build_v2_fixture(tmp_path / "conflict")
    df_pga2 = pd.read_csv(pga_path2)
    df_pga2.loc[0, "station_key"] = "OTHER_STA"
    df_pga2.to_csv(pga_path2, index=False)

    with pytest.raises(ValueError, match="Conflito de identidade.*station_key"):
        prepare_data(use_v2=True, pga_path=str(pga_path2), psa_v2_dir=str(psa_dir2))


def test_prepare_data_v2_mw_coherence_and_original_magnitude_preserved(tmp_path: Path):
    """Seam 2: evento todo sem Mw é excluído; mistura ou conflito falha; originais intactos."""
    rows_ok = [
        _make_pga_row(
            "EV_OK/STA1_01",
            "EV_OK",
            "STA1",
            "STA1_01",
            gcmt_mw=7.3,
            magnitude=6.0,
            magnitude_type="Mc",
        ),
        _make_pga_row("EV_NO_MW/STA1_01", "EV_NO_MW", "STA1", "STA1_01", gcmt_mw=None),
    ]
    pga_path, psa_dir = build_v2_fixture(tmp_path / "ok", pga_rows=rows_ok)
    result = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={"run_split": False},
    )

    assert list(result.eligible_df["record_id"]) == ["EV_OK/STA1_01"]
    assert float(result.eligible_df.loc[0, "magnitude"]) == 6.0
    assert result.eligible_df.loc[0, "magnitude_type"] == "Mc"
    assert int(result.eligible_df.loc[0, "magnitude_cat"]) == 4  # gcmt_mw=7.3 > 7.2
    assert list(result.exclusions_df["record_id"]) == ["EV_NO_MW/STA1_01"]

    # Mistura de Mw finita e ausente no mesmo Evento
    rows_mixed = [
        _make_pga_row("EV_MIX/STA1_01", "EV_MIX", "STA1", "STA1_01", gcmt_mw=6.5),
        _make_pga_row("EV_MIX/STA2_01", "EV_MIX", "STA2", "STA2_01", gcmt_mw=None),
    ]
    pga_mix, psa_mix = build_v2_fixture(tmp_path / "mixed", pga_rows=rows_mixed)
    with pytest.raises(ValueError, match="EV_MIX.*mistura gcmt_mw"):
        prepare_data(use_v2=True, pga_path=str(pga_mix), psa_v2_dir=str(psa_mix))

    # Valores finitos conflitantes no mesmo Evento
    rows_conf = [
        _make_pga_row("EV_CONF/STA1_01", "EV_CONF", "STA1", "STA1_01", gcmt_mw=6.5),
        _make_pga_row("EV_CONF/STA2_01", "EV_CONF", "STA2", "STA2_01", gcmt_mw=6.7),
    ]
    pga_conf, psa_conf = build_v2_fixture(tmp_path / "conflict_mw", pga_rows=rows_conf)
    with pytest.raises(ValueError, match="EV_CONF.*conflitantes"):
        prepare_data(use_v2=True, pga_path=str(pga_conf), psa_v2_dir=str(psa_conf))


def test_prepare_data_v2_deduplicates_multi_reason_exclusions_and_fails_on_empty(
    tmp_path: Path,
):
    """Seam 3: múltiplos motivos no mesmo Registro não duplicam contagem; amostra vazia falha."""
    rows = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", gcmt_mw=6.4),
        _make_pga_row(
            "EV2/STA2_01",
            "EV2",
            "STA2",
            "STA2_01",
            gcmt_mw=None,
            depth=float("nan"),
            hypocentral=0.0,
            pga=-2.0,
        ),
    ]
    pga_path, psa_dir = build_v2_fixture(tmp_path / "multi", pga_rows=rows)

    result = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={"run_split": False},
    )

    assert result.diagnostics["counts"]["catalog_records"] == 2
    assert result.diagnostics["counts"]["records_with_mw"] == 1
    assert result.diagnostics["counts"]["eligible_records"] == 1
    assert result.diagnostics["counts"]["excluded_records"] == 1
    assert len(result.exclusions_df) == 1
    reasons = set(result.exclusions_df.loc[0, "reasons"])
    assert {
        "missing_or_nonfinite_gcmt_mw",
        "nonfinite_required_feature",
        "nonpositive_hypocentral_distance",
        "nonfinite_or_nonpositive_pga",
    }.issubset(reasons)
    assert "nonpositive_depth" not in reasons
    assert "nonpositive_incidence_angle" not in reasons

    rows_empty = [
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", gcmt_mw=None),
    ]
    pga_empty, psa_empty = build_v2_fixture(tmp_path / "empty", pga_rows=rows_empty)
    with pytest.raises(ValueError, match="Nenhum registro permaneceu elegível"):
        prepare_data(use_v2=True, pga_path=str(pga_empty), psa_v2_dir=str(psa_empty))


def test_prepare_data_v2_snapshot_counts_and_hash_preservation():
    """Seam 3: confirma sequência 1687 -> 1650 -> 1647 (72 eventos, 149 estações) no snapshot."""
    pga_path = Path("earthquakes_pga.csv")
    psa_dir = Path("publicacoes_psa/v0005")
    before = {
        p.name: _sha256_bytes(p.read_bytes())
        for p in [pga_path, *sorted(psa_dir.iterdir())]
    }

    result = prepare_data(use_v2=True)
    counts = result.diagnostics["counts"]

    assert result.diagnostics["publication_version"] == "v0005"
    assert counts["catalog_records"] == 1687
    assert counts["records_with_mw"] == 1650
    assert counts["eligible_records"] == 1647
    assert counts["eligible_events"] == 72
    assert counts["eligible_stations"] == 149
    assert counts["excluded_records"] == 40
    assert len(result.exclusions_df) == 40

    after = {
        p.name: _sha256_bytes(p.read_bytes())
        for p in [pga_path, *sorted(psa_dir.iterdir())]
    }
    assert after == before


def test_v2_feature_and_eligibility_config_contract():
    """Slice 1: constantes v2 em config definem features GMPE, LOF acoplado e requisitos enxutos."""
    import config

    assert config.V2_MODEL_NUM_FEATURES == [
        "gcmt_mw",
        "log_hypocentral_distance",
        "calculated_hypocentral_distance",
        "log_depth",
        "source_off_shore",
    ]
    assert config.V2_OUTLIER_FEATURES == [
        "gcmt_mw",
        "log_hypocentral_distance",
        "calculated_hypocentral_distance",
        "log_depth",
        "source_off_shore",
        "peak_ground_acceleration",
    ]
    assert config.V2_REQUIRED_RAW_FEATURES == [
        "depth",
        "calculated_hypocentral_distance",
        "source_off_shore",
    ]


def test_prepare_data_v2_gmpe_features_and_lean_eligibility(tmp_path: Path):
    """Slice 2: gera log_hypocentral_distance/log_depth, rejeita <=0 finito e dispensa epicentral/ângulo."""
    row_ok = _make_pga_row(
        "EV1/STA1_01",
        "EV1",
        "STA1",
        "STA1_01",
        gcmt_mw=6.5,
        depth=12.5,
        hypocentral=64.0,
        epicentral=62.0,
        angle=25.0,
    )
    row_zero_depth = _make_pga_row(
        "EV1/STA2_01",
        "EV1",
        "STA2",
        "STA2_01",
        gcmt_mw=6.5,
        depth=0.0,
        hypocentral=50.0,
    )
    row_neg_hyp = _make_pga_row(
        "EV1/STA3_01",
        "EV1",
        "STA3",
        "STA3_01",
        gcmt_mw=6.5,
        depth=10.0,
        hypocentral=-5.0,
    )
    row_nan_hyp = _make_pga_row(
        "EV1/STA4_01",
        "EV1",
        "STA4",
        "STA4_01",
        gcmt_mw=6.5,
        depth=10.0,
        hypocentral=float("nan"),
    )

    pga_path, psa_dir = build_v2_fixture(
        tmp_path / "with_optional_cols",
        pga_rows=[row_ok, row_zero_depth, row_neg_hyp, row_nan_hyp],
    )
    res = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={"run_split": False},
    )

    assert list(res.eligible_df["record_id"]) == ["EV1/STA1_01"]
    assert np.isclose(res.eligible_df.loc[0, "log_hypocentral_distance"], np.log(64.0))
    assert np.isclose(res.eligible_df.loc[0, "log_depth"], np.log(12.5))
    assert "log_incidence_angle" not in res.eligible_df.columns
    assert "calculated_epicentral_distance_cat" not in res.eligible_df.columns
    # Colunas opcionais presentes no catálogo de entrada são preservadas
    assert "calculated_epicentral_distance" in res.eligible_df.columns
    assert "calculated_incidence_angle" in res.eligible_df.columns

    excl_by_id = res.exclusions_df.set_index("record_id")["reasons"].to_dict()
    assert excl_by_id["EV1/STA2_01"] == ("nonpositive_depth",)
    assert excl_by_id["EV1/STA3_01"] == ("nonpositive_hypocentral_distance",)
    assert excl_by_id["EV1/STA4_01"] == ("nonfinite_required_feature",)

    # Catálogo sem calculated_epicentral_distance nem calculated_incidence_angle deve funcionar
    lean_row = {
        k: v
        for k, v in row_ok.items()
        if k not in {"calculated_epicentral_distance", "calculated_incidence_angle"}
    }
    pga_lean, psa_lean = build_v2_fixture(tmp_path / "lean_cols", pga_rows=[lean_row])
    res_lean = prepare_data(
        use_v2=True,
        pga_path=str(pga_lean),
        psa_v2_dir=str(psa_lean),
        prep_config={"run_split": False},
    )
    assert len(res_lean.eligible_df) == 1
    assert np.isclose(res_lean.eligible_df.loc[0, "log_hypocentral_distance"], np.log(64.0))
    assert np.isclose(res_lean.eligible_df.loc[0, "log_depth"], np.log(12.5))
    assert "log_incidence_angle" not in res_lean.eligible_df.columns
    assert "calculated_epicentral_distance_cat" not in res_lean.eligible_df.columns


def test_prepare_data_v2_lof_removes_synthetic_outlier_in_new_space_only_from_train(
    tmp_path: Path,
):
    """Slice 3: LOF atua só em train_df no novo V2_OUTLIER_FEATURES, preservando pré-LOF, teste e clusters."""
    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []

    # 8 eventos cobrindo os 4 estratos (S0..S3) com extremos no treino;
    # S0_MIN recebe 1000 registros normais + 1 outlier extremo em log_depth/log_hypocentral_distance.
    event_specs = [
        ("S0_MIN", 5.5, 1000),
        ("S0_B", 6.0, 2),
        ("S1_A", 6.2, 4),
        ("S1_B", 6.4, 2),
        ("S2_A", 6.8, 4),
        ("S2_B", 7.0, 2),
        ("S3_A", 7.4, 2),
        ("S3_MAX", 8.2, 4),
    ]
    for ev_id, mw, n_recs in event_specs:
        for i in range(n_recs):
            rows.append(
                _make_pga_row(
                    f"{ev_id}/STA1_{i:04d}",
                    ev_id,
                    "STA1",
                    f"STA1_{i:04d}",
                    gcmt_mw=mw,
                    depth=float(15.0 + rng.normal(0.0, 0.5)),
                    hypocentral=float(60.0 + rng.normal(0.0, 1.0)),
                    pga=float(10.0 + rng.normal(0.0, 0.5)),
                )
            )

    outlier_id = "S0_MIN/STA1_OUTLIER"
    rows.append(
        _make_pga_row(
            outlier_id,
            "S0_MIN",
            "STA1",
            "STA1_OUTLIER",
            gcmt_mw=5.5,
            depth=0.05,
            hypocentral=5000.0,
            pga=500.0,
        )
    )

    pga_path, psa_dir = build_v2_fixture(tmp_path / "lof_new_space", pga_rows=rows)
    res = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={
            "representations": ["spectral_means"],
            "k_values": {"spectral_means": 1},
            "use_lof": True,
        },
    )

    assert res.train_pre_lof_df is not None
    assert res.train_df is not None
    assert res.test_df is not None
    assert res.split_info is not None

    assert outlier_id in set(res.train_pre_lof_df["record_id"])
    assert outlier_id not in set(res.train_df["record_id"])
    assert len(res.train_df) < len(res.train_pre_lof_df)
    assert res.split_info["protocol_id"] == "known_stations_mw_stratified_v3"
    assert res.diagnostics["clustering"]["history_scope"] == "train_pre_lof"
    assert res.diagnostics["clustering"]["history_records_count"] == len(res.train_pre_lof_df)


def _make_controlled_outlier_rows() -> tuple[list[dict[str, Any]], str]:
    rng = np.random.default_rng(42)
    rows: list[dict[str, Any]] = []
    event_specs = [
        ("S0_MIN", 5.5, 1000),
        ("S0_B", 6.0, 2),
        ("S1_A", 6.2, 4),
        ("S1_B", 6.4, 2),
        ("S2_A", 6.8, 4),
        ("S2_B", 7.0, 2),
        ("S3_A", 7.4, 2),
        ("S3_MAX", 8.2, 4),
    ]
    for ev_id, mw, n_recs in event_specs:
        for i in range(n_recs):
            rows.append(
                _make_pga_row(
                    f"{ev_id}/STA1_{i:04d}",
                    ev_id,
                    "STA1",
                    f"STA1_{i:04d}",
                    gcmt_mw=mw,
                    depth=float(15.0 + rng.normal(0.0, 0.5)),
                    hypocentral=float(60.0 + rng.normal(0.0, 1.0)),
                    pga=float(10.0 + rng.normal(0.0, 0.5)),
                )
            )
    outlier_id = "S0_MIN/STA1_OUTLIER"
    rows.append(
        _make_pga_row(
            outlier_id,
            "S0_MIN",
            "STA1",
            "STA1_OUTLIER",
            gcmt_mw=5.5,
            depth=0.05,
            hypocentral=5000.0,
            pga=500.0,
        )
    )
    return rows, outlier_id


def test_use_lof_global_default_and_strict_boolean_validation(tmp_path: Path):
    """Valida USE_LOF_OUTLIER_REMOVAL padrão e rejeição estrita de use_lof não-booleano antes de I/O."""
    import config

    assert config.USE_LOF_OUTLIER_REMOVAL is False
    assert isinstance(config.USE_LOF_OUTLIER_REMOVAL, bool)

    missing_pga = str(tmp_path / "missing_pga.csv")
    missing_psa = str(tmp_path / "missing_psa_dir")

    for invalid_value in ("false", "true", 0, 1, None, [], {}):
        for run_split in (True, False):
            with pytest.raises(ValueError, match="use_lof"):
                prepare_data(
                    use_v2=True,
                    pga_path=missing_pga,
                    psa_v2_dir=missing_psa,
                    prep_config={"run_split": run_split, "use_lof": invalid_value},
                )


def test_use_lof_false_preserves_train_records_profiles_clusters_and_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Com use_lof=False, treino preserva todos os registros pré-LOF e perfis/clusters permanecem invariantes."""
    import config
    from psa_v2 import format_preparation_summary

    rows, outlier_id = _make_controlled_outlier_rows()
    pga_path, psa_dir = build_v2_fixture(tmp_path / "lof_toggle", pga_rows=rows)
    base_cfg = {
        "representations": ["spectral_means"],
        "k_values": {"spectral_means": 1},
        "lof_n_neighbors": 200,
    }

    res_on = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={**base_cfg, "use_lof": True},
    )
    res_off = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={**base_cfg, "use_lof": False},
    )

    assert res_on.diagnostics["config"]["use_lof"] is True
    assert res_on.diagnostics["config"]["lof_n_neighbors"] == 200
    assert res_off.diagnostics["config"]["use_lof"] is False
    assert res_off.diagnostics["config"]["lof_n_neighbors"] == 200

    assert res_off.train_pre_lof_df is not None
    assert res_off.train_df is not None
    assert res_off.test_df is not None
    assert outlier_id in set(res_off.train_df["record_id"])
    assert res_off.train_df["record_id"].tolist() == res_off.train_pre_lof_df["record_id"].tolist()
    assert list(res_off.train_df.index) == list(range(len(res_off.train_df)))
    assert "clusters_spectral_means" in res_off.train_df.columns
    assert res_off.diagnostics["counts"]["lof_removed_records"] == 0
    assert (
        res_off.diagnostics["counts"]["train_post_lof_records"]
        == res_off.diagnostics["counts"]["train_pre_lof_records"]
    )
    for stratum_id, stratum_data in res_off.split_info["strata"].items():
        post_stratum = res_off.diagnostics["counts"]["train_post_lof_by_stratum"][stratum_id]
        pre_stratum = stratum_data["train_pre_lof"]
        assert post_stratum["records"] == pre_stratum["records"]
        assert post_stratum["events"] == pre_stratum["events"]

    # Invariância de train_pre_lof_df, test_df, profiles, support_counts e cluster_maps
    pd.testing.assert_frame_equal(res_off.train_pre_lof_df, res_on.train_pre_lof_df)
    pd.testing.assert_frame_equal(res_off.test_df, res_on.test_df)
    pd.testing.assert_frame_equal(res_off.support_counts, res_on.support_counts)
    assert res_off.cluster_maps == res_on.cluster_maps
    for rep in res_on.profiles:
        pd.testing.assert_frame_equal(res_off.profiles[rep], res_on.profiles[rep])
    assert len(res_off.train_df) > len(res_on.train_df)

    # Herança de config.USE_LOF_OUTLIER_REMOVAL quando omitido em prep_config (padrão False e override True)
    res_inherited_default = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=base_cfg,
    )
    assert res_inherited_default.diagnostics["config"]["use_lof"] is False
    assert res_inherited_default.diagnostics["counts"]["lof_removed_records"] == 0

    monkeypatch.setattr(config, "USE_LOF_OUTLIER_REMOVAL", True)
    res_inherited_true = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=base_cfg,
    )
    assert res_inherited_true.diagnostics["config"]["use_lof"] is True
    assert res_inherited_true.diagnostics["counts"]["lof_removed_records"] > 0

    # Resumo com use_lof=False e run_split=True
    summary_off = format_preparation_summary(res_off)
    assert "LOF: desativado" in summary_off
    assert "Removidos LOF: 0 (LOF desativado)" in summary_off
    assert "pré-LOF" not in summary_off
    assert "pós-LOF" not in summary_off
    assert "Pré-LOF" not in summary_off
    assert "Pós-LOF" not in summary_off

    # Resumo com use_lof=False e run_split=False
    res_off_nosplit = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={"run_split": False, "use_lof": False},
    )
    summary_off_nosplit = format_preparation_summary(res_off_nosplit)
    assert "LOF: desativado" in summary_off_nosplit

    # Resumo com use_lof=True preserva formato atual
    summary_on = format_preparation_summary(res_on)
    assert "LOF: desativado" not in summary_on
    assert "Treino pré-LOF:" in summary_on
    assert "Treino pós-LOF:" in summary_on
    assert "Pré-LOF" in summary_on
    assert "Pós-LOF" in summary_on
