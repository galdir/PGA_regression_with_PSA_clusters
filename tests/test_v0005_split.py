"""Testes públicos do split por Evento com cobertura de estações conhecidas (v0005)."""

from __future__ import annotations

from pathlib import Path

import pytest

from data_preparation import prepare_data
from test_v0005_preparation import _make_pga_row, build_v2_fixture


def test_split_seam1_primary_optimum_single_station_and_invariants(tmp_path: Path):
    """Seam 1: ótimo primário exato, Evento com estação única no treino e invariantes."""
    rows = [
        # EV1: 4 registros em STA1, STA2
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", pga=10.0),
        _make_pga_row("EV1/STA1_02", "EV1", "STA1", "STA1_02", pga=11.0),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", pga=12.0),
        _make_pga_row("EV1/STA2_02", "EV1", "STA2", "STA2_02", pga=13.0),
        # EV2: 3 registros incluindo STA3 (única ocorrência -> obrigatório no treino)
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", pga=14.0),
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", pga=15.0),
        _make_pga_row("EV2/STA3_01", "EV2", "STA3", "STA3_01", pga=16.0),
        # EV3: 2 registros em STA1, STA2 (ótimo exato para 20% de 10 = 2.0)
        _make_pga_row("EV3/STA1_01", "EV3", "STA1", "STA1_01", pga=17.0),
        _make_pga_row("EV3/STA2_01", "EV3", "STA2", "STA2_01", pga=18.0),
        # EV4: 1 registro em STA1
        _make_pga_row("EV4/STA1_01", "EV4", "STA1", "STA1_01", pga=19.0),
    ]
    pga_path, psa_dir = build_v2_fixture(tmp_path, pga_rows=rows)

    result = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={"test_event_count": 1, "target_test_ratio": 0.2},
    )

    assert result.split_info is not None
    assert result.train_pre_lof_df is not None
    assert result.train_df is not None
    assert result.test_df is not None

    split_info = result.split_info
    assert split_info["test_event_ids"] == ["EV3"]
    assert split_info["train_event_ids"] == ["EV1", "EV2", "EV4"]
    assert set(split_info["test_stations"]).issubset(set(split_info["train_stations"]))
    assert "STA3" in split_info["train_stations"]
    assert "STA3" not in split_info["test_stations"]

    train_rids = set(split_info["train_record_ids"])
    test_rids = set(split_info["test_record_ids"])
    eligible_rids = set(result.eligible_df["record_id"])
    assert train_rids.isdisjoint(test_rids)
    assert train_rids | test_rids == eligible_rids

    assert split_info["primary_optimum"] == pytest.approx(0.0)
    assert split_info["achieved_test_ratio"] == pytest.approx(0.2)
    assert split_info["counts"]["train_events"] == 3
    assert split_info["counts"]["test_events"] == 1
    assert split_info["counts"]["train_records"] == 8
    assert split_info["counts"]["test_records"] == 2
    assert split_info["invariants"]["all_passed"] is True

    # LOF não refaz o split nem modifica o teste ou o histórico pré-LOF
    assert set(result.train_pre_lof_df["record_id"]) == train_rids
    assert set(result.test_df["record_id"]) == test_rids
    assert set(result.train_df["record_id"]).issubset(train_rids)


def test_split_seam2_tie_breaking_row_order_and_feature_invariance(tmp_path: Path):
    """Seam 2: desempate PCG64 + preferência por treino, invariância de ordem e features."""
    rows = []
    for ev_idx, ev_id in enumerate(["EV_A", "EV_B", "EV_C", "EV_D"]):
        rows.append(
            _make_pga_row(f"{ev_id}/STA1_01", ev_id, "STA1", "STA1_01", pga=10.0 + ev_idx)
        )
        rows.append(
            _make_pga_row(f"{ev_id}/STA2_01", ev_id, "STA2", "STA2_01", pga=20.0 + ev_idx)
        )

    pga_path, psa_dir = build_v2_fixture(tmp_path / "base", pga_rows=rows)
    cfg = {"test_event_count": 2, "target_test_ratio": 0.5}

    res_base = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        random_state=42,
        prep_config=cfg,
    )
    assert res_base.split_info is not None
    # PCG64(42).permutation(4) == [3, 2, 1, 0] -> EV_D, EV_C preferidos no treino
    assert res_base.split_info["train_event_ids"] == ["EV_C", "EV_D"]
    assert res_base.split_info["test_event_ids"] == ["EV_A", "EV_B"]
    assert res_base.split_info["primary_optimum"] == pytest.approx(0.0)

    # Reordenar linhas do catálogo e alterar PGA/features preservando elegibilidade
    shuffled_rows = list(reversed(rows))
    modified_rows = [
        {
            **row,
            "peak_ground_acceleration": float(row["peak_ground_acceleration"]) * 3.5,
            "depth": float(row["depth"]) + 12.0,
            "gcmt_mw": 7.1,
        }
        for row in shuffled_rows
    ]
    pga_mod, psa_mod = build_v2_fixture(tmp_path / "mod", pga_rows=modified_rows)
    res_mod = prepare_data(
        use_v2=True,
        pga_path=str(pga_mod),
        psa_v2_dir=str(psa_mod),
        random_state=42,
        prep_config=cfg,
    )
    assert res_mod.split_info is not None
    assert res_mod.split_info["train_event_ids"] == res_base.split_info["train_event_ids"]
    assert res_mod.split_info["test_event_ids"] == res_base.split_info["test_event_ids"]
    assert res_mod.split_info["train_record_ids"] == res_base.split_info["train_record_ids"]
    assert res_mod.split_info["test_record_ids"] == res_base.split_info["test_record_ids"]


def test_split_seam3_infeasible_invalid_config_and_solver_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Seam 3: inviabilidade, configuração inválida e falha/indisponibilidade do solver."""
    # 1. Inviável por cobertura de estações únicas (EV1 só STA1, EV2 só STA2)
    rows_infeasible = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01"),
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01"),
    ]
    pga_inf, psa_inf = build_v2_fixture(tmp_path / "infeasible", pga_rows=rows_infeasible)
    with pytest.raises(ValueError, match="Split inviável"):
        prepare_data(
            use_v2=True,
            pga_path=str(pga_inf),
            psa_v2_dir=str(psa_inf),
            prep_config={"test_event_count": 1, "target_test_ratio": 0.5},
        )

    # 2. Inviável por test_event_count >= total de Eventos
    rows_shared = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01"),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01"),
    ]
    pga_ok, psa_ok = build_v2_fixture(tmp_path / "shared", pga_rows=rows_shared)
    with pytest.raises(ValueError, match="Split inviável"):
        prepare_data(
            use_v2=True,
            pga_path=str(pga_ok),
            psa_v2_dir=str(psa_ok),
            prep_config={"test_event_count": 2},
        )

    # 3. Parâmetros inválidos e IDs inválidos
    for bad_cfg in (
        {"test_event_count": 0},
        {"test_event_count": True},
        {"test_event_count": 1, "target_test_ratio": 1.0},
        {"test_event_count": 1, "target_test_ratio": float("nan")},
        {"test_event_count": 1, "random_state": True},
    ):
        with pytest.raises(ValueError):
            prepare_data(
                use_v2=True,
                pga_path=str(pga_ok),
                psa_v2_dir=str(psa_ok),
                prep_config=bad_cfg,
            )

    rows_bad_id = [
        _make_pga_row("EV1/STA1_01", "", "STA1", "STA1_01"),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01"),
    ]
    pga_bad_id, psa_bad_id = build_v2_fixture(tmp_path / "bad_id", pga_rows=rows_bad_id)
    with pytest.raises(ValueError, match="seismic_id"):
        prepare_data(
            use_v2=True,
            pga_path=str(pga_bad_id),
            psa_v2_dir=str(psa_bad_id),
            prep_config={"test_event_count": 1},
        )

    # 4. Solver indisponível
    monkeypatch.setattr("known_station_split.milp", None)
    with pytest.raises(RuntimeError, match="Solver MILP indisponível"):
        prepare_data(
            use_v2=True,
            pga_path=str(pga_ok),
            psa_v2_dir=str(psa_ok),
            prep_config={"test_event_count": 1},
        )

    # 5. Solver sem comprovação de ótimo global (apenas solução viável/limite)
    from types import SimpleNamespace
    import numpy as np

    monkeypatch.setattr(
        "known_station_split.milp",
        lambda *args, **kwargs: SimpleNamespace(
            status=1,
            success=False,
            x=np.array([0.0, 1.0, 0.3]),
            message="Iteration or time limit reached",
        ),
    )
    with pytest.raises(RuntimeError, match="não comprovou o ótimo global"):
        prepare_data(
            use_v2=True,
            pga_path=str(pga_ok),
            psa_v2_dir=str(psa_ok),
            prep_config={"test_event_count": 1},
        )


def test_split_seam4_snapshot_v0005_counts_invariants_and_reproducibility():
    """Seam 4: snapshot v0005 atinge 329/1318 Registros (13/59 Eventos) com reprodutibilidade."""
    from test_v0005_preparation import _sha256_bytes

    pga_path = Path("earthquakes_pga.csv")
    psa_dir = Path("publicacoes_psa/v0005")
    before = {
        p.name: _sha256_bytes(p.read_bytes())
        for p in [pga_path, *sorted(psa_dir.iterdir())]
    }

    res1 = prepare_data(use_v2=True)
    res2 = prepare_data(use_v2=True)

    assert res1.split_info is not None
    assert res2.split_info is not None
    assert res1.train_pre_lof_df is not None
    assert res1.train_df is not None
    assert res1.test_df is not None

    counts = res1.split_info["counts"]
    assert counts["test_events"] == 13
    assert counts["train_events"] == 59
    assert counts["test_records"] == 329
    assert counts["train_records"] == 1318
    assert len(res1.train_pre_lof_df) == 1318
    assert len(res1.test_df) == 329
    assert res1.split_info["invariants"]["all_passed"] is True
    assert set(res1.test_df["station_key"]).issubset(
        set(res1.train_pre_lof_df["station_key"])
    )

    # Reprodutibilidade determinística sem fixar IDs exemplares do levantamento
    assert res1.split_info["train_event_ids"] == res2.split_info["train_event_ids"]
    assert res1.split_info["test_event_ids"] == res2.split_info["test_event_ids"]
    assert res1.split_info["train_record_ids"] == res2.split_info["train_record_ids"]
    assert res1.split_info["test_record_ids"] == res2.split_info["test_record_ids"]

    after = {
        p.name: _sha256_bytes(p.read_bytes())
        for p in [pga_path, *sorted(psa_dir.iterdir())]
    }
    assert after == before



