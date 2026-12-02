"""Testes públicos do split estratificado por Mw GCMT em estações conhecidas (v0005)."""

from __future__ import annotations

from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from data_preparation import prepare_data
from test_v0005_preparation import _make_pga_row, build_v2_fixture


def _assign_stratum_oracle(mw: float) -> str:
    if mw <= 6.08:
        return "mw_le_6_08"
    if mw <= 6.5:
        return "mw_6_08_to_6_5"
    if mw <= 7.2:
        return "mw_6_5_to_7_2"
    return "mw_gt_7_2"


STRATA_ORDER = (
    "mw_le_6_08",
    "mw_6_08_to_6_5",
    "mw_6_5_to_7_2",
    "mw_gt_7_2",
)


def _enumerate_lexicographic_optima(
    rows: list[dict[str, Any]],
    *,
    q: Fraction,
    random_state: int = 42,
) -> tuple[tuple[Fraction, ...], list[str], list[str]]:
    """Oráculo independente por enumeração exaustiva em aritmética racional."""
    events = sorted({str(r["seismic_id"]) for r in rows})
    event_mw = {str(r["seismic_id"]): float(r["gcmt_mw"]) for r in rows}
    event_stratum = {ev: _assign_stratum_oracle(event_mw[ev]) for ev in events}
    event_rec_count = {
        ev: sum(1 for r in rows if str(r["seismic_id"]) == ev) for ev in events
    }
    stations = sorted({str(r["station_key"]) for r in rows})
    station_events = {
        sta: {str(r["seismic_id"]) for r in rows if str(r["station_key"]) == sta}
        for sta in stations
    }

    r_s_tot = {
        s: sum(event_rec_count[ev] for ev in events if event_stratum[ev] == s)
        for s in STRATA_ORDER
    }
    e_s_tot = {
        s: sum(1 for ev in events if event_stratum[ev] == s) for s in STRATA_ORDER
    }
    r_tot = sum(r_s_tot.values())
    e_tot = sum(e_s_tot.values())

    min_mw = min(event_mw.values())
    max_mw = max(event_mw.values())
    min_events = [ev for ev in events if event_mw[ev] == min_mw]
    max_events = [ev for ev in events if event_mw[ev] == max_mw]

    feasible: list[tuple[tuple[Fraction, ...], dict[str, int]]] = []
    for bits in product((0, 1), repeat=len(events)):
        assign = dict(zip(events, bits))
        # Restrição de cobertura de estações conhecidas
        if any(all(assign[ev] == 1 for ev in evs) for evs in station_events.values()):
            continue
        # Restrição de ao menos 1 Evento por estrato em treino e teste
        e_s_test = {
            s: sum(assign[ev] for ev in events if event_stratum[ev] == s)
            for s in STRATA_ORDER
        }
        if any(e_s_test[s] == 0 or e_s_test[s] == e_s_tot[s] for s in STRATA_ORDER):
            continue
        # Restrição v3: ao menos 1 Evento de M_min e 1 de M_max no treino (assign == 0)
        if not any(assign[ev] == 0 for ev in min_events) or not any(
            assign[ev] == 0 for ev in max_events
        ):
            continue

        r_s_test = {
            s: sum(
                event_rec_count[ev] * assign[ev]
                for ev in events
                if event_stratum[ev] == s
            )
            for s in STRATA_ORDER
        }
        r_devs = [abs(Fraction(r_s_test[s], r_s_tot[s]) - q) for s in STRATA_ORDER]
        e_devs = [abs(Fraction(e_s_test[s], e_s_tot[s]) - q) for s in STRATA_ORDER]
        vec = (
            max(r_devs),
            sum(r_devs),
            abs(Fraction(sum(r_s_test.values()), r_tot) - q),
            max(e_devs),
            sum(e_devs),
            abs(Fraction(sum(e_s_test.values()), e_tot) - q),
        )
        feasible.append((vec, assign))

    assert feasible, "Caso de teste precisa ter ao menos uma partição viável."
    best_vec = min(vec for vec, _ in feasible)
    opt_pool = [assign for vec, assign in feasible if vec == best_vec]

    # Desempate independente seguindo a especificação
    rng = np.random.Generator(np.random.PCG64(random_state))
    perm = rng.permutation(len(events)).tolist()
    for idx in perm:
        ev = events[idx]
        with_train = [a for a in opt_pool if a[ev] == 0]
        if with_train:
            opt_pool = with_train
    assert len(opt_pool) == 1
    chosen = opt_pool[0]
    train_evs = sorted(ev for ev, v in chosen.items() if v == 0)
    test_evs = sorted(ev for ev, v in chosen.items() if v == 1)
    return best_vec, train_evs, test_evs


def test_stratified_split_boundaries_protocol_metadata_and_oracle(tmp_path: Path):
    """Slice 1: 4 estratos com limites exatos, protocolo versionado e ótimo certificado."""
    # Eventos cobrindo exatamente os limites (6.08, 6.5, 7.2) e valores adjacentes.
    # EV1 (6.08) e EV2 (6.07): estrato <= 6.08
    # EV3 (6.0801) e EV4 (6.5): estrato 6.08 < Mw <= 6.5
    # EV5 (6.5001) e EV6 (7.2): estrato 6.5 < Mw <= 7.2
    # EV7 (7.2001) e EV8 (7.8): estrato > 7.2
    # Inclui arquivos distintos na mesma estação/Evento (EV1/STA1_01 e EV1/STA1_02),
    # estação exclusiva de treino (STA_TRAIN_ONLY em EV2) e Evento forçado ao treino.
    rows = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", gcmt_mw=6.08, pga=10.0),
        _make_pga_row("EV1/STA1_02", "EV1", "STA1", "STA1_02", gcmt_mw=6.08, pga=11.0),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", gcmt_mw=6.07, pga=12.0),
        _make_pga_row("EV2/STA_TRAIN_ONLY_01", "EV2", "STA_TRAIN_ONLY", "STA_TRAIN_ONLY_01", gcmt_mw=6.07, pga=13.0),
        _make_pga_row("EV3/STA1_01", "EV3", "STA1", "STA1_01", gcmt_mw=6.0801, pga=14.0),
        _make_pga_row("EV4/STA2_01", "EV4", "STA2", "STA2_01", gcmt_mw=6.5, pga=15.0),
        _make_pga_row("EV5/STA1_01", "EV5", "STA1", "STA1_01", gcmt_mw=6.5001, pga=16.0),
        _make_pga_row("EV6/STA2_01", "EV6", "STA2", "STA2_01", gcmt_mw=7.2, pga=17.0),
        _make_pga_row("EV7/STA1_01", "EV7", "STA1", "STA1_01", gcmt_mw=7.2001, pga=18.0),
        _make_pga_row("EV8/STA2_01", "EV8", "STA2", "STA2_01", gcmt_mw=7.8, pga=19.0),
    ]
    pga_path, psa_dir = build_v2_fixture(tmp_path, pga_rows=rows)

    expected_vec, expected_train, expected_test = _enumerate_lexicographic_optima(
        rows, q=Fraction(1, 5), random_state=42
    )

    result = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
    )

    assert result.split_info is not None
    assert result.train_pre_lof_df is not None
    assert result.train_df is not None
    assert result.test_df is not None

    info = result.split_info
    assert info["protocol_id"] == "known_stations_mw_stratified_v3"
    assert info["protocol_version"] == "3.0"
    assert "primary_optimum" not in info
    assert "test_event_count" not in result.diagnostics["config"]

    assert info["target_test_ratio"] == pytest.approx(0.2)
    assert info["target_test_ratio_rational"] == {
        "numerator": 1,
        "denominator": 5,
        "text": "1/5",
    }
    assert info["random_state"] == 42

    assert info["train_event_ids"] == expected_train
    assert info["test_event_ids"] == expected_test
    assert "EV2" in info["train_event_ids"]
    assert "STA_TRAIN_ONLY" in info["train_stations"]
    assert "STA_TRAIN_ONLY" not in info["test_stations"]

    # Verifica os 6 objetivos racionais e as evidências de certificação
    obj_rat = info["objective_vector_rational"]
    assert len(obj_rat) == 6
    for idx, entry in enumerate(obj_rat):
        got = Fraction(entry["numerator"], entry["denominator"])
        assert got == expected_vec[idx]

    evidence = info["optimization_evidence"]
    assert len(evidence) == 6
    for ev_stage in evidence:
        assert ev_stage["certified"] is True
        assert ev_stage["integer_scale"] >= 1
        assert ev_stage["dual_bound"] > ev_stage["scaled_candidate_value"] - 1

    # Verifica distinção entre fração da faixa enviada ao teste e participação na partição
    strata = info["strata"]
    assert list(strata.keys()) == list(STRATA_ORDER)
    assert sum(strata[s]["test"]["partition_share_records"] for s in STRATA_ORDER) == pytest.approx(1.0)
    assert sum(strata[s]["train_pre_lof"]["partition_share_records"] for s in STRATA_ORDER) == pytest.approx(1.0)
    for s in STRATA_ORDER:
        assert strata[s]["eligible"]["events"] == 2
        assert strata[s]["train_pre_lof"]["events"] == 1
        assert strata[s]["test"]["events"] == 1
        assert strata[s]["test"]["stratum_test_fraction_events"] == pytest.approx(0.5)

    assert info["invariants"]["all_passed"] is True
    assert len(result.train_pre_lof_df) + len(result.test_df) == len(rows)


def _add_event_rows(
    rows: list[dict[str, Any]], ev: str, mw: float, sta: str, count: int
) -> None:
    for i in range(count):
        rows.append(
            _make_pga_row(f"{ev}/{sta}_{i:02d}", ev, sta, f"{sta}_{i:02d}", gcmt_mw=mw)
        )


def test_stratified_split_lexicographic_priorities_beat_weighted_sum(tmp_path: Path):
    """Slice 2: melhoria de soma, total ou Eventos não pode piorar critério anterior."""
    # Construção controlada com q = 0.5:
    # Estrato 0 (<=6.08): E0a (2 reg, STA_A), E0b (2 reg, STA_A), E0c (6 reg, STA_C1) -> R0=10
    #   Se test={E0a}: r0=2/10 (dev 0.3). Se test={E0b}: r0=2/10 (dev 0.3).
    #   Se test={E0a,E0b}: r0=4/10 (dev 0.1). Se test={E0c}: r0=6/10 (dev 0.1).
    # Estrato 1 (6.08..6.5]: E1a (1 reg, STA_C1), E1b (3 reg, STA_A), E1c (4 reg, STA_A) -> R1=8
    #   STA_C1 liga E0c e E1a: não podem ir ambos ao teste!
    #   Se E0c no teste (r0 dev 0.1) e E1a no treino, E1b no teste dá r1=3/8 (dev 0.125),
    #   E1c no teste dá r1=4/8 (dev 0.0)!
    # Estrato 2 (6.5..7.2]: E2a (2 reg, STA_A), E2b (2 reg, STA_A) -> R2=4
    # Estrato 3 (>7.2): E3a (2 reg, STA_A), E3b (2 reg, STA_A) -> R3=4
    # Também incluímos E_TRAIN_FIX em STA_TRAIN_ONLY para exercitar estação exclusiva.
    rows: list[dict[str, Any]] = []
    _add_event_rows(rows, "E0a", 5.8, "STA_A", 2)
    _add_event_rows(rows, "E0b", 5.9, "STA_A", 2)
    _add_event_rows(rows, "E0c", 6.0, "STA_C1", 6)
    _add_event_rows(rows, "E1a", 6.2, "STA_C1", 1)
    _add_event_rows(rows, "E1b", 6.3, "STA_A", 3)
    _add_event_rows(rows, "E1c", 6.4, "STA_A", 4)
    _add_event_rows(rows, "E2a", 6.8, "STA_A", 2)
    _add_event_rows(rows, "E2b", 7.0, "STA_A", 2)
    _add_event_rows(rows, "E3a", 7.4, "STA_A", 2)
    _add_event_rows(rows, "E3b", 7.6, "STA_A", 2)

    pga_path, psa_dir = build_v2_fixture(tmp_path / "prio", pga_rows=rows)
    expected_vec, expected_train, expected_test = _enumerate_lexicographic_optima(
        rows, q=Fraction(1, 2), random_state=42
    )

    result = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config={"target_test_ratio": 0.5},
    )
    info = result.split_info
    assert info is not None
    assert info["target_test_ratio_rational"] == {
        "numerator": 1,
        "denominator": 2,
        "text": "1/2",
    }
    assert info["train_event_ids"] == expected_train
    assert info["test_event_ids"] == expected_test
    for idx, entry in enumerate(info["objective_vector_rational"]):
        assert Fraction(entry["numerator"], entry["denominator"]) == expected_vec[idx]


def test_stratified_split_distinguishes_close_fractional_objectives(tmp_path: Path):
    """Slice 2: objetivos fracionários muito próximos não são confundidos por tolerância."""
    # Com q = 1/5 = 0.2:
    # Estrato 0: E0_a (10 reg), E0_b (10 reg), E0_c (30 reg) -> R0=50 -> 10/50 = 0.20 (dev 0)
    # Estrato 1: E1_a (21 reg), E1_b (20 reg), E1_c (60 reg) -> R1=101 -> 20/101 vs 21/101:
    #   |20/101 - 1/5| = 1/505 (~0.0019802)
    #   |21/101 - 1/5| = 4/505 (~0.0079208)
    # Estrato 2: E2_a (20 reg), E2_b (21 reg), E2_c (61 reg) -> R2=102 -> |20/102 - 1/5| = 2/510 = 1/255 (~0.0039216)
    #   |21/102 - 1/5| = 3/510 = 1/170 (~0.0058824)
    # Mas vamos criar dois candidatos em S1 com desvios próximos:
    # E1_a (20 reg) vs E1_b (21 reg) com R1 = 101? Não, 1/505 vs 4/505 são distantes.
    # Para diferença < 1e-5: R1 = 506, r1 = 101 -> |101/506 - 1/5| = 1/2530 (~3.9526e-4)
    # vs R1 = 506, r1 = 102 -> |102/506 - 1/5| = 4/2530.
    # Em vez disso, ligando S1 e S2 por STA_LINK, um dá dev 1/2530 (~0.00039526) e outro 1/2505 (~0.00039920),
    # diferença = 3.94e-6!
    rows: list[dict[str, Any]] = []

    # S0: 2 eventos, 1 e 4 reg -> r0=1/5 = 0.2 (dev 0); E0_tr define M_min no treino
    _add_event_rows(rows, "E0_t", 5.9, "STA_A", 1)
    _add_event_rows(rows, "E0_tr", 5.8, "STA_A", 4)
    # S1: R1 = 501; E1_a (100 reg, STA_LINK) -> dev |100/501 - 1/5| = 1/2505 (~0.00039920)
    _add_event_rows(rows, "E1_a", 6.2, "STA_LINK", 100)
    _add_event_rows(rows, "E1_tr", 6.3, "STA_A", 401)
    # S2: R2 = 506; E2_a (101 reg, STA_LINK) -> dev |101/506 - 1/5| = 1/2530 (~0.00039526)
    # Como STA_LINK só tem E1_a e E2_a, no máximo um deles pode ir para teste;
    # o outro estrato terá que mandar seu outro evento (ou um evento de 1 reg? Não, 3 eventos cada!).
    # Melhor: E1_b (101 reg, STA_A) dá dev |101/501 - 1/5| = 4/2505 (pior!).
    # E2_b (102 reg, STA_A) dá dev |102/506 - 1/5| = 4/2530 (pior!).
    # Se E1_a (dev 1/2505) vai ao teste e E2_b (dev 4/2530) vai ao teste: max_dev = 4/2530 (~0.0015810)
    # Se E2_a (dev 1/2530) vai ao teste e E1_b (dev 4/2505) vai ao teste: max_dev = 4/2505 (~0.0015968)
    # Diferença entre os dois max_dev: 4/2505 - 4/2530 = 1.578e-5!
    _add_event_rows(rows, "E1_b", 6.35, "STA_A", 101)
    _add_event_rows(rows, "E2_a", 6.8, "STA_LINK", 101)
    _add_event_rows(rows, "E2_b", 6.9, "STA_A", 102)
    _add_event_rows(rows, "E2_tr", 7.0, "STA_A", 303)
    # S3: 2 eventos, 1 e 4 reg -> r3=1/5 = 0.2 (dev 0)
    _add_event_rows(rows, "E3_t", 7.4, "STA_A", 1)
    _add_event_rows(rows, "E3_tr", 7.6, "STA_A", 4)

    # Ajuste S1 para R1 = 501 (E1_a=100, E1_b=101, E1_tr=300)
    rows = [r for r in rows if r["seismic_id"] != "E1_tr"]
    _add_event_rows(rows, "E1_tr", 6.3, "STA_A", 300)

    pga_path, psa_dir = build_v2_fixture(tmp_path / "close", pga_rows=rows)
    result = prepare_data(
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
    )
    info = result.split_info
    assert info is not None
    # Deve escolher E1_a + E2_b (max_dev = 4/2530 = 2/1265), e NÃO E2_a + E1_b (4/2505)
    assert "E1_a" in info["test_event_ids"]
    assert "E2_b" in info["test_event_ids"]
    assert Fraction(
        info["objective_vector_rational"][0]["numerator"],
        info["objective_vector_rational"][0]["denominator"],
    ) == Fraction(2, 1265)


def test_stratified_split_tie_breaking_infeasible_train_pref_and_invariances(
    tmp_path: Path,
):
    """Slice 3: desempate PCG64 com preferência inviável, invariância de linhas, features e Mw intra-estrato."""
    # 2 Eventos idênticos (1 reg cada em STA1) por estrato -> 8 Eventos simétricos.
    # Em cada estrato, exatamente 1 vai ao treino e 1 vai ao teste.
    # Com PCG64(42), o primeiro Evento de cada estrato na ordem permutada vai ao treino;
    # o segundo Evento tem preferência por treino INVIAVEL e precisa ficar no teste.
    rows = [
        _make_pga_row("S0_A/STA1_01", "S0_A", "STA1", "STA1_01", gcmt_mw=5.8, pga=10.0),
        _make_pga_row("S0_B/STA1_01", "S0_B", "STA1", "STA1_01", gcmt_mw=6.0, pga=11.0),
        _make_pga_row("S1_A/STA1_01", "S1_A", "STA1", "STA1_01", gcmt_mw=6.2, pga=12.0),
        _make_pga_row("S1_B/STA1_01", "S1_B", "STA1", "STA1_01", gcmt_mw=6.4, pga=13.0),
        _make_pga_row("S2_A/STA1_01", "S2_A", "STA1", "STA1_01", gcmt_mw=6.7, pga=14.0),
        _make_pga_row("S2_B/STA1_01", "S2_B", "STA1", "STA1_01", gcmt_mw=7.1, pga=15.0),
        _make_pga_row("S3_A/STA1_01", "S3_A", "STA1", "STA1_01", gcmt_mw=7.4, pga=16.0),
        _make_pga_row("S3_B/STA1_01", "S3_B", "STA1", "STA1_01", gcmt_mw=8.2, pga=17.0),
    ]
    pga_base, psa_base = build_v2_fixture(tmp_path / "base", pga_rows=rows)
    _, expected_train, expected_test = _enumerate_lexicographic_optima(
        rows, q=Fraction(1, 2), random_state=42
    )

    res_base = prepare_data(
        use_v2=True,
        pga_path=str(pga_base),
        psa_v2_dir=str(psa_base),
        random_state=42,
        prep_config={"target_test_ratio": 0.5},
    )
    assert res_base.split_info is not None
    assert res_base.split_info["train_event_ids"] == expected_train
    assert res_base.split_info["test_event_ids"] == expected_test

    # Reordenar linhas, alterar PGA/depth/features e alterar Mw preservando estratos e conjuntos E_min/E_max
    mw_preserve_ext = {"S0_A": 5.4, "S1_A": 6.15, "S2_B": 7.05, "S3_B": 8.6}
    mod_rows = [
        {
            **r,
            "peak_ground_acceleration": float(r["peak_ground_acceleration"]) * 4.2,
            "depth": float(r["depth"]) + 20.0,
            "gcmt_mw": mw_preserve_ext.get(str(r["seismic_id"]), float(r["gcmt_mw"])),
        }
        for r in reversed(rows)
    ]
    pga_mod, psa_mod = build_v2_fixture(tmp_path / "mod", pga_rows=mod_rows)
    res_mod = prepare_data(
        use_v2=True,
        pga_path=str(pga_mod),
        psa_v2_dir=str(psa_mod),
        random_state=42,
        prep_config={"target_test_ratio": 0.5},
    )
    assert res_mod.split_info is not None
    assert res_mod.split_info["train_event_ids"] == res_base.split_info["train_event_ids"]
    assert res_mod.split_info["test_event_ids"] == res_base.split_info["test_event_ids"]
    assert res_mod.split_info["train_record_ids"] == res_base.split_info["train_record_ids"]
    assert res_mod.split_info["test_record_ids"] == res_base.split_info["test_record_ids"]

    # Deslocar qual Evento define M_max (S3_A=8.5, S3_B=7.3) mantém o novo extremo no treino
    # e atualiza magnitude_envelope.
    mw_shift_ext = {"S3_A": 8.5, "S3_B": 7.3}
    shift_rows = [
        {
            **r,
            "gcmt_mw": mw_shift_ext.get(str(r["seismic_id"]), float(r["gcmt_mw"])),
        }
        for r in rows
    ]
    pga_shift, psa_shift = build_v2_fixture(tmp_path / "shift", pga_rows=shift_rows)
    res_shift = prepare_data(
        use_v2=True,
        pga_path=str(pga_shift),
        psa_v2_dir=str(psa_shift),
        random_state=42,
        prep_config={"target_test_ratio": 0.5},
    )
    assert res_shift.split_info is not None
    assert "S3_A" in res_shift.split_info["train_event_ids"]
    assert "S3_B" in res_shift.split_info["test_event_ids"]
    assert res_shift.split_info["magnitude_envelope"]["eligible_max_mw"] == 8.5
    assert res_shift.split_info["magnitude_envelope"]["max_event_ids"] == ["S3_A"]
    assert res_shift.split_info["invariants"]["test_mw_within_train_envelope"] is True


def test_stratified_split_config_strata_and_support_errors(tmp_path: Path):
    """Slice 4: rejeita test_event_count, parâmetros inválidos, estratos inviáveis e falta de suporte."""
    # 1. População com apenas 2 estratos: run_split=False deve funcionar; clusters exigem split.
    rows_partial = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", gcmt_mw=5.8),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", gcmt_mw=6.2),
    ]
    pga_part, psa_part = build_v2_fixture(tmp_path / "partial", pga_rows=rows_partial)

    res_no_split = prepare_data(
        use_v2=True,
        pga_path=str(pga_part),
        psa_v2_dir=str(psa_part),
        prep_config={"run_split": False},
    )
    assert res_no_split.split_info is None
    assert len(res_no_split.eligible_df) == 2

    with pytest.raises(ValueError, match="run_split=True"):
        prepare_data(
            cluster_col="all",
            use_v2=True,
            pga_path=str(pga_part),
            psa_v2_dir=str(psa_part),
            prep_config={"run_split": False},
        )

    # 2. Presença explícita de test_event_count falha mesmo com run_split=False ou None
    for legacy_cfg in (
        {"test_event_count": 13},
        {"test_event_count": None},
        {"test_event_count": 1, "run_split": False},
        {"test_event_count": None, "run_split": False},
    ):
        with pytest.raises(ValueError, match="test_event_count"):
            prepare_data(
                use_v2=True,
                pga_path=str(pga_part),
                psa_v2_dir=str(psa_part),
                prep_config=legacy_cfg,
            )

    # 3. Parâmetros inválidos
    for bad_cfg in (
        {"target_test_ratio": 0.0},
        {"target_test_ratio": 1.0},
        {"target_test_ratio": float("nan")},
        {"target_test_ratio": True},
        {"random_state": -1},
        {"random_state": True},
        {"random_state": 1.5},
    ):
        with pytest.raises(ValueError):
            prepare_data(
                use_v2=True,
                pga_path=str(pga_part),
                psa_v2_dir=str(psa_part),
                prep_config=bad_cfg,
            )

    # 4. Estrato vazio (E_s == 0)
    with pytest.raises(ValueError, match="está vazio"):
        prepare_data(
            use_v2=True,
            pga_path=str(pga_part),
            psa_v2_dir=str(psa_part),
        )

    # 5. Estrato com apenas 1 Evento (E_s == 1)
    rows_single_ev = [
        _make_pga_row("S0_A/STA1_01", "S0_A", "STA1", "STA1_01", gcmt_mw=5.8),
        _make_pga_row("S0_B/STA1_01", "S0_B", "STA1", "STA1_01", gcmt_mw=5.9),
        _make_pga_row("S1_A/STA1_01", "S1_A", "STA1", "STA1_01", gcmt_mw=6.2),
        _make_pga_row("S1_B/STA1_01", "S1_B", "STA1", "STA1_01", gcmt_mw=6.4),
        _make_pga_row("S2_A/STA1_01", "S2_A", "STA1", "STA1_01", gcmt_mw=6.8),
        _make_pga_row("S2_B/STA1_01", "S2_B", "STA1", "STA1_01", gcmt_mw=7.0),
        _make_pga_row("S3_A/STA1_01", "S3_A", "STA1", "STA1_01", gcmt_mw=7.5),
    ]
    pga_one, psa_one = build_v2_fixture(tmp_path / "one_ev", pga_rows=rows_single_ev)
    with pytest.raises(ValueError, match="apenas 1 Evento"):
        prepare_data(use_v2=True, pga_path=str(pga_one), psa_v2_dir=str(psa_one))

    # 6. Individualmente 2 Eventos por estrato, mas conjuntamente inviável pela cobertura de estações
    # S0_A e S0_B são os únicos em STA_U0 -> nenhum pode ir ao teste!
    rows_joint_inf = [
        _make_pga_row("S0_A/STA_U0_01", "S0_A", "STA_U0", "STA_U0_01", gcmt_mw=5.8),
        _make_pga_row("S0_B/STA_U1_01", "S0_B", "STA_U1", "STA_U1_01", gcmt_mw=5.9),
        _make_pga_row("S1_A/STA1_01", "S1_A", "STA1", "STA1_01", gcmt_mw=6.2),
        _make_pga_row("S1_B/STA1_01", "S1_B", "STA1", "STA1_01", gcmt_mw=6.4),
        _make_pga_row("S2_A/STA1_01", "S2_A", "STA1", "STA1_01", gcmt_mw=6.8),
        _make_pga_row("S2_B/STA1_01", "S2_B", "STA1", "STA1_01", gcmt_mw=7.0),
        _make_pga_row("S3_A/STA1_01", "S3_A", "STA1", "STA1_01", gcmt_mw=7.4),
        _make_pga_row("S3_B/STA1_01", "S3_B", "STA1", "STA1_01", gcmt_mw=7.6),
    ]
    pga_jinf, psa_jinf = build_v2_fixture(tmp_path / "joint_inf", pga_rows=rows_joint_inf)
    with pytest.raises(ValueError, match="Split inviável"):
        prepare_data(use_v2=True, pga_path=str(pga_jinf), psa_v2_dir=str(psa_jinf))

    # 7. Falta de suporte espectral mantém erro explícito de estação e período
    rows_ok = [
        _make_pga_row("S0_A/STA1_01", "S0_A", "STA1", "STA1_01", gcmt_mw=5.8),
        _make_pga_row("S0_B/STA1_01", "S0_B", "STA1", "STA1_01", gcmt_mw=5.9),
        _make_pga_row("S1_A/STA1_01", "S1_A", "STA1", "STA1_01", gcmt_mw=6.2),
        _make_pga_row("S1_B/STA1_01", "S1_B", "STA1", "STA1_01", gcmt_mw=6.4),
        _make_pga_row("S2_A/STA1_01", "S2_A", "STA1", "STA1_01", gcmt_mw=6.8),
        _make_pga_row("S2_B/STA1_01", "S2_B", "STA1", "STA1_01", gcmt_mw=7.0),
        _make_pga_row("S3_A/STA1_01", "S3_A", "STA1", "STA1_01", gcmt_mw=7.4),
        _make_pga_row("S3_B/STA1_01", "S3_B", "STA1", "STA1_01", gcmt_mw=7.6),
    ]
    # Invalida período 0 (0.1 s) em todos os registros da STA1
    invalids = [(f"{r['record_id']}::V", 0, "tail_sensitive") for r in rows_ok]
    pga_nosup, psa_nosup = build_v2_fixture(
        tmp_path / "nosup", pga_rows=rows_ok, invalid_entries=invalids
    )
    with pytest.raises(ValueError, match="STA1.*0\\.1"):
        prepare_data(
            cluster_col="clusters_spectral_means",
            use_v2=True,
            pga_path=str(pga_nosup),
            psa_v2_dir=str(psa_nosup),
            prep_config={"k_values": {"spectral_means": 1}},
        )

    # 8. Identidades inválidas e gcmt_mw contraditória no mesmo seismic_id
    rows_bad_id = [
        _make_pga_row("EV1/STA1_01", "", "STA1", "STA1_01", gcmt_mw=6.0),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", gcmt_mw=6.2),
    ]
    pga_bad_id, psa_bad_id = build_v2_fixture(tmp_path / "bad_id", pga_rows=rows_bad_id)
    with pytest.raises(ValueError, match="seismic_id"):
        prepare_data(use_v2=True, pga_path=str(pga_bad_id), psa_v2_dir=str(psa_bad_id))

    rows_conflict_mw = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", gcmt_mw=6.0),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", gcmt_mw=6.8),
    ]
    pga_conf, psa_conf = build_v2_fixture(tmp_path / "conf_mw", pga_rows=rows_conflict_mw)
    with pytest.raises(ValueError, match="conflitantes"):
        prepare_data(use_v2=True, pga_path=str(pga_conf), psa_v2_dir=str(psa_conf))


def test_stratified_split_solver_failures_and_missing_certification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Slice 4: solver indisponível, status=0 sem certificação por dual bound e falha no desempate."""
    from types import SimpleNamespace
    import known_station_split

    rows = [
        _make_pga_row("S0_A/STA1_01", "S0_A", "STA1", "STA1_01", gcmt_mw=5.8),
        _make_pga_row("S0_B/STA1_01", "S0_B", "STA1", "STA1_01", gcmt_mw=5.9),
        _make_pga_row("S1_A/STA1_01", "S1_A", "STA1", "STA1_01", gcmt_mw=6.2),
        _make_pga_row("S1_B/STA1_01", "S1_B", "STA1", "STA1_01", gcmt_mw=6.4),
        _make_pga_row("S2_A/STA1_01", "S2_A", "STA1", "STA1_01", gcmt_mw=6.8),
        _make_pga_row("S2_B/STA1_01", "S2_B", "STA1", "STA1_01", gcmt_mw=7.0),
        _make_pga_row("S3_A/STA1_01", "S3_A", "STA1", "STA1_01", gcmt_mw=7.4),
        _make_pga_row("S3_B/STA1_01", "S3_B", "STA1", "STA1_01", gcmt_mw=7.6),
    ]
    pga_path, psa_dir = build_v2_fixture(tmp_path / "solver_err", pga_rows=rows)

    real_milp = known_station_split.milp

    # 1. Solver indisponível
    monkeypatch.setattr("known_station_split.milp", None)
    with pytest.raises(RuntimeError, match="Solver MILP indisponível"):
        prepare_data(use_v2=True, pga_path=str(pga_path), psa_v2_dir=str(psa_dir))

    # 2. status==0 e mip_gap==0.0, mas mip_dual_bound insuficiente para excluir valor inteiro menor
    def uncertified_milp(*args, **kwargs):
        res = real_milp(*args, **kwargs)
        return SimpleNamespace(
            status=0,
            success=True,
            x=res.x,
            fun=res.fun,
            mip_gap=0.0,
            mip_dual_bound=float(res.fun) - 1.0,  # não exclui (val - 1)
            message="Mock uncertified",
        )

    monkeypatch.setattr("known_station_split.milp", uncertified_milp)
    with pytest.raises(RuntimeError, match="sem certificação de ótimo"):
        prepare_data(use_v2=True, pga_path=str(pga_path), psa_v2_dir=str(psa_dir))

    # 3. Falha operacional durante o desempate (as 6 etapas passam, 7ª chamada falha com status=1)
    call_counter = {"n": 0}

    def tie_break_fail_milp(*args, **kwargs):
        call_counter["n"] += 1
        res = real_milp(*args, **kwargs)
        if call_counter["n"] <= 6:
            return res
        return SimpleNamespace(
            status=1,
            success=False,
            x=None,
            fun=None,
            mip_dual_bound=None,
            message="Time limit in tie-breaking",
        )

    monkeypatch.setattr("known_station_split.milp", tie_break_fail_milp)
    with pytest.raises(RuntimeError, match="Falha operacional do solver durante o desempate"):
        prepare_data(use_v2=True, pga_path=str(pga_path), psa_v2_dir=str(psa_dir))


def test_stratified_split_snapshot_v0005_targets_support_and_reproducibility():
    """Slice 5: snapshot v0005 atinge 66/96/80/88 (330 teste / 1317 treino pré-LOF) e 380 pontos."""
    from test_v0005_preparation import _sha256_bytes

    pga_path = Path("earthquakes_pga.csv")
    psa_dir = Path("publicacoes_psa/v0005")
    before = {
        p.name: _sha256_bytes(p.read_bytes())
        for p in [pga_path, *sorted(psa_dir.iterdir())]
    }

    res1 = prepare_data(cluster_col="all", use_v2=True)
    res2 = prepare_data(cluster_col="all", use_v2=True)

    assert res1.split_info is not None and res2.split_info is not None
    assert res1.train_pre_lof_df is not None
    assert res1.train_df is not None
    assert res1.test_df is not None
    assert res1.support_counts is not None

    info = res1.split_info
    assert info["protocol_id"] == "known_stations_mw_stratified_v3"
    assert info["protocol_version"] == "3.0"
    assert info["magnitude_envelope"] == {
        "policy": "at_least_one_min_and_max_in_train",
        "magnitude_column": "gcmt_mw",
        "eligible_min_mw": 5.6,
        "eligible_max_mw": 8.2,
        "min_event_ids": ["20010109014614A"],
        "max_event_ids": ["20170908044917A"],
        "train_pre_lof_min_mw": 5.6,
        "train_pre_lof_max_mw": 8.2,
        "test_min_mw": 5.9,
        "test_max_mw": 7.7,
    }
    assert info["invariants"]["test_mw_within_train_envelope"] is True
    assert info["counts"]["train_events"] == 57
    assert info["counts"]["test_events"] == 15
    assert info["target_test_ratio_rational"] == {
        "numerator": 1,
        "denominator": 5,
        "text": "1/5",
    }

    strata = info["strata"]
    eligible_rec_vec = [strata[s]["eligible"]["records"] for s in STRATA_ORDER]
    test_rec_vec = [strata[s]["test"]["records"] for s in STRATA_ORDER]
    assert eligible_rec_vec == [328, 482, 400, 437]
    assert test_rec_vec == [66, 96, 80, 88]

    counts = res1.diagnostics["counts"]
    assert counts["catalog_records"] == 1687
    assert counts["records_with_mw"] == 1650
    assert counts["eligible_records"] == 1647
    assert counts["eligible_events"] == 72
    assert counts["eligible_stations"] == 149
    assert counts["test_records"] == 330
    assert counts["train_pre_lof_records"] == 1317
    assert counts["train_post_lof_records"] == len(res1.train_df)
    assert counts["train_post_lof_records"] <= 1317
    assert "train_post_lof_by_stratum" in counts

    assert len(info["optimization_evidence"]) == 6
    assert all(e["certified"] is True for e in info["optimization_evidence"])
    assert info["invariants"]["all_passed"] is True
    assert set(res1.test_df["station_key"]).issubset(
        set(res1.train_pre_lof_df["station_key"])
    )

    # Suporte nos 380 pontos publicados
    assert len(res1.support_counts) == 380
    assert int(res1.support_counts.to_numpy().min()) >= 1

    # Reprodutibilidade determinística
    assert info["train_event_ids"] == res2.split_info["train_event_ids"]
    assert info["test_event_ids"] == res2.split_info["test_event_ids"]
    assert info["train_record_ids"] == res2.split_info["train_record_ids"]
    assert info["test_record_ids"] == res2.split_info["test_record_ids"]

    after = {
        p.name: _sha256_bytes(p.read_bytes())
        for p in [pga_path, *sorted(psa_dir.iterdir())]
    }
    assert after == before


def test_stratified_split_v3_retains_unique_extremes_in_train(tmp_path: Path):
    """Slice 1 (v3): extremos únicos permanecem no treino mesmo piorando o equilíbrio."""
    rows: list[dict[str, Any]] = []
    # Sem restrição de extremos, S0_MIN (1 reg) e S3_MAX (1 reg) iriam ao teste para atingir 1/5 = 0.2 exato.
    # Em v3, S0_MIN e S3_MAX devem permanecer no treino pré-LOF, enviando S0_B e S3_A ao teste.
    _add_event_rows(rows, "S0_MIN", 5.5, "STA1", 1)
    _add_event_rows(rows, "S0_B", 6.0, "STA1", 4)
    _add_event_rows(rows, "S1_A", 6.2, "STA1", 1)
    _add_event_rows(rows, "S1_B", 6.4, "STA1", 4)
    _add_event_rows(rows, "S2_A", 6.8, "STA1", 1)
    _add_event_rows(rows, "S2_B", 7.0, "STA1", 4)
    _add_event_rows(rows, "S3_A", 7.4, "STA1", 4)
    _add_event_rows(rows, "S3_MAX", 8.2, "STA1", 1)

    pga_path, psa_dir = build_v2_fixture(tmp_path / "unique_ext", pga_rows=rows)
    res = prepare_data(use_v2=True, pga_path=str(pga_path), psa_v2_dir=str(psa_dir))
    info = res.split_info
    assert info is not None
    assert info["protocol_id"] == "known_stations_mw_stratified_v3"
    assert info["protocol_version"] == "3.0"
    assert "S0_MIN" in info["train_event_ids"]
    assert "S3_MAX" in info["train_event_ids"]
    assert "S0_B" in info["test_event_ids"]
    assert "S3_A" in info["test_event_ids"]
    assert info["invariants"]["test_mw_within_train_envelope"] is True
    assert info["invariants"]["all_passed"] is True
    assert info["magnitude_envelope"] == {
        "policy": "at_least_one_min_and_max_in_train",
        "magnitude_column": "gcmt_mw",
        "eligible_min_mw": 5.5,
        "eligible_max_mw": 8.2,
        "min_event_ids": ["S0_MIN"],
        "max_event_ids": ["S3_MAX"],
        "train_pre_lof_min_mw": 5.5,
        "train_pre_lof_max_mw": 8.2,
        "test_min_mw": 6.0,
        "test_max_mw": 7.4,
    }


def test_stratified_split_v3_tied_extremes_allow_other_tied_event_in_test(tmp_path: Path):
    """Slice 1b (v3): empates em M_min/M_max exigem apenas 1 no treino, liberando outro ao teste."""
    rows: list[dict[str, Any]] = []
    _add_event_rows(rows, "S0_MIN_A", 5.5, "STA1", 4)
    _add_event_rows(rows, "S0_MIN_B", 5.5, "STA1", 1)
    _add_event_rows(rows, "S1_A", 6.2, "STA1", 1)
    _add_event_rows(rows, "S1_B", 6.4, "STA1", 4)
    _add_event_rows(rows, "S2_A", 6.8, "STA1", 1)
    _add_event_rows(rows, "S2_B", 7.0, "STA1", 4)
    _add_event_rows(rows, "S3_MAX_A", 8.2, "STA1", 4)
    _add_event_rows(rows, "S3_MAX_B", 8.2, "STA1", 1)

    pga_path, psa_dir = build_v2_fixture(tmp_path / "tied_ext", pga_rows=rows)
    res = prepare_data(use_v2=True, pga_path=str(pga_path), psa_v2_dir=str(psa_dir))
    info = res.split_info
    assert info is not None
    assert "S0_MIN_A" in info["train_event_ids"]
    assert "S0_MIN_B" in info["test_event_ids"]
    assert "S3_MAX_A" in info["train_event_ids"]
    assert "S3_MAX_B" in info["test_event_ids"]
    assert info["invariants"]["test_mw_within_train_envelope"] is True
    assert info["magnitude_envelope"] == {
        "policy": "at_least_one_min_and_max_in_train",
        "magnitude_column": "gcmt_mw",
        "eligible_min_mw": 5.5,
        "eligible_max_mw": 8.2,
        "min_event_ids": ["S0_MIN_A", "S0_MIN_B"],
        "max_event_ids": ["S3_MAX_A", "S3_MAX_B"],
        "train_pre_lof_min_mw": 5.5,
        "train_pre_lof_max_mw": 8.2,
        "test_min_mw": 5.5,
        "test_max_mw": 8.2,
    }


def test_stratified_split_v3_infeasible_conflict_with_extremes(tmp_path: Path):
    """Slice 1c (v3): conflito conjunto entre cobertura de extremos e estações/estratos falha explicitamente."""
    rows: list[dict[str, Any]] = []
    _add_event_rows(rows, "S0_A", 5.8, "STA1", 1)
    _add_event_rows(rows, "S0_B", 5.9, "STA1", 4)
    _add_event_rows(rows, "S1_A", 6.2, "STA1", 1)
    _add_event_rows(rows, "S1_B", 6.4, "STA1", 4)
    _add_event_rows(rows, "S2_A", 6.8, "STA1", 1)
    _add_event_rows(rows, "S2_B", 7.0, "STA1", 4)
    # S3_A é único em STA_U3 (forçado ao treino pela cobertura de estações) e
    # S3_MAX é máximo global único (forçado ao treino por v3) -> estrato >7.2 fica sem Evento no teste.
    _add_event_rows(rows, "S3_A", 7.4, "STA_U3", 1)
    _add_event_rows(rows, "S3_MAX", 8.2, "STA1", 4)

    pga_path, psa_dir = build_v2_fixture(tmp_path / "infeasible_ext", pga_rows=rows)
    with pytest.raises(ValueError, match=r"Split inviável.*5\.8.*8\.2.*S3_MAX"):
        prepare_data(use_v2=True, pga_path=str(pga_path), psa_v2_dir=str(psa_dir))


def test_format_preparation_summary_v3_and_run_split_false(tmp_path: Path):
    """Slice 3 (v3): resumo textual exibe protocolo v3, política de extremos e faixas efetivas; seguro sem split."""
    from data_preparation import format_preparation_summary
    import config

    rows: list[dict[str, Any]] = []
    _add_event_rows(rows, "S0_MIN", 5.5, "STA1", 1)
    _add_event_rows(rows, "S0_B", 6.0, "STA1", 4)
    _add_event_rows(rows, "S1_A", 6.2, "STA1", 1)
    _add_event_rows(rows, "S1_B", 6.4, "STA1", 4)
    _add_event_rows(rows, "S2_A", 6.8, "STA1", 1)
    _add_event_rows(rows, "S2_B", 7.0, "STA1", 4)
    _add_event_rows(rows, "S3_A", 7.4, "STA1", 4)
    _add_event_rows(rows, "S3_MAX", 8.2, "STA1", 1)

    pga_path, psa_dir = build_v2_fixture(tmp_path / "summary_v3", pga_rows=rows)
    res_split = prepare_data(use_v2=True, pga_path=str(pga_path), psa_v2_dir=str(psa_dir))
    summary = format_preparation_summary(res_split)
    assert "known_stations_mw_stratified_v3 (v3.0)" in summary
    assert "at_least_one_min_and_max_in_train" in summary
    assert "5.5" in summary and "8.2" in summary
    assert "6.0" in summary and "7.4" in summary
    expected_features_str = ", ".join(config.V2_MODEL_NUM_FEATURES)
    assert expected_features_str in summary

    # População parcial com run_split=False: não exige estratos completos nem magnitude_envelope
    rows_partial = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", gcmt_mw=5.8),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", gcmt_mw=6.2),
    ]
    pga_part, psa_part = build_v2_fixture(tmp_path / "summary_nosplit", pga_rows=rows_partial)
    res_no_split = prepare_data(
        use_v2=True,
        pga_path=str(pga_part),
        psa_v2_dir=str(psa_part),
        prep_config={"run_split": False},
    )
    summary_no_split = format_preparation_summary(res_no_split)
    assert "Registros elegíveis: 2" in summary_no_split
    assert expected_features_str in summary_no_split
    assert "Protocolo de split" not in summary_no_split
