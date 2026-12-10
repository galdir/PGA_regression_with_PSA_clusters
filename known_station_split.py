"""Split determinístico estratificado por Mw GCMT em estações conhecidas.

Este módulo resolve a partição treino/teste sobre a população elegível pré-LOF,
mantendo Eventos indivisíveis por ``seismic_id``, exigindo ao menos um Evento
por Estrato de magnitude em cada partição, garantindo que toda estação presente
no teste possua histórico no treino e retendo ao menos um Evento no mínimo e um
no máximo global de ``gcmt_mw`` no treino pré-LOF, minimizando seis critérios
lexicográficos (primeiro Registros, depois Eventos) com certificação por
granularidade inteira exata e desempatando deterministicamente com
``numpy.random.PCG64``.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

import config

try:
    from scipy.optimize import Bounds, LinearConstraint, milp
except ImportError:  # pragma: no cover - testado via monkeypatch quando indisponível
    Bounds = None
    LinearConstraint = None
    milp = None


SPLIT_PROTOCOL_ID = "known_stations_mw_stratified_v3"
SPLIT_PROTOCOL_VERSION = "3.0"
MAGNITUDE_ENVELOPE_POLICY = "at_least_one_min_and_max_in_train"

MAX_SAFE_INT_SCALE = 2**50
CERT_SAFETY_MARGIN = 1e-4
INTEGRALITY_TOLERANCE = 1e-6

MAGNITUDE_STRATA: tuple[dict[str, Any], ...] = (
    {
        "stratum_id": "mw_le_6_08",
        "label": "Mw <= 6.08",
        "lower_bound": None,
        "lower_inclusive": False,
        "upper_bound": 6.08,
        "upper_inclusive": True,
    },
    {
        "stratum_id": "mw_6_08_to_6_5",
        "label": "6.08 < Mw <= 6.5",
        "lower_bound": 6.08,
        "lower_inclusive": False,
        "upper_bound": 6.5,
        "upper_inclusive": True,
    },
    {
        "stratum_id": "mw_6_5_to_7_2",
        "label": "6.5 < Mw <= 7.2",
        "lower_bound": 6.5,
        "lower_inclusive": False,
        "upper_bound": 7.2,
        "upper_inclusive": True,
    },
    {
        "stratum_id": "mw_gt_7_2",
        "label": "Mw > 7.2",
        "lower_bound": 7.2,
        "lower_inclusive": False,
        "upper_bound": None,
        "upper_inclusive": False,
    },
)

CRITERIA_HIERARCHY: tuple[str, ...] = (
    "max_record_stratum_dev",
    "sum_record_stratum_dev",
    "total_record_dev",
    "max_event_stratum_dev",
    "sum_event_stratum_dev",
    "total_event_dev",
)


@dataclass(frozen=True)
class _EventTopology:
    """Representação canônica da topologia Evento-estação-estrato para o solver."""

    event_ids: list[str]
    event_record_counts: np.ndarray
    event_strata: np.ndarray
    station_keys: list[str]
    station_event_indices: list[list[int]]
    total_records: int
    stratum_record_totals: tuple[int, int, int, int]
    stratum_event_totals: tuple[int, int, int, int]
    min_mw: float
    max_mw: float
    min_event_indices: list[int]
    max_event_indices: list[int]
    min_event_ids: list[str]
    max_event_ids: list[str]


@dataclass(frozen=True)
class _StageSpec:
    """Especificação de uma etapa lexicográfica na grade inteira."""

    criterion: str
    c_vec: np.ndarray
    scale: int
    bound_mode: str  # "var" ou "row"
    var_idx: int | None = None


@dataclass
class _MilpState:
    """Estado mutável das restrições e limites do modelo MILP inteiro."""

    rows: list[np.ndarray]
    lbs: list[float]
    ubs: list[float]
    integrality: np.ndarray
    lb: np.ndarray
    ub: np.ndarray


def _assign_stratum_index(mw: float) -> int:
    if mw <= 6.08:
        return 0
    if mw <= 6.5:
        return 1
    if mw <= 7.2:
        return 2
    return 3


def assign_magnitude_stratum(mw: float) -> str:
    """Retorna o identificador canônico do Estrato de magnitude para ``mw``."""
    return str(MAGNITUDE_STRATA[_assign_stratum_index(float(mw))]["stratum_id"])


def _fraction_payload(value: Fraction) -> dict[str, Any]:
    return {
        "numerator": int(value.numerator),
        "denominator": int(value.denominator),
        "text": f"{value.numerator}/{value.denominator}",
    }


def _validate_split_inputs(
    eligible_df: pd.DataFrame,
    *,
    magnitude_col: str,
    target_test_ratio: float,
    random_state: int,
) -> Fraction:
    if eligible_df.empty:
        raise ValueError("A população elegível para o split não pode estar vazia.")

    required_cols = {"record_id", "seismic_id", "station_key", magnitude_col}
    missing = sorted(required_cols - set(eligible_df.columns))
    if missing:
        raise ValueError(
            f"Colunas obrigatórias ausentes para o split: {missing}."
        )

    for col in ("record_id", "seismic_id", "station_key"):
        series = eligible_df[col]
        if series.isna().any() or (series.astype(str).str.strip() == "").any():
            raise ValueError(
                f"Identificadores inválidos (vazios ou nulos) em '{col}' para o split."
            )

    if eligible_df["record_id"].astype(str).str.strip().duplicated().any():
        raise ValueError("Identificadores 'record_id' duplicados na entrada do split.")

    mw_series = pd.to_numeric(eligible_df[magnitude_col], errors="coerce")
    if mw_series.isna().any() or not np.isfinite(mw_series.to_numpy(dtype=float)).all():
        raise ValueError(
            f"Valores ausentes ou não finitos em '{magnitude_col}' para o split."
        )

    tmp_mw = pd.DataFrame(
        {
            "seismic_id": eligible_df["seismic_id"].astype(str).str.strip(),
            "mw": mw_series.to_numpy(dtype=float),
        }
    )
    nunique_mw = tmp_mw.groupby("seismic_id", sort=False)["mw"].nunique()
    conflicting = sorted(nunique_mw[nunique_mw > 1].index.tolist())
    if conflicting:
        raise ValueError(
            f"Valores conflitantes de '{magnitude_col}' para o mesmo seismic_id: "
            f"{conflicting}."
        )

    if (
        isinstance(target_test_ratio, bool)
        or not isinstance(target_test_ratio, (int, float))
        or not np.isfinite(target_test_ratio)
        or not (0.0 < float(target_test_ratio) < 1.0)
    ):
        raise ValueError(
            f"'target_test_ratio' deve estar em (0, 1); recebido {target_test_ratio!r}."
        )

    if (
        isinstance(random_state, bool)
        or not isinstance(random_state, int)
        or random_state < 0
    ):
        raise ValueError(
            "'random_state' deve ser um inteiro não negativo válido para PCG64; "
            f"recebido {random_state!r}."
        )

    return Fraction(str(float(target_test_ratio)))


def _build_topology(
    eligible_df: pd.DataFrame, *, magnitude_col: str
) -> _EventTopology:
    df_ids = pd.DataFrame(
        {
            "seismic_id": eligible_df["seismic_id"].astype(str).str.strip(),
            "station_key": eligible_df["station_key"].astype(str).str.strip(),
            "mw": pd.to_numeric(eligible_df[magnitude_col], errors="raise").to_numpy(
                dtype=float
            ),
        }
    )
    event_ids = sorted(df_ids["seismic_id"].unique().tolist())
    event_to_idx = {ev: idx for idx, ev in enumerate(event_ids)}

    counts_series = df_ids.groupby("seismic_id", sort=True).size()
    event_record_counts = np.array(
        [int(counts_series[ev]) for ev in event_ids], dtype=int
    )
    mw_series = df_ids.groupby("seismic_id", sort=True)["mw"].first()
    event_mws = [float(mw_series[ev]) for ev in event_ids]
    event_strata = np.array(
        [_assign_stratum_index(event_mw) for event_mw in event_mws], dtype=int
    )
    min_mw = float(min(event_mws))
    max_mw = float(max(event_mws))
    min_event_indices = [idx for idx, val in enumerate(event_mws) if val == min_mw]
    max_event_indices = [idx for idx, val in enumerate(event_mws) if val == max_mw]
    min_event_ids = [event_ids[idx] for idx in min_event_indices]
    max_event_ids = [event_ids[idx] for idx in max_event_indices]

    station_keys = sorted(df_ids["station_key"].unique().tolist())
    station_groups = df_ids.groupby("station_key", sort=True)["seismic_id"].unique()
    station_event_indices = [
        sorted(event_to_idx[ev] for ev in station_groups[sta])
        for sta in station_keys
    ]

    stratum_record_totals = (
        int(event_record_counts[event_strata == 0].sum()),
        int(event_record_counts[event_strata == 1].sum()),
        int(event_record_counts[event_strata == 2].sum()),
        int(event_record_counts[event_strata == 3].sum()),
    )
    stratum_event_totals = (
        int((event_strata == 0).sum()),
        int((event_strata == 1).sum()),
        int((event_strata == 2).sum()),
        int((event_strata == 3).sum()),
    )

    return _EventTopology(
        event_ids=event_ids,
        event_record_counts=event_record_counts,
        event_strata=event_strata,
        station_keys=station_keys,
        station_event_indices=station_event_indices,
        total_records=int(len(df_ids)),
        stratum_record_totals=stratum_record_totals,
        stratum_event_totals=stratum_event_totals,
        min_mw=min_mw,
        max_mw=max_mw,
        min_event_indices=min_event_indices,
        max_event_indices=max_event_indices,
        min_event_ids=min_event_ids,
        max_event_ids=max_event_ids,
    )


def _check_stratum_feasibility(topology: _EventTopology) -> None:
    issues: list[str] = []
    for s_idx, spec in enumerate(MAGNITUDE_STRATA):
        e_count = topology.stratum_event_totals[s_idx]
        if e_count == 0:
            issues.append(f"'{spec['label']}' está vazio (0 Eventos)")
        elif e_count == 1:
            issues.append(f"'{spec['label']}' possui apenas 1 Evento")
    if issues:
        raise ValueError(
            "Split inviável: cada Estrato de magnitude exige ao menos 1 Evento "
            "no treino e 1 no teste; problemas encontrados: "
            + "; ".join(issues)
            + "."
        )


def _exact_objectives_from_x(
    topology: _EventTopology,
    target_ratio: Fraction,
    x_bin: np.ndarray,
) -> tuple[Fraction, ...]:
    r_devs: list[Fraction] = []
    e_devs: list[Fraction] = []
    for s_idx in range(4):
        mask = (topology.event_strata == s_idx) & (x_bin == 1)
        r_s = int(topology.event_record_counts[mask].sum())
        e_s = int(mask.sum())
        r_devs.append(
            abs(Fraction(r_s, topology.stratum_record_totals[s_idx]) - target_ratio)
        )
        e_devs.append(
            abs(Fraction(e_s, topology.stratum_event_totals[s_idx]) - target_ratio)
        )

    r_tot = int(topology.event_record_counts[x_bin == 1].sum())
    e_tot = int(x_bin.sum())
    return (
        max(r_devs),
        sum(r_devs),
        abs(Fraction(r_tot, topology.total_records) - target_ratio),
        max(e_devs),
        sum(e_devs),
        abs(Fraction(e_tot, len(topology.event_ids)) - target_ratio),
    )


def _verify_candidate_constraints(
    topology: _EventTopology,
    x_bin: np.ndarray,
    *,
    fixed_assignments: dict[int, int] | None = None,
) -> bool:
    if fixed_assignments:
        for ev_idx, val in fixed_assignments.items():
            if int(x_bin[ev_idx]) != int(val):
                return False
    for ev_indices in topology.station_event_indices:
        if int(x_bin[ev_indices].sum()) >= len(ev_indices):
            return False
    for s_idx in range(4):
        e_s = int(((topology.event_strata == s_idx) & (x_bin == 1)).sum())
        if e_s < 1 or e_s > topology.stratum_event_totals[s_idx] - 1:
            return False
    if not any(int(x_bin[idx]) == 0 for idx in topology.min_event_indices):
        return False
    if not any(int(x_bin[idx]) == 0 for idx in topology.max_event_indices):
        return False
    return True


def _append_abs_deviation_rows(
    rows: list[np.ndarray],
    lbs: list[float],
    ubs: list[float],
    *,
    n_vars: int,
    event_indices: np.ndarray,
    weights: np.ndarray,
    dev_idx: int,
    rhs_scaled: int,
    max_idx: int | None = None,
) -> None:
    """Lineariza |sum(weights_e * x_e) - rhs_scaled| <= d_{dev_idx} (e d <= d_{max_idx})."""
    r_pos = np.zeros(n_vars, dtype=float)
    r_pos[event_indices] = weights
    r_pos[dev_idx] = -1.0
    rows.append(r_pos)
    lbs.append(-np.inf)
    ubs.append(float(rhs_scaled))

    r_neg = np.zeros(n_vars, dtype=float)
    r_neg[event_indices] = -weights
    r_neg[dev_idx] = -1.0
    rows.append(r_neg)
    lbs.append(-np.inf)
    ubs.append(float(-rhs_scaled))

    if max_idx is not None:
        r_max = np.zeros(n_vars, dtype=float)
        r_max[dev_idx] = 1.0
        r_max[max_idx] = -1.0
        rows.append(r_max)
        lbs.append(-np.inf)
        ubs.append(0.0)


def _build_milp_components(
    topology: _EventTopology,
    target_ratio: Fraction,
) -> tuple[_MilpState, list[_StageSpec]]:
    n_events = len(topology.event_ids)
    scale_r = math.lcm(target_ratio.denominator, *topology.stratum_record_totals)
    scale_r_tot = math.lcm(target_ratio.denominator, topology.total_records)
    scale_e = math.lcm(target_ratio.denominator, *topology.stratum_event_totals)
    scale_e_tot = math.lcm(target_ratio.denominator, n_events)

    max_scale = max(scale_r, scale_r_tot, scale_e, scale_e_tot)
    if max_scale > MAX_SAFE_INT_SCALE:
        raise RuntimeError(
            f"Escala inteira ({max_scale}) excede o limite numérico seguro "
            f"({MAX_SAFE_INT_SCALE}) para certificação exata."
        )

    idx_rec_dev = n_events
    idx_rec_max = n_events + 4
    idx_rec_tot = n_events + 5
    idx_ev_dev = n_events + 6
    idx_ev_max = n_events + 10
    idx_ev_tot = n_events + 11
    n_vars = n_events + 12

    rows: list[np.ndarray] = []
    lbs: list[float] = []
    ubs: list[float] = []

    # 1. Cobertura de estações conhecidas
    for ev_indices in topology.station_event_indices:
        row = np.zeros(n_vars, dtype=float)
        row[ev_indices] = 1.0
        rows.append(row)
        lbs.append(-np.inf)
        ubs.append(float(len(ev_indices) - 1))

    # 2. Ao menos 1 Evento por estrato em treino e teste
    for s_idx in range(4):
        idxs = np.where(topology.event_strata == s_idx)[0]
        row = np.zeros(n_vars, dtype=float)
        row[idxs] = 1.0
        rows.append(row)
        lbs.append(1.0)
        ubs.append(float(topology.stratum_event_totals[s_idx] - 1))

    # 2b. Cobertura de extremos da Magnitude da análise no treino pré-LOF
    # Ao menos 1 Evento de E_min e ao menos 1 Evento de E_max devem permanecer no treino (x_e = 0).
    for extreme_indices in (topology.min_event_indices, topology.max_event_indices):
        row = np.zeros(n_vars, dtype=float)
        row[extreme_indices] = 1.0
        rows.append(row)
        lbs.append(-np.inf)
        ubs.append(float(len(extreme_indices) - 1))

    # 3. Desvios de Registros por estrato (unidade 1 / scale_r)
    rhs_r = (scale_r // target_ratio.denominator) * target_ratio.numerator
    for s_idx in range(4):
        coef = scale_r // topology.stratum_record_totals[s_idx]
        idxs = np.where(topology.event_strata == s_idx)[0]
        _append_abs_deviation_rows(
            rows,
            lbs,
            ubs,
            n_vars=n_vars,
            event_indices=idxs,
            weights=topology.event_record_counts[idxs].astype(float) * coef,
            dev_idx=idx_rec_dev + s_idx,
            rhs_scaled=rhs_r,
            max_idx=idx_rec_max,
        )

    # 4. Desvio total de Registros (unidade 1 / scale_r_tot)
    coef_rt = scale_r_tot // topology.total_records
    rhs_rt = (scale_r_tot // target_ratio.denominator) * target_ratio.numerator
    _append_abs_deviation_rows(
        rows,
        lbs,
        ubs,
        n_vars=n_vars,
        event_indices=np.arange(n_events),
        weights=topology.event_record_counts.astype(float) * coef_rt,
        dev_idx=idx_rec_tot,
        rhs_scaled=rhs_rt,
    )

    # 5. Desvios de Eventos por estrato (unidade 1 / scale_e)
    rhs_e = (scale_e // target_ratio.denominator) * target_ratio.numerator
    for s_idx in range(4):
        coef = scale_e // topology.stratum_event_totals[s_idx]
        idxs = np.where(topology.event_strata == s_idx)[0]
        _append_abs_deviation_rows(
            rows,
            lbs,
            ubs,
            n_vars=n_vars,
            event_indices=idxs,
            weights=np.full(len(idxs), float(coef), dtype=float),
            dev_idx=idx_ev_dev + s_idx,
            rhs_scaled=rhs_e,
            max_idx=idx_ev_max,
        )

    # 6. Desvio total de Eventos (unidade 1 / scale_e_tot)
    coef_et = scale_e_tot // n_events
    rhs_et = (scale_e_tot // target_ratio.denominator) * target_ratio.numerator
    _append_abs_deviation_rows(
        rows,
        lbs,
        ubs,
        n_vars=n_vars,
        event_indices=np.arange(n_events),
        weights=np.full(n_events, float(coef_et), dtype=float),
        dev_idx=idx_ev_tot,
        rhs_scaled=rhs_et,
    )

    integrality = np.ones(n_vars, dtype=int)
    lb = np.zeros(n_vars, dtype=float)
    ub = np.full(n_vars, np.inf, dtype=float)
    ub[:n_events] = 1.0

    def _unit_vec(idx: int) -> np.ndarray:
        vec = np.zeros(n_vars, dtype=float)
        vec[idx] = 1.0
        return vec

    def _sum_vec(start_idx: int) -> np.ndarray:
        vec = np.zeros(n_vars, dtype=float)
        vec[start_idx : start_idx + 4] = 1.0
        return vec

    stages = [
        _StageSpec("max_record_stratum_dev", _unit_vec(idx_rec_max), scale_r, "var", idx_rec_max),
        _StageSpec("sum_record_stratum_dev", _sum_vec(idx_rec_dev), scale_r, "row"),
        _StageSpec("total_record_dev", _unit_vec(idx_rec_tot), scale_r_tot, "var", idx_rec_tot),
        _StageSpec("max_event_stratum_dev", _unit_vec(idx_ev_max), scale_e, "var", idx_ev_max),
        _StageSpec("sum_event_stratum_dev", _sum_vec(idx_ev_dev), scale_e, "row"),
        _StageSpec("total_event_dev", _unit_vec(idx_ev_tot), scale_e_tot, "var", idx_ev_tot),
    ]
    state = _MilpState(rows=rows, lbs=lbs, ubs=ubs, integrality=integrality, lb=lb, ub=ub)
    return state, stages


def _run_milp(
    c_vec: np.ndarray,
    integrality: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    A: np.ndarray,
    lbs: np.ndarray,
    ubs: np.ndarray,
) -> Any:
    if milp is None or Bounds is None or LinearConstraint is None:
        raise RuntimeError(
            "Solver MILP indisponível: 'scipy.optimize.milp' não pôde ser carregado."
        )
    return milp(
        c=c_vec,
        integrality=integrality,
        bounds=Bounds(lb=lb, ub=ub),
        constraints=LinearConstraint(A, lb=lbs, ub=ubs),
        options={"mip_rel_gap": 0.0},
    )


def _extract_certified_binary(
    res: Any,
    topology: _EventTopology,
    q: Fraction,
    *,
    prior_optima: list[Fraction],
    fixed_assignments: dict[int, int] | None = None,
) -> tuple[np.ndarray, tuple[Fraction, ...]]:
    n_events = len(topology.event_ids)
    raw_x = np.asarray(res.x[:n_events], dtype=float)
    x_bin = np.rint(raw_x).astype(int)
    if not np.all(np.abs(raw_x - x_bin) <= INTEGRALITY_TOLERANCE):
        raise RuntimeError(
            "Solver retornou solução não binária fora da tolerância de integralidade."
        )
    if not _verify_candidate_constraints(
        topology, x_bin, fixed_assignments=fixed_assignments
    ):
        raise RuntimeError(
            "Candidato retornado pelo solver viola restrições de cobertura, "
            "estratos ou atribuições fixadas."
        )
    exact_vec = _exact_objectives_from_x(topology, q, x_bin)
    for idx, prev_opt in enumerate(prior_optima):
        if exact_vec[idx] != prev_opt:
            raise RuntimeError(
                f"Candidato violou o ótimo preservado da etapa {idx + 1} "
                f"({exact_vec[idx]} != {prev_opt})."
            )
    return x_bin, exact_vec


def _solve_and_certify_stage(
    stage_idx: int,
    stage: _StageSpec,
    topology: _EventTopology,
    target_ratio: Fraction,
    *,
    state: _MilpState,
    A: np.ndarray,
    lbs: np.ndarray,
    ubs: np.ndarray,
    prior_optima: list[Fraction],
) -> tuple[np.ndarray, Fraction, dict[str, Any]] | None:
    res = _run_milp(
        stage.c_vec, state.integrality, state.lb, state.ub, A, lbs, ubs
    )
    if res.status == 2:
        return None
    if res.status != 0 or not res.success or res.x is None:
        raise RuntimeError(
            f"Solver MILP falhou na etapa {stage_idx + 1} ({stage.criterion}) "
            f"(status={res.status}, message={getattr(res, 'message', None)!r})."
        )

    x_bin, exact_vec = _extract_certified_binary(
        res, topology, target_ratio, prior_optima=prior_optima
    )
    exact_frac = exact_vec[stage_idx]
    scaled_rational = exact_frac * stage.scale
    if scaled_rational.denominator != 1:
        raise RuntimeError(
            f"Valor racional {exact_frac} não pertence à grade inteira da escala {stage.scale}."
        )
    scaled_val = int(scaled_rational.numerator)

    dual_bound = getattr(res, "mip_dual_bound", None)
    if (
        dual_bound is None
        or isinstance(dual_bound, bool)
        or not isinstance(dual_bound, (int, float, np.floating, np.integer))
        or not np.isfinite(float(dual_bound))
    ):
        raise RuntimeError(
            f"Solver não forneceu dual bound finito para certificar a etapa "
            f"{stage_idx + 1} ({stage.criterion})."
        )

    dual_f = float(dual_bound)
    # Na grade inteira de escala M, qualquer solução viável estritamente melhor
    # teria valor <= scaled_val - 1; um dual bound acima de (scaled_val - 1) + margem
    # exclui numericamente a existência de qualquer solução inteira inferior.
    margin_achieved = dual_f - float(scaled_val - 1)
    if margin_achieved <= CERT_SAFETY_MARGIN:
        raise RuntimeError(
            f"Etapa {stage_idx + 1} ({stage.criterion}) sem certificação de ótimo "
            f"pela granularidade: scaled={scaled_val}, dual_bound={dual_f}, "
            f"margem={margin_achieved} <= {CERT_SAFETY_MARGIN}."
        )

    evidence = {
        "stage": stage_idx + 1,
        "criterion": stage.criterion,
        "rational_value": _fraction_payload(exact_frac),
        "float_value": float(exact_frac),
        "integer_scale": int(stage.scale),
        "scaled_candidate_value": scaled_val,
        "dual_bound": dual_f,
        "certification_margin": float(margin_achieved),
        "required_margin": float(CERT_SAFETY_MARGIN),
        "certified": True,
    }
    return x_bin, exact_frac, evidence


def _validate_invariants(
    eligible_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    magnitude_envelope: dict[str, Any],
    exact_objectives: tuple[Fraction, ...],
    certified_optima: list[Fraction],
) -> dict[str, Any]:
    eligible_rids = set(eligible_df["record_id"].astype(str).str.strip())
    train_rids = set(train_df["record_id"].astype(str).str.strip())
    test_rids = set(test_df["record_id"].astype(str).str.strip())

    train_events = set(train_df["seismic_id"].astype(str).str.strip())
    test_events = set(test_df["seismic_id"].astype(str).str.strip())

    train_stations = set(train_df["station_key"].astype(str).str.strip())
    test_stations = set(test_df["station_key"].astype(str).str.strip())

    train_mws = pd.to_numeric(
        train_df[config.ANALYSIS_MAGNITUDE_COLUMN]
    ).to_numpy(dtype=float)
    test_mws = pd.to_numeric(
        test_df[config.ANALYSIS_MAGNITUDE_COLUMN]
    ).to_numpy(dtype=float)
    train_strata = {_assign_stratum_index(float(v)) for v in train_mws}
    test_strata = {_assign_stratum_index(float(v)) for v in test_mws}

    test_mw_within_train_envelope = bool(
        magnitude_envelope["train_pre_lof_min_mw"] <= magnitude_envelope["test_min_mw"]
        and magnitude_envelope["test_max_mw"] <= magnitude_envelope["train_pre_lof_max_mw"]
        and bool(set(magnitude_envelope["min_event_ids"]) & train_events)
        and bool(set(magnitude_envelope["max_event_ids"]) & train_events)
    )

    checks = {
        "events_disjoint": train_events.isdisjoint(test_events),
        "records_disjoint": train_rids.isdisjoint(test_rids),
        "records_preserve_eligible": (train_rids | test_rids) == eligible_rids,
        "all_strata_represented_in_train": train_strata == {0, 1, 2, 3},
        "all_strata_represented_in_test": test_strata == {0, 1, 2, 3},
        "test_stations_subset_of_train": test_stations.issubset(train_stations),
        "test_mw_within_train_envelope": test_mw_within_train_envelope,
        "objectives_verified_rational": list(exact_objectives) == certified_optima,
    }
    checks["all_passed"] = all(checks.values())
    if not checks["all_passed"]:
        raise RuntimeError(f"Invariante(s) do split violada(s): {checks}.")
    return checks


def _apply_no_good_cuts(
    state: _MilpState,
    topology: _EventTopology,
    excluded_test_event_sets: Sequence[frozenset[str]],
) -> None:
    """Adiciona cortes de exclusão (*no-good cuts*) ao MILP para impedir repetição de partições.

    Para cada conjunto ``S``, ``sum_{e in S} x_e - sum_{e not in S} x_e <= |S| - 1``
    é violada apenas quando ``x_e == 1`` para todo ``e in S`` e ``x_e == 0`` fora de ``S``.
    """
    n_events = len(topology.event_ids)
    n_vars = len(state.integrality)
    event_to_idx = {ev: idx for idx, ev in enumerate(topology.event_ids)}

    for raw_set in excluded_test_event_sets:
        excl_set = frozenset(str(ev).strip() for ev in raw_set)
        unknown = sorted(ev for ev in excl_set if ev not in event_to_idx)
        if unknown:
            raise ValueError(
                "Conjunto de exclusão contém Evento(s) ausente(s) da população elegível: "
                f"{unknown}."
            )
        row = np.zeros(n_vars, dtype=float)
        row[:n_events] = -1.0
        for ev in excl_set:
            row[event_to_idx[ev]] = 1.0
        state.rows.append(row)
        state.lbs.append(-np.inf)
        state.ubs.append(float(len(excl_set) - 1))


def split_events_known_stations(
    eligible_df: pd.DataFrame,
    *,
    target_test_ratio: float = 0.2,
    random_state: int = 42,
    excluded_test_event_sets: Sequence[frozenset[str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Divide Eventos indivisíveis entre treino e teste com estratificação por Mw GCMT.

    Exige ao menos um Evento de cada um dos quatro Estratos de magnitude
    (``<= 6,08``, ``(6,08, 6,5]``, ``(6,5, 7,2]``, ``> 7,2``) em cada partição,
    garante que toda estação do teste possua histórico no treino e retém ao menos
    um Evento no mínimo e um no máximo global de ``gcmt_mw`` no treino pré-LOF.
    Minimiza seis critérios lexicográficos de desvio absoluto em relação à fração
    alvo racional ``q`` (primeiro Registros, depois Eventos) com certificação por
    granularidade inteira exata, e desempata ordenando ``seismic_id``
    lexicograficamente, permutando com ``numpy.random.PCG64(random_state)`` e
    preferindo sucessivamente treino quando os seis ótimos são preservados.

    Parâmetros
    ----------
    eligible_df:
        DataFrame da população elegível pré-LOF contendo ``record_id``,
        ``seismic_id``, ``station_key`` e a coluna ``config.ANALYSIS_MAGNITUDE_COLUMN``.
    target_test_ratio:
        Proporção alvo de Registros e Eventos no teste (padrão: ``0.2``),
        interpretada como racional decimal canônico (``1/5`` para ``0.2``).
    random_state:
        Semente inteira não negativa usada com ``numpy.random.PCG64`` para
        ordenar os Eventos no desempate determinístico (padrão: ``42``).
    excluded_test_event_sets:
        Sequência opcional de ``frozenset[str]`` com conjuntos de ``seismic_id``
        de teste a excluir via *no-good cuts* lineares no MILP.

    Retorno
    -------
    tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]
        ``(train_pre_lof_df, test_df, split_info)``.

    Exceções
    --------
    ValueError
        Quando a entrada, identificadores, magnitudes ou parâmetros são inválidos,
        quando algum estrato está vazio ou possui apenas 1 Evento, quando algum
        conjunto de exclusão referencia Evento inexistente, ou quando não
        existe solução viável satisfazendo estratos e cobertura de estações.
    RuntimeError
        Quando o solver MILP está indisponível, excede a escala segura, falha
        operacionalmente, não certifica o ótimo global pela granularidade, ou
        quando não existem partições viáveis distintas após aplicar os
        ``excluded_test_event_sets``.
    """
    resolved_mag_col = config.ANALYSIS_MAGNITUDE_COLUMN
    target_ratio = _validate_split_inputs(
        eligible_df,
        magnitude_col=resolved_mag_col,
        target_test_ratio=target_test_ratio,
        random_state=random_state,
    )

    topology = _build_topology(eligible_df, magnitude_col=resolved_mag_col)
    _check_stratum_feasibility(topology)

    state, stages = _build_milp_components(topology, target_ratio)
    n_events = len(topology.event_ids)
    n_vars = len(state.integrality)

    excluded_sets = list(excluded_test_event_sets or [])
    if excluded_sets:
        _apply_no_good_cuts(state, topology, excluded_sets)

    certified_optima: list[Fraction] = []
    optimization_evidence: list[dict[str, Any]] = []

    for stage_idx, stage in enumerate(stages):
        A_mat = np.vstack(state.rows)
        lbs_arr = np.array(state.lbs, dtype=float)
        ubs_arr = np.array(state.ubs, dtype=float)
        solved = _solve_and_certify_stage(
            stage_idx,
            stage,
            topology,
            target_ratio,
            state=state,
            A=A_mat,
            lbs=lbs_arr,
            ubs=ubs_arr,
            prior_optima=certified_optima,
        )
        if solved is None:
            if excluded_sets:
                raise RuntimeError(
                    "Não existem partições viáveis distintas suficientes sob as "
                    "restrições duras do protocolo MILP após excluir "
                    f"{len(excluded_sets)} partição(ões) anterior(es)."
                )
            raise ValueError(
                "Split inviável: nenhuma combinação de Eventos satisfaz "
                "simultaneamente a cobertura de estações conhecidas no treino, "
                "a representação mínima de 1 Evento por Estrato de magnitude em "
                "cada partição e a permanência de ao menos 1 Evento de mínimo "
                f"({resolved_mag_col}={topology.min_mw}, eventos={topology.min_event_ids}) "
                "e de máximo "
                f"({resolved_mag_col}={topology.max_mw}, eventos={topology.max_event_ids}) "
                "no treino pré-LOF."
            )
        _, exact_frac, evidence = solved
        certified_optima.append(exact_frac)
        optimization_evidence.append(evidence)

        scaled_val = evidence["scaled_candidate_value"]
        if stage.bound_mode == "var" and stage.var_idx is not None:
            state.ub[stage.var_idx] = float(scaled_val)
        else:
            state.rows.append(stage.c_vec.copy())
            state.lbs.append(-np.inf)
            state.ubs.append(float(scaled_val))

    # Desempate canônico: permutar seismic_id ordenados via PCG64 e preferir treino (x_e = 0)
    rng = np.random.Generator(np.random.PCG64(int(random_state)))
    permuted_indices = rng.permutation(n_events).tolist()
    fixed: dict[int, int] = {}
    A_tie = np.vstack(state.rows)
    lbs_tie = np.array(state.lbs, dtype=float)
    ubs_tie = np.array(state.ubs, dtype=float)
    zero_c = np.zeros(n_vars, dtype=float)

    for ev_idx in permuted_indices:
        cand_lb = state.lb.copy()
        cand_ub = state.ub.copy()
        for f_idx, f_val in fixed.items():
            cand_lb[f_idx] = float(f_val)
            cand_ub[f_idx] = float(f_val)
        cand_lb[ev_idx] = 0.0
        cand_ub[ev_idx] = 0.0

        probe = _run_milp(
            zero_c, state.integrality, cand_lb, cand_ub, A_tie, lbs_tie, ubs_tie
        )
        if probe.status == 2:
            fixed[ev_idx] = 1
        elif probe.status == 0 and probe.success and probe.x is not None:
            _extract_certified_binary(
                probe,
                topology,
                target_ratio,
                prior_optima=certified_optima,
                fixed_assignments={**fixed, ev_idx: 0},
            )
            fixed[ev_idx] = 0
        else:
            raise RuntimeError(
                "Falha operacional do solver durante o desempate para o Evento "
                f"'{topology.event_ids[ev_idx]}' "
                f"(status={probe.status}, message={getattr(probe, 'message', None)!r})."
            )

    final_x = np.array([fixed[idx] for idx in range(n_events)], dtype=int)
    if not _verify_candidate_constraints(topology, final_x):
        raise RuntimeError(
            "Falha operacional no desempate: solução final viola restrições de "
            "cobertura ou estratos."
        )
    exact_final_objectives = _exact_objectives_from_x(topology, target_ratio, final_x)
    if list(exact_final_objectives) != certified_optima:
        raise RuntimeError(
            "Falha operacional no desempate: solução final não preservou os "
            "seis ótimos certificados."
        )

    test_event_ids = sorted(
        topology.event_ids[idx] for idx in range(n_events) if final_x[idx] == 1
    )
    train_event_ids = sorted(
        topology.event_ids[idx] for idx in range(n_events) if final_x[idx] == 0
    )

    test_event_set = set(test_event_ids)
    is_test = eligible_df["seismic_id"].astype(str).str.strip().isin(test_event_set)
    train_pre_lof_df = (
        eligible_df.loc[~is_test]
        .sort_values("record_id", kind="mergesort")
        .reset_index(drop=True)
    )
    test_df = (
        eligible_df.loc[is_test]
        .sort_values("record_id", kind="mergesort")
        .reset_index(drop=True)
    )

    magnitude_envelope = {
        "policy": MAGNITUDE_ENVELOPE_POLICY,
        "magnitude_column": resolved_mag_col,
        "eligible_min_mw": float(topology.min_mw),
        "eligible_max_mw": float(topology.max_mw),
        "min_event_ids": list(topology.min_event_ids),
        "max_event_ids": list(topology.max_event_ids),
        "train_pre_lof_min_mw": float(
            pd.to_numeric(train_pre_lof_df[resolved_mag_col]).min()
        ),
        "train_pre_lof_max_mw": float(
            pd.to_numeric(train_pre_lof_df[resolved_mag_col]).max()
        ),
        "test_min_mw": float(pd.to_numeric(test_df[resolved_mag_col]).min()),
        "test_max_mw": float(pd.to_numeric(test_df[resolved_mag_col]).max()),
    }

    invariants = _validate_invariants(
        eligible_df,
        train_pre_lof_df,
        test_df,
        magnitude_envelope=magnitude_envelope,
        exact_objectives=exact_final_objectives,
        certified_optima=certified_optima,
    )

    train_record_ids = sorted(
        train_pre_lof_df["record_id"].astype(str).str.strip().tolist()
    )
    test_record_ids = sorted(
        test_df["record_id"].astype(str).str.strip().tolist()
    )
    train_stations = sorted(
        train_pre_lof_df["station_key"].astype(str).str.strip().unique().tolist()
    )
    test_stations = sorted(
        test_df["station_key"].astype(str).str.strip().unique().tolist()
    )

    train_rec_total = len(train_record_ids)
    test_rec_total = len(test_record_ids)
    train_ev_total = len(train_event_ids)
    test_ev_total = len(test_event_ids)

    strata_diag: dict[str, Any] = {}
    for s_idx, spec in enumerate(MAGNITUDE_STRATA):
        s_id = spec["stratum_id"]
        r_elig = topology.stratum_record_totals[s_idx]
        e_elig = topology.stratum_event_totals[s_idx]
        mask_test = (topology.event_strata == s_idx) & (final_x == 1)
        r_test = int(topology.event_record_counts[mask_test].sum())
        e_test = int(mask_test.sum())
        r_train = r_elig - r_test
        e_train = e_elig - e_test
        r_dev_frac = abs(Fraction(r_test, r_elig) - target_ratio)
        e_dev_frac = abs(Fraction(e_test, e_elig) - target_ratio)

        strata_diag[s_id] = {
            "stratum_id": s_id,
            "label": spec["label"],
            "eligible": {
                "records": r_elig,
                "events": e_elig,
                "share_records": r_elig / float(topology.total_records),
                "share_events": e_elig / float(n_events),
            },
            "train_pre_lof": {
                "records": r_train,
                "events": e_train,
                "partition_share_records": r_train / float(train_rec_total),
                "partition_share_events": e_train / float(train_ev_total),
            },
            "test": {
                "records": r_test,
                "events": e_test,
                "stratum_test_fraction_records": r_test / float(r_elig),
                "stratum_test_fraction_events": e_test / float(e_elig),
                "target_fraction": float(target_ratio),
                "record_deviation": float(r_dev_frac),
                "event_deviation": float(e_dev_frac),
                "record_deviation_rational": _fraction_payload(r_dev_frac),
                "event_deviation_rational": _fraction_payload(e_dev_frac),
                "partition_share_records": r_test / float(test_rec_total),
                "partition_share_events": e_test / float(test_ev_total),
            },
        }

    objective_vector_rational = [
        {
            "criterion": CRITERIA_HIERARCHY[idx],
            **_fraction_payload(frac),
            "float_value": float(frac),
        }
        for idx, frac in enumerate(exact_final_objectives)
    ]

    split_info: dict[str, Any] = {
        "protocol_id": SPLIT_PROTOCOL_ID,
        "protocol_version": SPLIT_PROTOCOL_VERSION,
        "strata_definitions": [dict(spec) for spec in MAGNITUDE_STRATA],
        "magnitude_envelope": magnitude_envelope,
        "criteria_hierarchy": list(CRITERIA_HIERARCHY),
        "tie_breaker_policy": {
            "order": "sorted_seismic_id_permuted_pcg64",
            "preference": "train_if_optima_preserved",
            "random_state": int(random_state),
        },
        "numerical_controls": {
            "target_interpretation": "canonical_decimal_rational",
            "certification_method": "exact_integer_lcm_grid_with_dual_bound",
            "max_safe_int_scale": MAX_SAFE_INT_SCALE,
            "dual_bound_safety_margin": CERT_SAFETY_MARGIN,
            "integrality_tolerance": INTEGRALITY_TOLERANCE,
            "mip_rel_gap": 0.0,
        },
        "target_test_ratio": float(target_test_ratio),
        "target_test_ratio_rational": _fraction_payload(target_ratio),
        "achieved_test_record_ratio": test_rec_total / float(topology.total_records),
        "achieved_test_event_ratio": test_ev_total / float(n_events),
        "random_state": int(random_state),
        "objective_vector": [float(f) for f in exact_final_objectives],
        "objective_vector_rational": objective_vector_rational,
        "optimization_evidence": optimization_evidence,
        "strata": strata_diag,
        "train_event_ids": train_event_ids,
        "test_event_ids": test_event_ids,
        "train_record_ids": train_record_ids,
        "test_record_ids": test_record_ids,
        "train_stations": train_stations,
        "test_stations": test_stations,
        "counts": {
            "train_events": train_ev_total,
            "test_events": test_ev_total,
            "train_records": train_rec_total,
            "test_records": test_rec_total,
            "train_stations": len(train_stations),
            "test_stations": len(test_stations),
            "train_only_stations": len(set(train_stations) - set(test_stations)),
        },
        "invariants": invariants,
    }
    return train_pre_lof_df, test_df, split_info
