"""Split determinístico por Evento com cobertura de estações conhecidas.

Este módulo resolve a partição treino/teste sobre a população elegível pré-LOF,
mantendo Eventos indivisíveis por ``seismic_id``, fixando a quantidade de
Eventos de teste, minimizando o desvio absoluto para a proporção alvo de
Registros e garantindo que toda estação presente no teste possua histórico no
treino.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

try:
    from scipy.optimize import Bounds, LinearConstraint, milp
except ImportError:  # pragma: no cover - testado via monkeypatch quando indisponível
    Bounds = None
    LinearConstraint = None
    milp = None


@dataclass(frozen=True)
class _EventTopology:
    """Representação canônica da topologia Evento-estação para o solver."""

    event_ids: list[str]
    event_record_counts: np.ndarray
    station_keys: list[str]
    station_event_indices: list[list[int]]
    total_records: int


def _validate_split_inputs(
    eligible_df: pd.DataFrame,
    *,
    test_event_count: int,
    target_test_ratio: float,
    random_state: int,
) -> None:
    if eligible_df.empty:
        raise ValueError("A população elegível para o split não pode estar vazia.")

    required_cols = {"record_id", "seismic_id", "station_key"}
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

    if eligible_df["record_id"].astype(str).duplicated().any():
        raise ValueError("Identificadores 'record_id' duplicados na entrada do split.")

    if isinstance(test_event_count, bool) or not isinstance(test_event_count, int):
        raise ValueError(
            f"'test_event_count' deve ser um inteiro positivo; recebido {test_event_count!r}."
        )
    if test_event_count <= 0:
        raise ValueError(
            f"'test_event_count' deve ser >= 1; recebido {test_event_count}."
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

    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise ValueError(
            f"'random_state' deve ser um inteiro; recebido {random_state!r}."
        )


def _build_topology(eligible_df: pd.DataFrame) -> _EventTopology:
    df_ids = pd.DataFrame(
        {
            "seismic_id": eligible_df["seismic_id"].astype(str).str.strip(),
            "station_key": eligible_df["station_key"].astype(str).str.strip(),
        }
    )
    event_ids = sorted(df_ids["seismic_id"].unique().tolist())
    event_to_idx = {ev: idx for idx, ev in enumerate(event_ids)}

    counts_series = df_ids.groupby("seismic_id", sort=True).size()
    event_record_counts = np.array(
        [int(counts_series[ev]) for ev in event_ids], dtype=float
    )

    station_keys = sorted(df_ids["station_key"].unique().tolist())
    station_groups = df_ids.groupby("station_key", sort=True)["seismic_id"].unique()
    station_event_indices = [
        sorted(event_to_idx[ev] for ev in station_groups[sta])
        for sta in station_keys
    ]

    return _EventTopology(
        event_ids=event_ids,
        event_record_counts=event_record_counts,
        station_keys=station_keys,
        station_event_indices=station_event_indices,
        total_records=int(len(df_ids)),
    )


def _solve_milp(
    topology: _EventTopology,
    *,
    test_event_count: int,
    target_records: float,
    fixed_assignments: dict[int, int] | None = None,
    optimum_upper_bound: float | None = None,
) -> tuple[np.ndarray, float] | None:
    """Resolve o MILP de seleção binária de Eventos com comprovação de ótimo.

    Retorna ``(x_binary, objective_value)`` quando há ótimo comprovado, ``None``
    quando o problema é inviável, e levanta ``RuntimeError`` se o solver não
    estiver disponível ou encerrar sem comprovar inviabilidade nem ótimo.
    """
    if milp is None or Bounds is None or LinearConstraint is None:
        raise RuntimeError(
            "Solver MILP indisponível: 'scipy.optimize.milp' não pôde ser carregado."
        )

    n_events = len(topology.event_ids)
    n_vars = n_events + 1  # x_0..x_{E-1} binárias + d >= 0 (desvio absoluto)
    d_idx = n_events

    c = np.zeros(n_vars, dtype=float)
    c[d_idx] = 1.0

    integrality = np.ones(n_vars, dtype=int)
    integrality[d_idx] = 0

    lb = np.zeros(n_vars, dtype=float)
    ub = np.ones(n_vars, dtype=float)
    ub[d_idx] = np.inf
    if optimum_upper_bound is not None:
        ub[d_idx] = float(optimum_upper_bound)

    if fixed_assignments:
        for ev_idx, val in fixed_assignments.items():
            lb[ev_idx] = float(val)
            ub[ev_idx] = float(val)

    rows: list[np.ndarray] = []
    l_bounds: list[float] = []
    u_bounds: list[float] = []

    # 1. Quantidade exata de Eventos de teste: sum(x_e) == test_event_count
    row_count = np.zeros(n_vars, dtype=float)
    row_count[:n_events] = 1.0
    rows.append(row_count)
    l_bounds.append(float(test_event_count))
    u_bounds.append(float(test_event_count))

    # 2. Linearização do desvio absoluto:
    #    sum(n_e * x_e) - d <= target_records
    #   -sum(n_e * x_e) - d <= -target_records
    row_pos = np.zeros(n_vars, dtype=float)
    row_pos[:n_events] = topology.event_record_counts
    row_pos[d_idx] = -1.0
    rows.append(row_pos)
    l_bounds.append(-np.inf)
    u_bounds.append(float(target_records))

    row_neg = np.zeros(n_vars, dtype=float)
    row_neg[:n_events] = -topology.event_record_counts
    row_neg[d_idx] = -1.0
    rows.append(row_neg)
    l_bounds.append(-np.inf)
    u_bounds.append(-float(target_records))

    # 3. Cobertura de estações conhecidas:
    #    para cada estação s, sum_{e in E_s} x_e <= |E_s| - 1
    for ev_indices in topology.station_event_indices:
        row_sta = np.zeros(n_vars, dtype=float)
        row_sta[ev_indices] = 1.0
        rows.append(row_sta)
        l_bounds.append(-np.inf)
        u_bounds.append(float(len(ev_indices) - 1))

    A = np.vstack(rows)
    constraints = LinearConstraint(A, lb=np.array(l_bounds), ub=np.array(u_bounds))
    bounds = Bounds(lb=lb, ub=ub)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"mip_rel_gap": 0.0},
    )

    if res.status == 2:  # Infeasible
        return None
    if res.status != 0 or not res.success or res.x is None:
        raise RuntimeError(
            "Solver MILP falhou ou não comprovou o ótimo global "
            f"(status={res.status}, message={res.message!r})."
        )

    x_bin = np.rint(res.x[:n_events]).astype(int)
    obj_val = float(
        abs(float(np.dot(topology.event_record_counts, x_bin)) - target_records)
    )
    return x_bin, obj_val


def _validate_invariants(
    eligible_df: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    test_event_count: int,
) -> dict[str, Any]:
    eligible_rids = set(eligible_df["record_id"].astype(str).str.strip())
    train_rids = set(train_df["record_id"].astype(str).str.strip())
    test_rids = set(test_df["record_id"].astype(str).str.strip())

    train_events = set(train_df["seismic_id"].astype(str).str.strip())
    test_events = set(test_df["seismic_id"].astype(str).str.strip())

    train_stations = set(train_df["station_key"].astype(str).str.strip())
    test_stations = set(test_df["station_key"].astype(str).str.strip())

    checks = {
        "events_disjoint": train_events.isdisjoint(test_events),
        "records_disjoint": train_rids.isdisjoint(test_rids),
        "records_preserve_eligible": (train_rids | test_rids) == eligible_rids,
        "test_event_count_exact": len(test_events) == test_event_count,
        "test_stations_subset_of_train": test_stations.issubset(train_stations),
    }
    checks["all_passed"] = all(checks.values())
    if not checks["all_passed"]:
        raise RuntimeError(
            f"Invariante(s) do split violada(s): {checks}."
        )
    return checks


def split_events_known_stations(
    eligible_df: pd.DataFrame,
    *,
    test_event_count: int = 13,
    target_test_ratio: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Divide Eventos indivisíveis entre treino e teste com estações conhecidas.

    Resolve primeiro o ótimo global do desvio absoluto para ``target_test_ratio``
    com ``test_event_count`` Eventos no teste e cobertura de estações no treino.
    Em seguida, desempata ordenando os ``seismic_id`` lexicograficamente,
    permutando essa ordem com ``numpy.random.PCG64(random_state)`` e fixando
    sucessivamente cada Evento no treino quando ainda existir solução com o
    mesmo ótimo primário e todas as restrições satisfeitas.

    Parâmetros
    ----------
    eligible_df:
        DataFrame da população elegível pré-LOF contendo ``record_id``,
        ``seismic_id`` e ``station_key``.
    test_event_count:
        Quantidade exata de Eventos atribuídos ao teste (padrão: 13).
    target_test_ratio:
        Proporção alvo de Registros no teste (padrão: 0.2).
    random_state:
        Semente experimental usada com ``numpy.random.PCG64`` para ordenar
        os Eventos no desempate determinístico (padrão: 42).

    Retorno
    -------
    tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]
        ``(train_pre_lof_df, test_df, split_info)``.

    Exceções
    --------
    ValueError
        Quando a entrada, identificadores ou parâmetros são inválidos ou quando
        não existe solução viável para as restrições impostas.
    RuntimeError
        Quando o solver MILP está indisponível ou não comprova o ótimo global.
    """
    _validate_split_inputs(
        eligible_df,
        test_event_count=test_event_count,
        target_test_ratio=target_test_ratio,
        random_state=random_state,
    )

    topology = _build_topology(eligible_df)
    n_events = len(topology.event_ids)
    if test_event_count >= n_events:
        raise ValueError(
            f"Split inviável: solicitados {test_event_count} Eventos de teste, "
            f"mas há apenas {n_events} Eventos elegíveis (treino não pode ficar vazio)."
        )

    target_records = float(target_test_ratio) * float(topology.total_records)

    primary = _solve_milp(
        topology,
        test_event_count=test_event_count,
        target_records=target_records,
    )
    if primary is None:
        raise ValueError(
            "Split inviável: nenhuma combinação de "
            f"{test_event_count} Eventos de teste satisfaz a cobertura de "
            "estações conhecidas no treino."
        )

    x_opt, primary_optimum = primary

    # Desempate canônico (Seam 2): permutar os IDs lexicográficos via PCG64 e
    # preferir sucessivamente treino (x_e = 0) quando o ótimo primário se mantém.
    rng = np.random.Generator(np.random.PCG64(int(random_state)))
    permuted_indices = rng.permutation(n_events).tolist()
    fixed: dict[int, int] = {}
    opt_tol = primary_optimum + 1e-7

    for ev_idx in permuted_indices:
        candidate_fixed = {**fixed, ev_idx: 0}
        probe = _solve_milp(
            topology,
            test_event_count=test_event_count,
            target_records=target_records,
            fixed_assignments=candidate_fixed,
            optimum_upper_bound=opt_tol,
        )
        if probe is not None and probe[1] <= opt_tol:
            fixed[ev_idx] = 0
        else:
            fixed[ev_idx] = 1

    final_x = np.array([fixed[idx] for idx in range(n_events)], dtype=int)
    if int(final_x.sum()) != test_event_count:
        raise RuntimeError(
            "Falha operacional no desempate: quantidade de Eventos de teste "
            f"divergiu ({int(final_x.sum())} != {test_event_count})."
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

    invariants = _validate_invariants(
        eligible_df,
        train_pre_lof_df,
        test_df,
        test_event_count=test_event_count,
    )

    train_record_ids = sorted(train_pre_lof_df["record_id"].astype(str).str.strip().tolist())
    test_record_ids = sorted(test_df["record_id"].astype(str).str.strip().tolist())
    train_stations = sorted(train_pre_lof_df["station_key"].astype(str).str.strip().unique().tolist())
    test_stations = sorted(test_df["station_key"].astype(str).str.strip().unique().tolist())

    achieved_ratio = len(test_record_ids) / float(topology.total_records)
    split_info: dict[str, Any] = {
        "train_event_ids": train_event_ids,
        "test_event_ids": test_event_ids,
        "train_record_ids": train_record_ids,
        "test_record_ids": test_record_ids,
        "train_stations": train_stations,
        "test_stations": test_stations,
        "counts": {
            "train_events": len(train_event_ids),
            "test_events": len(test_event_ids),
            "train_records": len(train_record_ids),
            "test_records": len(test_record_ids),
            "train_stations": len(train_stations),
            "test_stations": len(test_stations),
            "train_only_stations": len(set(train_stations) - set(test_stations)),
        },
        "target_test_ratio": float(target_test_ratio),
        "achieved_test_ratio": achieved_ratio,
        "target_test_records": target_records,
        "primary_optimum": primary_optimum,
        "random_state": int(random_state),
        "invariants": invariants,
    }
    return train_pre_lof_df, test_df, split_info
