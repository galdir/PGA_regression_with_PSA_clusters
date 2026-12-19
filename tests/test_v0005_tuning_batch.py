"""Testes de integração para execução em lote (--cluster all) no run_tuning."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import json
import pandas as pd
import pytest

import config
from psa_v2 import CANONICAL_SITE_VARIANT_IDS
from test_v0005_training_tuning import (
    _assert_protocol_summary_stdout,
    _make_training_fixture,
)


class _FakeStudy:
    def __init__(self, best_value: float, best_params: dict[str, Any]):
        self.best_value = best_value
        self.best_params = best_params


def _extract_preprocessor_cols(preprocessor: Any) -> dict[str, list[str]]:
    return {name: list(cols) for name, _, cols in preprocessor.transformers}


@pytest.mark.parametrize("invalid_cluster", ["invalid_cluster", "", None])
def test_run_tuning_flow_rejects_invalid_cluster_before_prepare_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid_cluster: Any,
):
    """Validação antecipada: cluster inválido levanta ValueError antes de prepare_data."""
    import run_tuning

    prepare_called = False

    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        nonlocal prepare_called
        prepare_called = True
        raise AssertionError("prepare_data não deveria ser chamado para cluster inválido.")

    monkeypatch.setattr(run_tuning, "prepare_data", fail_if_called)

    with pytest.raises(ValueError, match="cluster"):
        run_tuning.run_tuning_flow(
            model="rf",
            cluster=invalid_cluster,
            trials=5,
            results_dir=str(tmp_path / "results"),
        )

    assert not prepare_called


def test_run_tuning_flow_cluster_all_executes_all_clusters_in_order_with_parity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """cluster='all' prepara dados uma vez, isola pré-processador e mantém paridade unitária."""
    import run_tuning

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)

    prepare_calls: list[dict[str, Any]] = []
    real_prepare_data = run_tuning.prepare_data

    def spy_prepare_data(*args: Any, **kwargs: Any) -> Any:
        prepare_calls.append({"args": args, "kwargs": kwargs})
        return real_prepare_data(*args, **kwargs)

    monkeypatch.setattr(run_tuning, "prepare_data", spy_prepare_data)

    batch_recorded: list[dict[str, Any]] = []

    def make_tuner(bucket: list[dict[str, Any]]):
        def _tuner(
            X_train: pd.DataFrame,
            y_train: pd.Series,
            groups: pd.Series,
            preprocessor: Any,
            n_trials: int,
            random_state: int,
        ) -> _FakeStudy:
            by_name = _extract_preprocessor_cols(preprocessor)
            cat_cols = by_name.get("cat", [])
            num_cols = by_name.get("num", [])
            extra_num = [c for c in num_cols if c not in config.V2_MODEL_NUM_FEATURES]
            tag = cat_cols[0] if cat_cols else (extra_num[0] if extra_num else "none")
            bucket.append(
                {
                    "tag": tag,
                    "num_cols": num_cols,
                    "cat_cols": cat_cols,
                    "train_ids": set(X_train["record_id"].astype(str)),
                    "groups_name": groups.name,
                    "groups": groups.astype(str).tolist(),
                    "y_values": y_train.tolist(),
                    "n_trials": n_trials,
                    "random_state": random_state,
                }
            )
            return _FakeStudy(-1.15, {"cluster_seen": tag, "n_trials": n_trials, "seed": random_state})

        return _tuner

    batch_dir = tmp_path / "batch_results"
    out_batch = run_tuning.run_tuning_flow(
        model="dnn",
        cluster="all",
        trials=None,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(batch_dir),
        random_state=None,
        tuners={"dnn": make_tuner(batch_recorded)},
    )
    batch_stdout = capsys.readouterr().out

    # 1. prepare_data chamado uma única vez com cluster_col="all"
    assert len(prepare_calls) == 1
    assert prepare_calls[0]["kwargs"]["cluster_col"] == "all"
    assert prepare_calls[0]["kwargs"]["use_v2"] is True

    # 2. Resumo da preparação impresso uma única vez
    _assert_protocol_summary_stdout(batch_stdout)
    assert batch_stdout.count("known_stations_mw_stratified_v3") == 1

    # 3. Execução exatamente nas 10 variantes canônicas (9 PSA + soil_class), sem cenário base
    expected_variants = list(CANONICAL_SITE_VARIANT_IDS)
    assert len(expected_variants) == 10
    assert not (batch_dir / "tuning_results_dnn.json").exists()

    # 4. Contrato de retorno {"prepared", "runs"} na ordem exata
    assert set(out_batch.keys()) == {"prepared", "runs"}
    assert list(out_batch["runs"].keys()) == expected_variants

    # 5. Isolamento do pré-processador, defaults resolvidos e stdout ordenado
    specs = out_batch["prepared"].site_encoding_specs
    last_pos = -1
    for item, vid in zip(batch_recorded, expected_variants):
        spec = specs[vid]
        if spec.is_categorical:
            assert item["num_cols"] == list(config.V2_MODEL_NUM_FEATURES)
            assert item["cat_cols"] == list(spec.feature_cols)
        else:
            assert item["num_cols"] == list(config.V2_MODEL_NUM_FEATURES) + list(spec.feature_cols)
            assert item["cat_cols"] == []
        assert item["groups_name"] == "seismic_id"
        assert item["n_trials"] == 50  # padrão de dnn quando trials=None
        assert item["random_state"] == config.RANDOM_STATE  # padrão quando random_state=None

        run_entry = out_batch["runs"][vid]
        expected_file = batch_dir / f"tuning_results_dnn_{vid}.json"
        assert run_entry["results_file"] == expected_file
        assert expected_file.is_file()

        payload = json.loads(expected_file.read_text(encoding="utf-8"))
        assert payload["objective_metric"] == "neg_log_rmse"
        assert payload["best_score_neg_log_rmse"] == -1.15
        expected_tag = spec.feature_cols[0]
        assert payload["best_params"] == {
            "cluster_seen": expected_tag,
            "n_trials": 50,
            "seed": config.RANDOM_STATE,
        }
        assert run_entry["results"] == payload

        col_pos = batch_stdout.find(vid, last_pos + 1)
        file_pos = batch_stdout.find(str(expected_file), col_pos + 1)
        assert col_pos > last_pos
        assert file_pos > col_pos
        last_pos = file_pos

    # 6. Paridade com execução unitária para uma variante específica
    unit_recorded: list[dict[str, Any]] = []
    unit_dir = tmp_path / "unit_results"
    target_vid = expected_variants[1]
    out_unit = run_tuning.run_tuning_flow(
        model="dnn",
        cluster=target_vid,
        trials=None,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(unit_dir),
        random_state=None,
        tuners={"dnn": make_tuner(unit_recorded)},
    )
    capsys.readouterr()

    assert len(unit_recorded) == 1
    assert unit_recorded[0] == batch_recorded[1]
    assert out_unit["results"] == out_batch["runs"][target_vid]["results"]
    unit_payload = json.loads((unit_dir / f"tuning_results_dnn_{target_vid}.json").read_text(encoding="utf-8"))
    batch_payload = json.loads((batch_dir / f"tuning_results_dnn_{target_vid}.json").read_text(encoding="utf-8"))
    assert unit_payload == batch_payload


def test_run_tuning_flow_cluster_all_saves_incrementally_and_overwrites(tmp_path: Path):
    """Gravação incremental durante o laço, sobrescrita de existentes e preservação do base."""
    import run_tuning

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    results_dir = tmp_path / "inc_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    variants = list(CANONICAL_SITE_VARIANT_IDS)
    stale_file = results_dir / f"tuning_results_rf_{variants[0]}.json"
    stale_file.write_text('{"stale": true}', encoding="utf-8")

    base_sentinel = results_dir / "tuning_results_rf.json"
    base_sentinel.write_text('{"base_sentinel": true}', encoding="utf-8")

    snapshots_during_run: list[dict[str, Any]] = []

    def incremental_tuner(
        X_train: pd.DataFrame,
        y_train: pd.Series,
        groups: pd.Series,
        preprocessor: Any,
        n_trials: int,
        random_state: int,
    ) -> _FakeStudy:
        k = len(snapshots_during_run)
        by_name = _extract_preprocessor_cols(preprocessor)
        current_vid = variants[k]
        cat_cols = by_name.get("cat", [])
        num_cols = by_name.get("num", [])
        extra_num = [c for c in num_cols if c not in config.V2_MODEL_NUM_FEATURES]
        current_col = cat_cols[0] if cat_cols else extra_num[0]

        # Antes de concluir k: 0..k-1 já devem estar gravados com os novos dados; k+1..N-1 ainda não existem.
        already_written = [
            (results_dir / f"tuning_results_rf_{variants[j]}.json").is_file()
            for j in range(k)
        ]
        future_not_written = [
            not (results_dir / f"tuning_results_rf_{variants[j]}.json").exists()
            for j in range(k + 1, len(variants))
        ]
        stale_still_intact_on_first = (
            json.loads(stale_file.read_text(encoding="utf-8")) == {"stale": True}
            if k == 0
            else json.loads(stale_file.read_text(encoding="utf-8"))["best_params"]["iter"] == 0
        )
        snapshots_during_run.append(
            {
                "k": k,
                "col": current_col,
                "vid": current_vid,
                "already_written": already_written,
                "future_not_written": future_not_written,
                "stale_check": stale_still_intact_on_first,
            }
        )
        return _FakeStudy(-1.0 - k * 0.1, {"iter": k, "col": current_col})

    run_tuning.run_tuning_flow(
        model="rf",
        cluster="all",
        trials=3,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(results_dir),
        random_state=42,
        tuners={"rf": incremental_tuner},
    )

    assert len(snapshots_during_run) == 10
    for snap in snapshots_during_run:
        assert all(snap["already_written"])
        assert all(snap["future_not_written"])
        assert snap["stale_check"]

    overwritten = json.loads(stale_file.read_text(encoding="utf-8"))
    assert overwritten["best_params"] == {"iter": 0, "col": variants[0]}
    assert json.loads(base_sentinel.read_text(encoding="utf-8")) == {"base_sentinel": True}


def test_run_tuning_flow_cluster_all_fail_fast_preserves_completed_files(tmp_path: Path):
    """Em falha intermediária, propaga exceção, não roda seguintes e mantém concluídos."""
    import run_tuning

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    results_dir = tmp_path / "fail_results"
    variants = list(CANONICAL_SITE_VARIANT_IDS)
    called_cols: list[str] = []

    def failing_tuner(
        X_train: pd.DataFrame,
        y_train: pd.Series,
        groups: pd.Series,
        preprocessor: Any,
        n_trials: int,
        random_state: int,
    ) -> _FakeStudy:
        by_name = _extract_preprocessor_cols(preprocessor)
        col = by_name["cat"][0]
        called_cols.append(col)
        if len(called_cols) == 2:
            raise RuntimeError("falha simulada no segundo cluster")
        return _FakeStudy(-1.2, {"col": col})

    with pytest.raises(RuntimeError, match="falha simulada no segundo cluster"):
        run_tuning.run_tuning_flow(
            model="xgb",
            cluster="all",
            trials=3,
            pga_path=str(pga_path),
            psa_v2_dir=str(psa_dir),
            prep_config=cfg,
            results_dir=str(results_dir),
            random_state=42,
            tuners={"xgb": failing_tuner},
        )

    assert called_cols == variants[:2]
    assert (results_dir / f"tuning_results_xgb_{variants[0]}.json").is_file()
    for vid in variants[1:]:
        assert not (results_dir / f"tuning_results_xgb_{vid}.json").exists()


def test_run_tuning_flow_cluster_all_raises_before_tuning_if_cluster_column_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Levanta ValueError antes de iniciar qualquer tuner se faltar coluna de cluster em train_df."""
    import run_tuning

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    real_prepare_data = run_tuning.prepare_data
    missing_col = config.CLUSTER_COLUMNS[-1]

    def prepare_with_missing_col(*args: Any, **kwargs: Any) -> Any:
        prepared = real_prepare_data(*args, **kwargs)
        return replace(prepared, train_df=prepared.train_df.drop(columns=[missing_col]))

    monkeypatch.setattr(run_tuning, "prepare_data", prepare_with_missing_col)

    tuner_called = False

    def fail_if_tuner_called(*args: Any, **kwargs: Any) -> Any:
        nonlocal tuner_called
        tuner_called = True
        raise AssertionError("Tuner não deveria ser chamado com coluna de cluster ausente.")

    with pytest.raises(ValueError, match=missing_col):
        run_tuning.run_tuning_flow(
            model="rf",
            cluster="all",
            trials=3,
            pga_path=str(pga_path),
            psa_v2_dir=str(psa_dir),
            prep_config=cfg,
            results_dir=str(tmp_path / "missing_col_results"),
            random_state=42,
            tuners={"rf": fail_if_tuner_called},
        )

    assert not tuner_called


def test_cli_main_accepts_cluster_all_defaults_to_none_and_forwards_args(
    monkeypatch: pytest.MonkeyPatch,
):
    """CLI aceita --cluster all, mantém padrão 'none' e encaminha trials=None quando omitido."""
    import sys

    import run_tuning

    forwarded: list[dict[str, Any]] = []

    def spy_flow(**kwargs: Any) -> dict[str, Any]:
        forwarded.append(kwargs)
        return {}

    monkeypatch.setattr(run_tuning, "run_tuning_flow", spy_flow)

    monkeypatch.setattr(sys, "argv", ["run_tuning.py", "--model", "xgb", "--cluster", "all"])
    run_tuning.main()

    monkeypatch.setattr(sys, "argv", ["run_tuning.py", "--model", "rf", "--trials", "25"])
    run_tuning.main()

    assert forwarded == [
        {"model": "xgb", "cluster": "all", "trials": None},
        {"model": "rf", "cluster": "none", "trials": 25},
    ]


def test_cli_main_rejects_unknown_cluster(monkeypatch: pytest.MonkeyPatch):
    """CLI rejeita valor desconhecido para --cluster."""
    import sys

    import run_tuning

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_tuning.py", "--model", "rf", "--cluster", "desconhecido"],
    )
    with pytest.raises(SystemExit) as exc_info:
        run_tuning.main()
    assert exc_info.value.code != 0


def test_documentation_includes_cluster_all_usage():
    """Docstring do módulo de tuning e README incluem o exemplo de uso de --cluster all."""
    import run_tuning

    assert "--cluster all" in (run_tuning.__doc__ or "")
    readme_text = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    assert "--cluster all" in readme_text
