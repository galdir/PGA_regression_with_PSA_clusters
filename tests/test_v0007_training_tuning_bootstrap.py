"""Testes de integração v7 para tuning dedicado, treinamento principal e bootstrap com soil_class."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

import config
from evaluation import load_pipelines
from modeling import get_variant_preprocessor
from psa_v2 import (
    CANONICAL_SITE_VARIANT_IDS,
    SOIL_CLASS_SPEC,
    SOIL_CLASS_VARIANT_ID,
    VARIANT_ID_TO_REP_MODE,
)
from test_v0005_training_tuning import _make_training_fixture


class _FakeStudy:
    def __init__(self, best_value: float, best_params: dict[str, Any]):
        self.best_value = best_value
        self.best_params = best_params


def _extract_preprocessor_cols(preprocessor: Any) -> dict[str, list[str]]:
    return {name: list(cols) for name, _, cols in preprocessor.transformers}


def test_soil_class_preprocessor_uses_onehot_with_gmpe_features_only():
    """Pré-processador codifica soil_class via OneHotEncoder junto às 5 features GMPE, sem PSA."""
    prep = get_variant_preprocessor(SOIL_CLASS_SPEC)
    cols = _extract_preprocessor_cols(prep)

    assert cols["cat"] == ["soil_class"]
    assert cols["num"] == list(config.V2_MODEL_NUM_FEATURES)
    assert len(cols["num"]) == 5
    cat_transformer = dict((name, tr) for name, tr, _ in prep.transformers)["cat"]
    assert "onehotencoder" in cat_transformer.named_steps


@pytest.mark.parametrize(
    "selector_kwargs",
    [
        {"encoding": "soil_class"},
        {"variant": "soil_class"},
        {"cluster": "soil_class"},
    ],
)
def test_run_tuning_flow_soil_class_preserves_existing_jsons(
    tmp_path: Path,
    selector_kwargs: dict[str, Any],
):
    """Tuning de soil_class grava apenas tuning_results_<model>_soil_class.json e preserva os demais."""
    import run_tuning

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    results_dir = tmp_path / "results_soil_only"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Cria JSONs pré-existentes de none e das 9 variantes espectrais
    existing_files: dict[Path, str] = {}
    none_file = results_dir / "tuning_results_rf.json"
    none_content = json.dumps({"objective_metric": "neg_log_rmse", "best_score_neg_log_rmse": -0.7, "best_params": {"n_estimators": 100}})
    none_file.write_text(none_content, encoding="utf-8")
    existing_files[none_file] = none_content

    for vid in VARIANT_ID_TO_REP_MODE:
        f = results_dir / f"tuning_results_rf_{vid}.json"
        content = json.dumps({"objective_metric": "neg_log_rmse", "best_score_neg_log_rmse": -0.6, "best_params": {"n_estimators": 110}})
        f.write_text(content, encoding="utf-8")
        existing_files[f] = content

    recorded_cols: list[dict[str, list[str]]] = []

    def fake_tuner(
        X_train: pd.DataFrame,
        y_train: pd.Series,
        groups: pd.Series,
        preprocessor: Any,
        n_trials: int,
        random_state: int,
    ) -> _FakeStudy:
        recorded_cols.append(_extract_preprocessor_cols(preprocessor))
        return _FakeStudy(-0.55, {"n_estimators": 75})

    out = run_tuning.run_tuning_flow(
        model="rf",
        trials=2,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(results_dir),
        random_state=42,
        tuners={"rf": fake_tuner},
        **selector_kwargs,
    )

    assert set(out.keys()) == {"prepared", "results", "results_file"}
    expected_file = results_dir / "tuning_results_rf_soil_class.json"
    assert out["results_file"] == expected_file
    assert expected_file.is_file()

    payload = json.loads(expected_file.read_text(encoding="utf-8"))
    assert payload["objective_metric"] == "neg_log_rmse"
    assert payload["best_score_neg_log_rmse"] == -0.55
    assert payload["best_params"] == {"n_estimators": 75}

    assert recorded_cols == [
        {"cat": ["soil_class"], "num": list(config.V2_MODEL_NUM_FEATURES)}
    ]

    # Nenhum JSON pré-existente foi alterado
    for path, original_content in existing_files.items():
        assert path.read_text(encoding="utf-8") == original_content


def test_run_tuning_flow_encoding_all_runs_all_10_canonical_variants(tmp_path: Path):
    """--encoding all executa todas as 10 variantes canônicas (9 espectrais + soil_class)."""
    import run_tuning

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    results_dir = tmp_path / "results_all_10"

    def fake_tuner(
        X_train: pd.DataFrame,
        y_train: pd.Series,
        groups: pd.Series,
        preprocessor: Any,
        n_trials: int,
        random_state: int,
    ) -> _FakeStudy:
        return _FakeStudy(-0.8, {"n_estimators": 50})

    out = run_tuning.run_tuning_flow(
        model="xgb",
        encoding="all",
        trials=2,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(results_dir),
        random_state=42,
        tuners={"xgb": fake_tuner},
    )

    assert list(out["runs"].keys()) == list(CANONICAL_SITE_VARIANT_IDS)
    assert len(out["runs"]) == 10
    assert SOIL_CLASS_VARIANT_ID in out["runs"]
    assert (results_dir / "tuning_results_xgb_soil_class.json").is_file()
    assert not (results_dir / "tuning_results_xgb.json").exists()


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"encoding": "none", "variant": "soil_class"},
        {"encoding": "hard_kmeans", "variant": "soil_class"},
        {"encoding": "kmeans_dist", "variant": "soil_class"},
        {"encoding": "wpca", "variant": "soil_class"},
        {"encoding": "soil_class", "variant": "wpca_spectral_coefs"},
        {"encoding": "soil_class", "cluster": "all"},
        {"encoding": "soil_class", "cluster": "clusters_spectral_coefs"},
        {"variant": "soil_class", "cluster": "clusters_spectral_coefs"},
    ],
)
def test_run_tuning_flow_rejects_conflicting_soil_class_combinations(
    monkeypatch: pytest.MonkeyPatch,
    bad_kwargs: dict[str, Any],
):
    """Combinações conflitantes envolvendo soil_class levantam ValueError antes de prepare_data."""
    import run_tuning

    def fail_prepare(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("prepare_data não deveria ser chamado para argumentos conflitantes.")

    monkeypatch.setattr(run_tuning, "prepare_data", fail_prepare)

    with pytest.raises(ValueError, match="incompatível"):
        run_tuning.run_tuning_flow(model="rf", **bad_kwargs)


def test_cli_main_forwards_soil_class_selectors(monkeypatch: pytest.MonkeyPatch):
    """CLI encaminha --encoding soil_class, --variant soil_class e --cluster soil_class."""
    import run_tuning

    forwarded: list[dict[str, Any]] = []

    def spy_flow(**kwargs: Any) -> dict[str, Any]:
        forwarded.append(kwargs)
        return {}

    monkeypatch.setattr(run_tuning, "run_tuning_flow", spy_flow)

    monkeypatch.setattr(sys, "argv", ["run_tuning.py", "--model", "rf", "--encoding", "soil_class"])
    run_tuning.main()

    monkeypatch.setattr(sys, "argv", ["run_tuning.py", "--model", "xgb", "--variant", "soil_class"])
    run_tuning.main()

    monkeypatch.setattr(sys, "argv", ["run_tuning.py", "--model", "dnn", "--cluster", "soil_class"])
    run_tuning.main()

    assert forwarded == [
        {"model": "rf", "cluster": "none", "trials": None, "encoding": "soil_class"},
        {"model": "xgb", "cluster": "none", "trials": None, "variant": "soil_class"},
        {"model": "dnn", "cluster": "soil_class", "trials": None},
    ]


def test_training_pipeline_includes_soil_class_audit_and_both_bootstrap_blocks(tmp_path: Path):
    """run_training_pipeline treina soil_class, grava soil_class_station_audit.csv e ambos os blocos de bootstrap."""
    import main as main_module

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    results_dir = tmp_path / "results_train"
    pipelines_dir = tmp_path / "pipelines_train"
    context_dir = tmp_path / "context_train"

    observed: list[tuple[str, str | None, dict[str, list[str]]]] = []

    def surrogate_train(
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        preprocessor: Any,
        model_name: str,
        variant_id: str | None,
    ) -> Pipeline:
        observed.append((model_name, variant_id, _extract_preprocessor_cols(preprocessor)))
        pipe = Pipeline([("preprocessor", preprocessor), ("model", DummyRegressor(strategy="mean"))])
        pipe.fit(df_train, df_train["peak_ground_acceleration"])
        return pipe

    out = main_module.run_training_pipeline(
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(results_dir),
        trained_pipelines_dir=str(pipelines_dir),
        context_dir=str(context_dir),
        random_state=42,
        train_fn=surrogate_train,
    )

    # 1. Baseline + 9 PSA + soil_class = 11 modelos no surrogate
    assert len(observed) == 11
    soil_entry = [e for e in observed if e[1] == "soil_class"]
    assert len(soil_entry) == 1
    assert soil_entry[0][0] == "Surrogate with reported soil_class"
    assert soil_entry[0][2] == {
        "cat": ["soil_class"],
        "num": list(config.V2_MODEL_NUM_FEATURES),
    }

    # 2. soil_class_station_audit.csv gravado no diretório de resultados
    audit_path = results_dir / "soil_class_station_audit.csv"
    assert audit_path.is_file()
    audit_df = pd.read_csv(audit_path)
    assert "station_key" in audit_df.columns
    assert "soil_class" in audit_df.columns
    assert len(audit_df) == len(out["prepared"].soil_class_audit_df)

    # 3. experiments_results.csv contém todas as métricas e decomposição de resíduos
    exp_df = pd.read_csv(results_dir / "experiments_results.csv")
    for col in (
        "model_name",
        "test_rmse",
        "r2",
        "conf_interval_lower",
        "conf_interval_upper",
        "test_log_rmse",
        "log_r2",
        "sigma_total",
        "tau",
        "phi_s2s",
        "phi_ss",
    ):
        assert col in exp_df.columns
    assert "Surrogate with reported soil_class" in set(exp_df["model_name"])
    assert len(exp_df) == 11

    # 4. paired_block_bootstrap.csv tem 10 colunas canônicas e 19 comparações (10 vs none + 9 PSA vs soil_class)
    boot_df = pd.read_csv(results_dir / "paired_block_bootstrap.csv")
    assert list(boot_df.columns) == main_module.PAIRED_BOOTSTRAP_COLUMNS
    assert len(boot_df.columns) == 10
    assert len(boot_df) == 19

    pairs = set(zip(boot_df["model_name"], boot_df["baseline_model"]))
    expected_vs_none = {
        (f"Surrogate with PSA {vid}", "Base Surrogate") for vid in VARIANT_ID_TO_REP_MODE
    } | {("Surrogate with reported soil_class", "Base Surrogate")}
    expected_vs_soil = {
        (f"Surrogate with PSA {vid}", "Surrogate with reported soil_class")
        for vid in VARIANT_ID_TO_REP_MODE
    }
    assert pairs == expected_vs_none | expected_vs_soil

    # 5. Vínculo v7 salvo e recarregável estritamente com k=None para soil_class
    meta_soil = json.loads(
        (pipelines_dir / "Surrogate with reported soil_class.meta.json").read_text(encoding="utf-8")
    )
    assert meta_soil["binding_schema_version"] == "psa_v2_model_binding_v7"
    assert meta_soil["variant_binding"]["variant_id"] == "soil_class"
    assert meta_soil["variant_binding"]["k"] is None

    reloaded = load_pipelines(
        str(pipelines_dir),
        experiment_context=out["experiment_context"],
        require_binding=True,
    )
    assert set(reloaded.keys()) == set(out["trained_pipelines"].keys())


def test_training_pipeline_six_regressors_produces_66_models_and_114_bootstrap_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Treinamento principal sem train_fn produz 66 modelos e 114 comparações bootstrap."""
    import main as main_module

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    results_dir = tmp_path / "results_66"
    pipelines_dir = tmp_path / "pipelines_66"
    context_dir = tmp_path / "context_66"

    regressors = (
        "Linear Regression",
        "Polynomial Regression",
        "Polynomial ElasticNet",
        "Random Forest",
        "XGBoost",
        "Deep Neural Network",
    )

    # Substitui apenas o ajuste pesado da suíte para verificar os 6 nomes reais,
    # 66 pipelines e 114 comparações bootstrap rapidamente.
    def fast_suite(
        df_train_clean: pd.DataFrame,
        df_test: pd.DataFrame,
        preprocessor: Any,
        *,
        name_suffix: str,
        rf_params: dict[str, Any],
        xgb_params: dict[str, Any],
        dnn_params: dict[str, Any],
        random_state: int,
        experiments: dict[str, list[float]],
        trained_pipelines: dict[str, Pipeline],
    ) -> None:
        for reg in regressors:
            model_name = f"{reg}{name_suffix}"
            pipe = Pipeline([("preprocessor", preprocessor), ("model", DummyRegressor(strategy="mean"))])
            pipe.fit(df_train_clean, df_train_clean["peak_ground_acceleration"])
            preds = pipe.predict(df_test)
            if reg == "Deep Neural Network":
                preds = np.exp(preds)
            experiments[model_name] = main_module._evaluate_predictions(df_test, np.maximum(preds, 1e-6))
            trained_pipelines[model_name] = pipe

    monkeypatch.setattr(main_module, "_train_regression_suite", fast_suite)
    monkeypatch.setattr(main_module, "save_pipelines", lambda *args, **kwargs: None)

    out = main_module.run_training_pipeline(
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(results_dir),
        trained_pipelines_dir=str(pipelines_dir),
        context_dir=str(context_dir),
        random_state=42,
        generate_plots=False,
    )

    assert len(out["trained_pipelines"]) == 66
    exp_df = pd.read_csv(results_dir / "experiments_results.csv")
    assert len(exp_df) == 66
    for reg in regressors:
        assert f"{reg} with reported soil_class" in set(exp_df["model_name"])

    boot_df = pd.read_csv(results_dir / "paired_block_bootstrap.csv")
    assert list(boot_df.columns) == main_module.PAIRED_BOOTSTRAP_COLUMNS
    assert len(boot_df) == 114
    pairs = set(zip(boot_df["model_name"], boot_df["baseline_model"]))
    expected_pairs = set()
    for reg in regressors:
        soil_name = f"{reg} with reported soil_class"
        expected_pairs.add((soil_name, reg))
        for vid in VARIANT_ID_TO_REP_MODE:
            psa_name = f"{reg} with PSA {vid}"
            expected_pairs.add((psa_name, reg))
            expected_pairs.add((psa_name, soil_name))
    assert pairs == expected_pairs

