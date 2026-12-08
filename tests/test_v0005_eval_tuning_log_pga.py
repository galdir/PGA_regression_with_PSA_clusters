"""Testes de avaliação e tuning em log(PGA) para o contrato v0005."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import Pipeline

from test_v0005_training_tuning import _make_training_fixture


class _FixedPredictionRegressor(BaseEstimator, RegressorMixin):
    """Regressor determinístico de teste que retorna valores pré-definidos para o teste."""

    def __init__(self, predictions: list[float], train_predictions: list[float] | None = None):
        self.predictions = predictions
        self.train_predictions = train_predictions

    def fit(self, X: Any, y: Any = None) -> "_FixedPredictionRegressor":
        self._n_fit = len(X)
        return self

    def predict(self, X: Any) -> np.ndarray:
        if self.train_predictions is not None and len(X) == getattr(self, "_n_fit", -1):
            # Distingue treino de teste pela coluna 'x' quando fornecida
            if hasattr(X, "columns") and "x" in X.columns and float(X["x"].iloc[0]) < 2.5:
                return np.asarray(self.train_predictions[: len(X)], dtype=float)
        return np.asarray(self.predictions[: len(X)], dtype=float)


def test_model_experiment_and_csv_export_include_log_pga_metrics(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    """Avaliação calcula test_log_rmse e log_r2 exatos, preserva retorno de 4 itens e grava 6 colunas no CSV."""
    from evaluation import model_experiment, save_experiments_results

    train_df = pd.DataFrame({"x": [1.0, 2.0], "peak_ground_acceleration": [1.0, math.e]})
    test_df = pd.DataFrame({"x": [1.0, 2.0], "peak_ground_acceleration": [1.0, math.e]})
    # log(y_true) = [0.0, 1.0], log(y_pred) = [1.0, 2.0]
    # erros em log = [1.0, 1.0] -> test_log_rmse = 1.0
    # mean(log(y_true)) = 0.5 -> SS_tot = 0.25 + 0.25 = 0.5, SS_res = 2.0 -> log_r2 = 1 - 2.0/0.5 = -3.0
    pipe = Pipeline([("model", _FixedPredictionRegressor([math.e, math.e**2]))])

    experiments: dict[str, list[float]] = {}
    result = model_experiment(train_df, test_df, pipe, experiments, "Fixed Model")

    assert isinstance(result, tuple) and len(result) == 4
    test_rmse, r2, returned_pipe, returned_dict = result
    assert returned_pipe is pipe
    assert returned_dict is experiments

    metrics = experiments["Fixed Model"]
    assert len(metrics) == 6
    assert metrics[0] == pytest.approx(test_rmse)
    assert metrics[1] == pytest.approx(r2)
    assert metrics[4] == pytest.approx(1.0, rel=1e-9, abs=1e-9)
    assert metrics[5] == pytest.approx(-3.0, rel=1e-9, abs=1e-9)

    stdout = capsys.readouterr().out
    assert "Test Log RMSE" in stdout
    assert "Test Log R2" in stdout

    csv_path = tmp_path / "experiments_results.csv"
    save_experiments_results(experiments, str(csv_path))
    df_csv = pd.read_csv(csv_path)
    assert list(df_csv.columns) == [
        "model_name",
        "test_rmse",
        "r2",
        "conf_interval_lower",
        "conf_interval_upper",
        "test_log_rmse",
        "log_r2",
    ]
    assert df_csv.loc[0, "test_log_rmse"] == pytest.approx(1.0)
    assert df_csv.loc[0, "log_r2"] == pytest.approx(-3.0)


@pytest.mark.parametrize(
    "y_true_vals,y_pred_vals",
    [
        ([0.0, 2.0], [1.0, 2.0]),
        ([-1.0, 2.0], [1.0, 2.0]),
        ([np.nan, 2.0], [1.0, 2.0]),
        ([1.0, 2.0], [0.0, 2.0]),
        ([1.0, 2.0], [-0.5, 2.0]),
        ([1.0, 2.0], [np.inf, 2.0]),
    ],
)
def test_evaluation_rejects_nonpositive_or_nonfinite_values(
    y_true_vals: list[float],
    y_pred_vals: list[float],
):
    """Valores observados ou previstos <= 0 ou não finitos levantam ValueError explícito."""
    from evaluation import model_experiment
    import main as main_module

    train_df = pd.DataFrame({"x": [1.0, 2.0], "peak_ground_acceleration": [1.0, 2.0]})
    test_df = pd.DataFrame({"x": [3.0, 4.0], "peak_ground_acceleration": y_true_vals})

    with pytest.raises(ValueError, match="log\\(PGA\\)|positivo|finito"):
        main_module._evaluate_predictions(test_df, np.asarray(y_pred_vals, dtype=float))

    pipe = Pipeline(
        [("model", _FixedPredictionRegressor(y_pred_vals, train_predictions=[1.0, 2.0]))]
    )
    with pytest.raises(ValueError, match="log\\(PGA\\)|positivo|finito"):
        model_experiment(train_df, test_df, pipe, {}, "Invalid Model")


def test_load_existing_and_df_results_include_six_columns_and_dnn(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    """Recarga load_existing=True (incluindo DNN) produz df_results com 6 colunas ordenado por Test RMSE."""
    import main as main_module
    from data_preparation import build_experiment_context, prepare_data
    from evaluation import save_pipelines
    from modeling import build_dnn_model, get_preprocessor
    import config

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    prepared = prepare_data(
        cluster_col="all",
        use_v2=True,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        random_state=42,
        prep_config=cfg,
    )
    ctx = build_experiment_context(prepared)

    prep = get_preprocessor(num_attributes=config.V2_MODEL_NUM_FEATURES)
    X_proc = prep.fit_transform(prepared.train_df)

    dnn_model = build_dnn_model(
        n_hidden_layers=1,
        n_neurons=8,
        activation="relu",
        learning_rate=0.01,
        dropout_rate=0.0,
        optimizer="adam",
    )
    dnn_model.fit(
        X_proc,
        np.log(prepared.train_df["peak_ground_acceleration"].to_numpy()),
        epochs=1,
        batch_size=8,
        verbose=0,
    )
    dnn_pipe = Pipeline([("preprocessor", prep), ("model", dnn_model)])

    pipelines_dir = tmp_path / "pipelines"
    save_pipelines(
        {"Deep Neural Network": dnn_pipe},
        str(pipelines_dir),
        experiment_context=ctx,
    )

    out = main_module.run_training_pipeline(
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(tmp_path / "results"),
        trained_pipelines_dir=str(pipelines_dir),
        context_dir=str(tmp_path / "context"),
        random_state=42,
        load_existing=True,
        generate_plots=False,
    )

    df_results = out["results_df"]
    assert list(df_results.columns) == [
        "Test RMSE",
        "R2",
        "CI Lower",
        "CI Upper",
        "Test Log RMSE",
        "Log R2",
    ]
    assert "Deep Neural Network" in df_results.index
    assert np.isfinite(df_results.loc["Deep Neural Network", "Test Log RMSE"])
    assert np.isfinite(df_results.loc["Deep Neural Network", "Log R2"])
    stdout = capsys.readouterr().out
    assert "Test Log RMSE" in stdout
    assert "Test Log R2" in stdout


def _make_log_scale_tuning_data() -> tuple[pd.DataFrame, pd.Series, pd.Series, Any]:
    """Cria dataset sintético com 5 grupos sísmicos e alvo em ampla escala linear (10..5000)."""
    import config
    from modeling import get_preprocessor

    rng = np.random.default_rng(42)
    rows = []
    y_vals = []
    groups = []
    for g in range(5):
        for i in range(4):
            mw = 5.5 + 0.4 * g + 0.05 * i
            log_r = 3.0 + 0.2 * i
            r_hyp = float(np.exp(log_r))
            log_d = 2.0 + 0.1 * g
            offshore = float(g % 2)
            rows.append(
                {
                    "gcmt_mw": mw,
                    "log_hypocentral_distance": log_r,
                    "calculated_hypocentral_distance": r_hyp,
                    "log_depth": log_d,
                    "source_off_shore": offshore,
                }
            )
            # Ampla escala linear [~15, ~5000] onde RMSE linear seria >> 100,
            # mas RMSE em log(PGA) é < 2.0.
            y_vals.append(float(np.exp(2.5 + 0.8 * g + 0.1 * rng.normal())))
            groups.append(f"EV_{g}")

    X_train = pd.DataFrame(rows)
    y_train = pd.Series(y_vals, name="peak_ground_acceleration")
    groups_s = pd.Series(groups, name="seismic_id")
    preprocessor = get_preprocessor(num_attributes=config.V2_MODEL_NUM_FEATURES)
    return X_train, y_train, groups_s, preprocessor


@pytest.mark.parametrize("tuner_name", ["tune_random_forest", "tune_xgboost", "tune_dnn"])
def test_tuners_optimize_neg_log_rmse_and_build_rf_keeps_ttr(tuner_name: str):
    """RF, XGBoost e DNN otimizam neg_root_mean_squared_error em log(PGA) e build_random_forest mantém TTR."""
    import modeling
    from sklearn.compose import TransformedTargetRegressor

    X_train, y_train, groups, preprocessor = _make_log_scale_tuning_data()
    tuner_fn = getattr(modeling, tuner_name)
    study = tuner_fn(X_train, y_train, groups, preprocessor, n_trials=2, random_state=42)

    assert np.isfinite(study.best_value)
    # Em escala linear com valores até ~5000, RMSE seria >> 100; em log(PGA) é < 5.0
    assert -5.0 < study.best_value <= 0.0
    assert isinstance(study.best_params, dict) and len(study.best_params) > 0

    if tuner_name == "tune_random_forest":
        rf_pipe = modeling.build_random_forest(
            preprocessor,
            n_estimators=10,
            max_depth=3,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features=1.0,
        )
        assert isinstance(rf_pipe.named_steps["model"], TransformedTargetRegressor)


def test_tune_random_forest_optimizes_recalibrated_space_with_max_samples():
    """tune_random_forest otimiza o espaço recalibrado com max_samples e alinha com build_random_forest."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import Pipeline

    import modeling

    X_train, y_train, groups, preprocessor = _make_log_scale_tuning_data()
    study = modeling.tune_random_forest(X_train, y_train, groups, preprocessor, n_trials=2, random_state=42)
    params = study.best_params

    assert 200 <= params["n_estimators"] <= 1000
    assert 3 <= params["max_depth"] <= 20
    assert 2 <= params["min_samples_split"] <= 60
    assert 1 <= params["min_samples_leaf"] <= 15
    assert 0.2 <= params["max_features"] <= 1.0
    assert 0.2 <= params["max_samples"] <= 1.0

    check_pipe = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    random_state=42,
                    n_jobs=-1,
                    **params,
                ),
            ),
        ]
    )
    expected_score = cross_val_score(
        check_pipe,
        X_train,
        np.log(y_train.to_numpy()),
        cv=GroupKFold(n_splits=5),
        groups=groups,
        scoring="neg_root_mean_squared_error",
    ).mean()
    assert study.best_value == pytest.approx(expected_score, abs=1e-6)

    # Garante compatibilidade direta com build_random_forest (incluindo max_samples)
    final_pipe = modeling.build_random_forest(preprocessor, **params)
    assert final_pipe.named_steps["model"].regressor.max_samples == params["max_samples"]
    final_pipe.fit(X_train, y_train)
    assert np.all(final_pipe.predict(X_train) > 0)


def test_tune_xgboost_optimizes_n_estimators_without_early_stopping_leakage():
    """tune_xgboost otimiza n_estimators no espaço recalibrado e bate exatamente com GroupKFold fixo."""
    import xgboost as xgb
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import Pipeline

    import modeling

    X_train, y_train, groups, preprocessor = _make_log_scale_tuning_data()
    study = modeling.tune_xgboost(X_train, y_train, groups, preprocessor, n_trials=3, random_state=42)
    params = study.best_params

    assert 50 <= params["n_estimators"] <= 800
    assert 5e-3 <= params["learning_rate"] <= 0.2
    assert 1 <= params["max_depth"] <= 6
    assert 0.5 <= params["subsample"] <= 1.0
    assert 0.6 <= params["colsample_bytree"] <= 1.0
    assert 1 <= params["min_child_weight"] <= 50
    assert 1e-4 <= params["gamma"] <= 1.0
    assert 1e-3 <= params["reg_alpha"] <= 10.0
    assert 1e-2 <= params["reg_lambda"] <= 100.0

    # Valida que o score reportado equivale à CV honesta com n_estimators fixo (sem ES na validação)
    check_pipe = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "model",
                xgb.XGBRegressor(
                    objective="reg:squarederror",
                    random_state=42,
                    n_jobs=-1,
                    **params,
                ),
            ),
        ]
    )
    expected_score = cross_val_score(
        check_pipe,
        X_train,
        np.log(y_train.to_numpy()),
        cv=GroupKFold(n_splits=5),
        groups=groups,
        scoring="neg_root_mean_squared_error",
    ).mean()
    assert study.best_value == pytest.approx(expected_score, abs=1e-6)

    # Garante compatibilidade direta com build_xgboost
    final_pipe = modeling.build_xgboost(preprocessor, **params)
    final_pipe.fit(X_train, y_train)
    assert np.all(final_pipe.predict(X_train) > 0)


def test_tune_dnn_optimizes_epochs_without_early_stopping_and_aligns_with_main(tmp_path: Path):
    """tune_dnn otimiza epochs/arquitetura sem early stopping e alinha com _train_evaluate_dnn e persistência Keras."""
    import tensorflow as tf

    import main as main_module
    import modeling

    X_train, y_train, groups, preprocessor = _make_log_scale_tuning_data()
    study = modeling.tune_dnn(X_train, y_train, groups, preprocessor, n_trials=2, random_state=42)
    params = study.best_params

    assert "optimal_epochs" not in params
    assert 1 <= params["n_hidden_layers"] <= 3
    assert 16 <= params["n_neurons"] <= 256
    assert isinstance(params["funnel"], bool)
    assert 3e-4 <= params["learning_rate"] <= 2e-2
    assert params["optimizer"] in {"adamw", "adam", "nesterov"}
    assert params["activation"] in {"relu", "swish"}
    assert 0.0 <= params["dropout_rate"] <= 0.4
    assert 1e-5 <= params["weight_decay"] <= 1e-1
    assert isinstance(params["use_batch_norm"], bool)
    assert params["batch_size"] in {16, 32, 64}
    assert 25 <= params["epochs"] <= 200

    # Valida integração direta com _train_evaluate_dnn (100% de df_train) e serialização .keras
    df = X_train.copy()
    df["peak_ground_acceleration"] = y_train.to_numpy()
    df["seismic_id"] = groups.to_numpy()

    experiments: dict[str, list[float]] = {}
    trained_pipelines: dict[str, Any] = {}
    fast_params = {**params, "epochs": 5}

    main_module._train_evaluate_dnn(
        df,
        df,
        preprocessor,
        "Deep Neural Network",
        fast_params,
        random_state=42,
        experiments=experiments,
        trained_pipelines=trained_pipelines,
    )

    assert "Deep Neural Network" in experiments
    assert np.isfinite(experiments["Deep Neural Network"][4])  # test_log_rmse

    keras_path = tmp_path / "dnn_model.keras"
    trained_pipelines["Deep Neural Network"].named_steps["model"].save(keras_path)
    reloaded = tf.keras.models.load_model(keras_path)
    preds = reloaded.predict(preprocessor.transform(df), verbose=0).flatten()
    assert np.all(np.isfinite(preds))


@pytest.mark.parametrize("tuner_name", ["tune_random_forest", "tune_xgboost", "tune_dnn"])
@pytest.mark.parametrize("bad_val", [0.0, -5.0, np.nan, np.inf])
def test_tuners_reject_nonpositive_or_nonfinite_y_train(tuner_name: str, bad_val: float):
    """Os três tuners rejeitam y_train <= 0 ou não finito antes de aplicar np.log."""
    import modeling

    X_train, y_train, groups, preprocessor = _make_log_scale_tuning_data()
    y_bad = y_train.copy()
    y_bad.iloc[0] = bad_val
    tuner_fn = getattr(modeling, tuner_name)

    with pytest.raises(ValueError, match="log\\(PGA\\)|positivo|finito"):
        tuner_fn(X_train, y_bad, groups, preprocessor, n_trials=1, random_state=42)


def _make_tuning_runner_fixture(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Cria publicação controlada com 12 eventos (3 por estrato) para GroupKFold(n_splits=5) no treino."""
    from test_v0005_clustering import _build_custom_v2_fixture
    from test_v0005_preparation import _make_pga_row

    periods = [0.1, 0.5, 1.0, 2.0]
    strata_mws = [
        (5.8, "EV1"), (5.9, "EV2"), (6.0, "EV3"),
        (6.2, "EV4"), (6.3, "EV5"), (6.4, "EV6"),
        (6.7, "EV7"), (6.9, "EV8"), (7.1, "EV9"),
        (7.4, "EV10"), (7.6, "EV11"), (7.8, "EV12"),
    ]
    pga_rows = []
    for idx, (mw, ev) in enumerate(strata_mws):
        pga_rows.append(
            _make_pga_row(f"{ev}/STA1_01", ev, "STA1", "STA1_01", pga=10.0 + idx * 5.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=mw)
        )
        pga_rows.append(
            _make_pga_row(f"{ev}/STA2_01", ev, "STA2", "STA2_01", pga=12.0 + idx * 5.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=mw)
        )
    # Outlier extremo para LOF sem remover evento inteiro
    pga_rows.append(
        _make_pga_row("EV1/STA3_01", "EV1", "STA3", "STA3_01", pga=5000.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=5.8)
    )

    spectra: dict[str, list[float]] = {}
    for r in pga_rows:
        rid = r["record_id"]
        if r["station_key"] == "STA1":
            spectra[f"{rid}::V"] = [1.0, 2.0, 4.0, 8.0]
            spectra[f"{rid}::H1"] = [2.0, 4.0, 8.0, 16.0]
            spectra[f"{rid}::H2"] = [2.0, 4.0, 8.0, 16.0]
        elif r["station_key"] == "STA2":
            spectra[f"{rid}::V"] = [8.0, 4.0, 2.0, 1.0]
            spectra[f"{rid}::H1"] = [16.0, 8.0, 4.0, 2.0]
            spectra[f"{rid}::H2"] = [16.0, 8.0, 4.0, 2.0]
        else:
            spectra[f"{rid}::V"] = [1.0, 5.0, 5.0, 1.0]
            spectra[f"{rid}::H1"] = [1.0, 10.0, 10.0, 1.0]
            spectra[f"{rid}::H2"] = [1.0, 10.0, 10.0, 1.0]

    pga_path, psa_dir = _build_custom_v2_fixture(
        tmp_path / "pub_runner",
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
            "spectral_vert_means": 2,
        },
    }
    return pga_path, psa_dir, cfg


def test_run_tuning_flow_writes_neg_log_rmse_json_and_get_tuned_params_accepts_it(
    tmp_path: Path,
):
    """run_tuning_flow real grava objective_metric='neg_log_rmse' e best_score_neg_log_rmse sem best_score_neg_rmse."""
    import main as main_module
    import run_tuning

    pga_path, psa_dir, cfg = _make_tuning_runner_fixture(tmp_path)
    results_dir = tmp_path / "tuning_out"
    out = run_tuning.run_tuning_flow(
        model="rf",
        cluster="none",
        trials=1,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(results_dir),
        random_state=42,
    )

    payload = json.loads(out["results_file"].read_text(encoding="utf-8"))
    assert payload["objective_metric"] == "neg_log_rmse"
    assert isinstance(payload["best_score_neg_log_rmse"], float)
    assert -5.0 < payload["best_score_neg_log_rmse"] <= 0.0
    assert isinstance(payload["best_params"], dict) and len(payload["best_params"]) > 0
    assert "best_score_neg_rmse" not in payload

    loaded = main_module._get_tuned_params("rf", results_dir)
    assert loaded == payload["best_params"]
    assert main_module._get_tuned_params("xgb", results_dir) == {}


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"best_score_neg_rmse": -48.7, "best_params": {"n_estimators": 100}},
        {
            "objective_metric": "neg_rmse",
            "best_score_neg_log_rmse": -0.5,
            "best_params": {"n_estimators": 100},
        },
        {
            "objective_metric": "neg_log_rmse",
            "best_score_neg_log_rmse": True,
            "best_params": {"n_estimators": 100},
        },
        {
            "objective_metric": "neg_log_rmse",
            "best_score_neg_log_rmse": None,
            "best_params": {"n_estimators": 100},
        },
        {
            "objective_metric": "neg_log_rmse",
            "best_score_neg_log_rmse": -0.5,
            "best_params": {},
        },
        {
            "objective_metric": "neg_log_rmse",
            "best_score_neg_log_rmse": -0.5,
            "best_params": ["invalid"],
        },
    ],
)
def test_get_tuned_params_rejects_legacy_and_malformed_json(
    tmp_path: Path,
    bad_payload: dict[str, Any],
):
    """_get_tuned_params rejeita JSONs legados ou malformados orientando reexecução do tuning."""
    import main as main_module

    results_dir = tmp_path / "bad_tuning"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "tuning_results_rf.json").write_text(
        json.dumps(bad_payload), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="tuning|neg_log_rmse|reexec"):
        main_module._get_tuned_params("rf", results_dir)


def test_get_tuned_params_rejects_existing_legacy_tuning_files_readonly():
    """Leitura somente-leitura dos tuning_results_*.json existentes em paper_1_results_revised valida o contrato atual ou rejeita legado."""
    import main as main_module

    results_dir = Path("paper_1_results_revised")
    if not results_dir.is_dir():
        pytest.skip("Diretório paper_1_results_revised não está presente.")

    for model_key in ("rf", "xgb", "dnn"):
        json_path = results_dir / f"tuning_results_{model_key}.json"
        if json_path.is_file():
            raw_before = json_path.read_bytes()
            payload = json.loads(raw_before.decode("utf-8"))
            if isinstance(payload, dict) and payload.get("objective_metric") == "neg_log_rmse":
                params = main_module._get_tuned_params(model_key, results_dir)
                assert params == payload["best_params"]
            else:
                with pytest.raises(ValueError, match="tuning|neg_log_rmse|reexec"):
                    main_module._get_tuned_params(model_key, results_dir)
            assert json_path.read_bytes() == raw_before


def test_main_error_analysis_uses_hypocentral_distance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """main.run_training_pipeline invoca error_analysis_xgb_dist.png com calculated_hypocentral_distance."""
    from sklearn.dummy import DummyRegressor
    import config
    from data_preparation import prepare_data
    import main as main_module
    from modeling import get_preprocessor
    import visualization

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    prepared = prepare_data(
        cluster_col="all",
        pga_path=pga_path,
        psa_v2_dir=psa_dir,
        random_state=42,
        prep_config=cfg,
    )
    cluster_col = config.CLUSTER_COLUMNS[0]
    pipe_base = Pipeline(
        [
            ("preprocessor", get_preprocessor(num_attributes=config.V2_MODEL_NUM_FEATURES)),
            ("model", DummyRegressor(strategy="mean")),
        ]
    ).fit(prepared.train_df, prepared.train_df["peak_ground_acceleration"])
    pipe_cluster = Pipeline(
        [
            (
                "preprocessor",
                get_preprocessor(
                    num_attributes=config.V2_MODEL_NUM_FEATURES,
                    cat_attributes=[cluster_col],
                ),
            ),
            ("model", DummyRegressor(strategy="mean")),
        ]
    ).fit(prepared.train_df, prepared.train_df["peak_ground_acceleration"])

    captured_error_calls: list[tuple[str, str, str]] = []
    monkeypatch.setattr(
        main_module,
        "load_pipelines",
        lambda *a, **kw: {
            "XGBoost": pipe_base,
            f"XGBoost with PSA {cluster_col}": pipe_cluster,
        },
    )
    monkeypatch.setattr(visualization, "plot_regression_scatter", lambda *a, **kw: None)
    monkeypatch.setattr(
        visualization,
        "plot_error_analysis",
        lambda df_test, pred_base, pred_cluster, col, label, output_path=None: captured_error_calls.append(
            (col, label, Path(output_path).name if output_path else "")
        ),
    )

    main_module.run_training_pipeline(
        pga_path=pga_path,
        psa_v2_dir=psa_dir,
        prep_config=cfg,
        results_dir=tmp_path / "results",
        trained_pipelines_dir=tmp_path / "pipelines",
        context_dir=tmp_path / "context",
        cluster_cols=[cluster_col],
        load_existing=True,
        generate_plots=True,
    )

    assert (
        "calculated_hypocentral_distance",
        "Distância Hipocentral (km)",
        "error_analysis_xgb_dist.png",
    ) in captured_error_calls


def test_compute_regression_metrics_clamps_negative_mse_lower_bound_without_warning():
    """Erro quadrático assimétrico trunca o limite inferior do IC em 0.0 sem RuntimeWarning nem NaN."""
    import warnings
    from evaluation import compute_regression_metrics

    y_true = [1.0, 1.0, 1.0, 1.0, 100.0]
    y_pred = [1.0, 1.0, 1.0, 1.0, 1.0]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        metrics = compute_regression_metrics(y_true, y_pred)

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == []
    assert metrics[2] == 0.0
    assert math.isfinite(metrics[3]) and metrics[3] > metrics[0]
