"""Testes de integração v6 para tuning em lote/codificação e treinamento principal."""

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
from modeling import (
    build_elasticnet,
    build_polynomial_regression,
    build_random_forest,
    build_xgboost,
    get_variant_preprocessor,
)
from psa_v2 import CANONICAL_SITE_VARIANT_IDS, build_site_encoding_spec
from test_v0005_training_tuning import _make_training_fixture


class _FakeStudy:
    def __init__(self, best_value: float, best_params: dict[str, Any]):
        self.best_value = best_value
        self.best_params = best_params


def _extract_preprocessor_cols(preprocessor: Any) -> dict[str, list[str]]:
    return {name: list(cols) for name, _, cols in preprocessor.transformers}


def test_build_rf_and_xgb_have_explicit_defaults():
    """build_random_forest e build_xgboost aceitam apenas preprocessor sem TypeError."""
    preprocessor = get_variant_preprocessor(None)

    rf_pipe = build_random_forest(preprocessor)
    xgb_pipe = build_xgboost(preprocessor)

    rf_reg = rf_pipe.named_steps["model"].regressor
    xgb_reg = xgb_pipe.named_steps["model"].regressor

    assert rf_reg.n_estimators == 300
    assert rf_reg.max_depth == 10
    assert rf_reg.min_samples_split == 4
    assert rf_reg.min_samples_leaf == 2
    assert rf_reg.max_features == 0.7
    assert rf_reg.max_samples is None
    assert xgb_reg.n_estimators == 300


def test_continuous_variants_route_to_num_and_enable_poly_interactions():
    """kmeans_dist e wpca entram em num sem cat, habilitando PolynomialFeatures(degree=2)."""
    hard_spec = build_site_encoding_spec("spectral_coefs", "hard_kmeans", 2)
    kmdist_spec = build_site_encoding_spec("spectral_coefs", "kmeans_dist", 2)
    wpca_spec = build_site_encoding_spec("spectral_means", "wpca", 2)

    hard_cols = _extract_preprocessor_cols(get_variant_preprocessor(hard_spec))
    assert hard_cols["num"] == list(config.V2_MODEL_NUM_FEATURES)
    assert hard_cols["cat"] == ["clusters_spectral_coefs"]

    for spec in (kmdist_spec, wpca_spec):
        prep = get_variant_preprocessor(spec)
        cols = _extract_preprocessor_cols(prep)
        assert "cat" not in cols
        assert cols["num"] == list(config.V2_MODEL_NUM_FEATURES) + list(spec.feature_cols)

        poly_pipe = build_polynomial_regression(prep)
        enet_pipe = build_elasticnet(prep)
        for pipe in (poly_pipe, enet_pipe):
            poly_transformers = dict(
                (name, tr) for name, tr, _ in pipe.named_steps["preprocessor"].transformers
            )
            assert "poly" in poly_transformers["num"].named_steps
            assert poly_transformers["num"].named_steps["poly"].degree == 2


@pytest.mark.parametrize(
    ("encoding", "expected_variants"),
    [
        ("hard_kmeans", ["clusters_spectral_coefs", "clusters_spectral_means", "clusters_spectral_horiz_means"]),
        ("kmeans_dist", ["kmeans_dist_spectral_coefs", "kmeans_dist_spectral_means", "kmeans_dist_spectral_horiz_means"]),
        ("wpca", ["wpca_spectral_coefs", "wpca_spectral_means", "wpca_spectral_horiz_means"]),
        ("all", list(CANONICAL_SITE_VARIANT_IDS)),
    ],
)
def test_run_tuning_flow_encoding_filters_and_writes_incremental_jsons(
    tmp_path: Path,
    encoding: str,
    expected_variants: list[str],
):
    """--encoding filtra exatamente as variantes do modo e grava JSONs por variant_id."""
    import run_tuning

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    results_dir = tmp_path / f"res_{encoding}"
    recorded: list[dict[str, Any]] = []

    def fake_tuner(
        X_train: pd.DataFrame,
        y_train: pd.Series,
        groups: pd.Series,
        preprocessor: Any,
        n_trials: int,
        random_state: int,
    ) -> _FakeStudy:
        cols = _extract_preprocessor_cols(preprocessor)
        recorded.append(cols)
        return _FakeStudy(-0.9, {"n_estimators": 50})

    out = run_tuning.run_tuning_flow(
        model="rf",
        encoding=encoding,
        trials=2,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(results_dir),
        random_state=42,
        tuners={"rf": fake_tuner},
    )

    assert set(out.keys()) == {"prepared", "runs"}
    assert list(out["runs"].keys()) == expected_variants
    assert len(recorded) == len(expected_variants)
    assert not (results_dir / "tuning_results_rf.json").exists()

    specs = out["prepared"].site_encoding_specs
    for vid, cols in zip(expected_variants, recorded):
        spec = specs[vid]
        if spec.is_categorical:
            assert cols["cat"] == list(spec.feature_cols)
            assert cols["num"] == list(config.V2_MODEL_NUM_FEATURES)
        else:
            assert "cat" not in cols
            assert cols["num"] == list(config.V2_MODEL_NUM_FEATURES) + list(spec.feature_cols)
        expected_file = results_dir / f"tuning_results_rf_{vid}.json"
        assert expected_file.is_file()
        assert out["runs"][vid]["results_file"] == expected_file


def test_run_tuning_flow_encoding_none_and_incompatible_combinations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """encoding='none' executa apenas baseline; combinações incompatíveis levantam ValueError."""
    import run_tuning

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    results_dir = tmp_path / "res_none"

    def fake_tuner(
        X_train: pd.DataFrame,
        y_train: pd.Series,
        groups: pd.Series,
        preprocessor: Any,
        n_trials: int,
        random_state: int,
    ) -> _FakeStudy:
        return _FakeStudy(-1.0, {"n_estimators": 40})

    out_none = run_tuning.run_tuning_flow(
        model="xgb",
        encoding="none",
        trials=2,
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(results_dir),
        random_state=42,
        tuners={"xgb": fake_tuner},
    )
    assert set(out_none.keys()) == {"prepared", "results", "results_file"}
    assert out_none["results_file"] == results_dir / "tuning_results_xgb.json"
    assert out_none["results_file"].is_file()

    # Validação antecipada antes de prepare_data para combinações incompatíveis
    def fail_prepare(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("prepare_data não deveria ser chamado.")

    monkeypatch.setattr(run_tuning, "prepare_data", fail_prepare)

    with pytest.raises(ValueError, match="incompatível"):
        run_tuning.run_tuning_flow(model="rf", encoding="none", variant="wpca_spectral_coefs")

    with pytest.raises(ValueError, match="incompatível"):
        run_tuning.run_tuning_flow(
            model="rf",
            encoding="hard_kmeans",
            variant="wpca_spectral_coefs",
        )


def test_cli_main_forwards_encoding_and_variant(monkeypatch: pytest.MonkeyPatch):
    """CLI encaminha --encoding e --variant para run_tuning_flow."""
    import run_tuning

    forwarded: list[dict[str, Any]] = []

    def spy_flow(**kwargs: Any) -> dict[str, Any]:
        forwarded.append(kwargs)
        return {}

    monkeypatch.setattr(run_tuning, "run_tuning_flow", spy_flow)

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_tuning.py", "--model", "xgb", "--encoding", "wpca", "--trials", "10"],
    )
    run_tuning.main()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_tuning.py",
            "--model",
            "rf",
            "--encoding",
            "kmeans_dist",
            "--variant",
            "kmeans_dist_spectral_means",
        ],
    )
    run_tuning.main()

    assert forwarded == [
        {"model": "xgb", "cluster": "none", "trials": 10, "encoding": "wpca"},
        {
            "model": "rf",
            "cluster": "none",
            "trials": None,
            "encoding": "kmeans_dist",
            "variant": "kmeans_dist_spectral_means",
        },
    ]


def test_training_v6_outputs_residual_csv_bootstrap_csv_and_reloads_strictly(tmp_path: Path):
    """run_training_pipeline gera CSVs v6, fallback sem JSONs e recarrega vínculo v6."""
    import main as main_module

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    results_dir = tmp_path / "results"
    pipelines_dir = tmp_path / "pipelines"
    context_dir = tmp_path / "context"

    observed_variants: list[str | None] = []

    def surrogate_train(
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        preprocessor: Any,
        model_name: str,
        variant_id: str | None,
    ) -> Pipeline:
        observed_variants.append(variant_id)
        pipe = Pipeline([("preprocessor", preprocessor), ("model", DummyRegressor(strategy="mean"))])
        pipe.fit(df_train, df_train["peak_ground_acceleration"])
        return pipe

    selected_variants = [
        "clusters_spectral_coefs",
        "kmeans_dist_spectral_coefs",
        "wpca_spectral_means",
    ]
    out = main_module.run_training_pipeline(
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(results_dir),
        trained_pipelines_dir=str(pipelines_dir),
        context_dir=str(context_dir),
        variants=selected_variants,
        random_state=42,
        train_fn=surrogate_train,
    )

    assert observed_variants == [None, *selected_variants]

    # experiments_results.csv contém colunas clássicas + decomposição de resíduos
    exp_csv = results_dir / "experiments_results.csv"
    assert exp_csv.is_file()
    exp_df = pd.read_csv(exp_csv)
    for col in ("model_name", "test_rmse", "test_log_rmse", "sigma_total", "tau", "phi_s2s", "phi_ss"):
        assert col in exp_df.columns
    assert set(exp_df["model_name"]) == {
        "Base Surrogate",
        *(f"Surrogate with PSA {v}" for v in selected_variants),
    }

    # paired_block_bootstrap.csv contém todas as colunas contratuais
    boot_csv = results_dir / "paired_block_bootstrap.csv"
    assert boot_csv.is_file()
    boot_df = pd.read_csv(boot_csv)
    expected_boot_cols = [
        "model_name",
        "baseline_model",
        "delta_log_rmse",
        "log_rmse_ci_lower",
        "log_rmse_ci_upper",
        "log_rmse_p_value",
        "delta_lin_rmse",
        "lin_rmse_ci_lower",
        "lin_rmse_ci_upper",
        "lin_rmse_p_value",
    ]
    assert list(boot_df.columns) == expected_boot_cols
    assert len(boot_df) == len(selected_variants)
    assert set(boot_df["baseline_model"]) == {"Base Surrogate"}

    # Vínculo v7 salvo e recarregável estritamente
    meta = json.loads((pipelines_dir / "Surrogate with PSA wpca_spectral_means.meta.json").read_text(encoding="utf-8"))
    assert meta["binding_schema_version"] == "psa_v2_model_binding_v7"
    assert meta["variant_binding"]["variant_id"] == "wpca_spectral_means"
    assert meta["variant_binding"]["encoding_mode"] == "wpca"

    reloaded = load_pipelines(
        str(pipelines_dir),
        experiment_context=out["experiment_context"],
        require_binding=True,
    )
    assert set(reloaded.keys()) == set(out["trained_pipelines"].keys())


def test_training_tuning_fallback_without_jsons(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Com USE_CLUSTER_SPECIFIC_TUNING=True e sem JSONs, fallback usa defaults sem TypeError."""
    import main as main_module

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    results_dir = tmp_path / "results_no_json"
    pipelines_dir = tmp_path / "pipelines_no_json"
    context_dir = tmp_path / "context_no_json"

    monkeypatch.setattr(config, "USE_CLUSTER_SPECIFIC_TUNING", True)

    # Verifica fallback explícito: variante -> base -> defaults dos construtores
    results_dir.mkdir(parents=True, exist_ok=True)
    base_json = results_dir / "tuning_results_rf.json"
    base_json.write_text(
        json.dumps(
            {
                "objective_metric": "neg_log_rmse",
                "best_score_neg_log_rmse": -0.5,
                "best_params": {"n_estimators": 25},
            }
        ),
        encoding="utf-8",
    )
    var_json = results_dir / "tuning_results_rf_wpca_spectral_coefs.json"
    var_json.write_text(
        json.dumps(
            {
                "objective_metric": "neg_log_rmse",
                "best_score_neg_log_rmse": -0.4,
                "best_params": {"n_estimators": 35},
            }
        ),
        encoding="utf-8",
    )
    assert main_module._get_tuned_params("rf_wpca_spectral_coefs", results_dir) == {"n_estimators": 35}
    var_json.unlink()
    assert (
        main_module._get_tuned_params("rf_wpca_spectral_coefs", results_dir)
        or main_module._get_tuned_params("rf", results_dir)
    ) == {"n_estimators": 25}
    base_json.unlink()
    assert main_module._get_tuned_params("rf_wpca_spectral_coefs", results_dir) == {}

    # Executa treinamento real (sem train_fn) para 1 variante contínua sem nenhum JSON de tuning
    # usando epochs=1 via monkeypatch em _train_evaluate_dnn para manter o teste rápido.
    orig_train_dnn = main_module._train_evaluate_dnn

    def fast_dnn(*args: Any, **kwargs: Any) -> None:
        args_list = list(args)
        args_list[4] = {**args_list[4], "epochs": 1, "n_neurons": 8}
        return orig_train_dnn(*args_list, **kwargs)

    monkeypatch.setattr(main_module, "_train_evaluate_dnn", fast_dnn)

    out = main_module.run_training_pipeline(
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        results_dir=str(results_dir),
        trained_pipelines_dir=str(pipelines_dir),
        context_dir=str(context_dir),
        variants=["wpca_spectral_coefs"],
        random_state=42,
        generate_plots=False,
    )

    assert "Deep Neural Network with PSA wpca_spectral_coefs" in out["trained_pipelines"]
    assert "Random Forest with PSA wpca_spectral_coefs" in out["trained_pipelines"]
    assert "XGBoost with PSA wpca_spectral_coefs" in out["trained_pipelines"]
    boot_df = pd.read_csv(results_dir / "paired_block_bootstrap.csv")
    assert "Deep Neural Network with PSA wpca_spectral_coefs" in set(boot_df["model_name"])
    assert np.isfinite(boot_df["delta_log_rmse"]).all()
    assert np.isfinite(boot_df["delta_lin_rmse"]).all()
