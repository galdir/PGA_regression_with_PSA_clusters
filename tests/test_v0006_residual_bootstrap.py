"""Testes unitários para decomposição de resíduos, block bootstrap pareado e escala linear (v6)."""

from __future__ import annotations

import numpy as np
import pytest


def test_compute_residual_decomposition_recovers_exact_components():
    """Recupera exatamente tau, phi_s2s, phi_ss, bias_mean e sigma_total em dados sintéticos."""
    from evaluation import compute_residual_decomposition

    # 3 eventos x 2 estações = 6 registros balanceados
    # Efeito de evento desejado (média 0): [-0.2, 0.0, 0.2] -> ddof=1 std = 0.2
    # Efeito de estação desejado (média 0): [-0.15, 0.15] -> ddof=1 std = sqrt((0.0225+0.0225)/1) = sqrt(0.045)
    # Viés constante mu = 0.1, delta_ws = 0
    events = ["E1", "E1", "E2", "E2", "E3", "E3"]
    stations = ["S1", "S2", "S1", "S2", "S1", "S2"]
    event_effects = np.array([-0.2, -0.2, 0.0, 0.0, 0.2, 0.2])
    station_effects = np.array([-0.15, 0.15, -0.15, 0.15, -0.15, 0.15])
    bias = 0.1
    # r_es = ln(y_true) - ln(y_pred)
    r_es = bias + event_effects + station_effects

    y_pred = np.ones(6, dtype=float)
    y_true = np.exp(r_es)

    result = compute_residual_decomposition(y_true, y_pred, events, stations)

    assert set(result.keys()) == {
        "sigma_total",
        "bias_mean",
        "tau",
        "phi_s2s",
        "phi_ss",
        "n_records",
        "n_events",
        "n_stations",
    }
    assert result["n_records"] == 6
    assert result["n_events"] == 3
    assert result["n_stations"] == 2
    assert result["bias_mean"] == pytest.approx(0.1, abs=1e-12)
    assert result["sigma_total"] == pytest.approx(float(np.sqrt(np.mean(r_es**2))), abs=1e-12)
    assert result["tau"] == pytest.approx(0.2, abs=1e-12)
    assert result["phi_s2s"] == pytest.approx(float(np.std([-0.15, 0.15], ddof=1)), abs=1e-12)
    assert result["phi_ss"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "events,stations,expected_zero_keys",
    [
        (["E1", "E1", "E1"], ["S1", "S2", "S3"], ["tau"]),
        (["E1", "E2", "E3"], ["S1", "S1", "S1"], ["phi_s2s"]),
        (["E1"], ["S1"], ["tau", "phi_s2s", "phi_ss"]),
    ],
)
def test_compute_residual_decomposition_handles_degenerate_counts(
    events: list[str],
    stations: list[str],
    expected_zero_keys: list[str],
):
    """Casos degenerados (1 evento, 1 estação ou 1 registro) retornam 0.0 sem NaN."""
    from evaluation import compute_residual_decomposition

    n = len(events)
    y_true = np.exp(np.linspace(0.1, 0.3, n))
    y_pred = np.ones(n, dtype=float)

    result = compute_residual_decomposition(y_true, y_pred, events, stations)
    for key in expected_zero_keys:
        assert result[key] == 0.0
    for value in result.values():
        assert np.isfinite(value)


def test_compute_residual_decomposition_validates_inputs():
    """Valida positividade, finitude e comprimentos iguais em compute_residual_decomposition."""
    from evaluation import compute_residual_decomposition

    with pytest.raises(ValueError, match="comprimento"):
        compute_residual_decomposition([1.0, 2.0], [1.0], ["E1", "E2"], ["S1", "S2"])

    with pytest.raises(ValueError, match="positivos|finitos"):
        compute_residual_decomposition([0.0, 2.0], [1.0, 2.0], ["E1", "E2"], ["S1", "S2"])

    with pytest.raises(ValueError, match="ausentes"):
        compute_residual_decomposition([1.0, 2.0], [1.0, 2.0], ["E1", None], ["S1", "S2"])


def test_compute_paired_block_bootstrap_determinism_order_invariance_and_signal():
    """Block bootstrap é determinístico, invariante à ordem das linhas e distingue melhoria de ruído nulo."""
    from evaluation import compute_paired_block_bootstrap

    rng = np.random.default_rng(123)
    events = np.repeat([f"EV_{i:02d}" for i in range(20)], 3)
    y_true = np.exp(rng.normal(0.0, 0.5, size=len(events)))
    # Modelo consistentemente melhor que o baseline em todos os eventos
    y_pred_baseline = y_true * np.exp(rng.normal(0.0, 0.35, size=len(events)))
    y_pred_better = y_true * np.exp(rng.normal(0.0, 0.08, size=len(events)))

    result_original = compute_paired_block_bootstrap(
        y_true,
        y_pred_better,
        y_pred_baseline,
        events,
        n_bootstrap=300,
        confidence=0.90,
        random_state=42,
    )
    expected_keys = {
        "delta_log_rmse",
        "log_rmse_ci_lower",
        "log_rmse_ci_upper",
        "log_rmse_p_value",
        "delta_lin_rmse",
        "lin_rmse_ci_lower",
        "lin_rmse_ci_upper",
        "lin_rmse_p_value",
        "n_bootstrap",
        "n_events",
        "confidence",
    }
    assert set(result_original.keys()) == expected_keys
    assert result_original["n_bootstrap"] == 300
    assert result_original["n_events"] == 20
    assert result_original["confidence"] == pytest.approx(0.90)
    assert result_original["delta_log_rmse"] < 0.0
    assert result_original["log_rmse_ci_upper"] < 0.0
    assert result_original["log_rmse_p_value"] < 0.05

    # Invariância à ordem das linhas (permutação)
    perm = np.random.default_rng(999).permutation(len(events))
    res_perm = compute_paired_block_bootstrap(
        y_true[perm],
        y_pred_better[perm],
        y_pred_baseline[perm],
        events[perm],
        n_bootstrap=300,
        confidence=0.90,
        random_state=42,
    )
    for k in expected_keys:
        assert res_perm[k] == pytest.approx(result_original[k], abs=1e-12)

    # Ruído nulo: predições idênticas -> delta = 0 e p-valor = 1.0
    res_null = compute_paired_block_bootstrap(
        y_true,
        y_pred_baseline,
        y_pred_baseline,
        events,
        n_bootstrap=100,
        confidence=0.95,
        random_state=42,
    )
    assert res_null["delta_log_rmse"] == pytest.approx(0.0, abs=1e-12)
    assert res_null["delta_lin_rmse"] == pytest.approx(0.0, abs=1e-12)
    assert res_null["log_rmse_p_value"] == pytest.approx(1.0, abs=1e-12)
    assert res_null["lin_rmse_p_value"] == pytest.approx(1.0, abs=1e-12)


def test_compute_paired_block_bootstrap_validates_inputs_and_dynamic_confidence():
    """Valida n_bootstrap, confidence, comprimentos e largura do IC conforme confidence."""
    from evaluation import compute_paired_block_bootstrap

    rng = np.random.default_rng(7)
    events = np.repeat([f"E{i}" for i in range(12)], 2)
    y_true = np.exp(rng.normal(0.0, 0.3, size=len(events)))
    y_pred_model = y_true * np.exp(rng.normal(0.0, 0.1, size=len(events)))
    y_pred_baseline = y_true * np.exp(rng.normal(0.0, 0.25, size=len(events)))

    with pytest.raises(ValueError, match="n_bootstrap"):
        compute_paired_block_bootstrap(y_true, y_pred_model, y_pred_baseline, events, n_bootstrap=0)
    with pytest.raises(ValueError, match="confidence"):
        compute_paired_block_bootstrap(y_true, y_pred_model, y_pred_baseline, events, confidence=1.0)
    with pytest.raises(ValueError, match="confidence"):
        compute_paired_block_bootstrap(y_true, y_pred_model, y_pred_baseline, events, confidence=0.0)
    with pytest.raises(ValueError, match="comprimento"):
        compute_paired_block_bootstrap(y_true[:-1], y_pred_model, y_pred_baseline, events)

    res_80 = compute_paired_block_bootstrap(
        y_true, y_pred_model, y_pred_baseline, events, n_bootstrap=200, confidence=0.80, random_state=42
    )
    res_99 = compute_paired_block_bootstrap(
        y_true, y_pred_model, y_pred_baseline, events, n_bootstrap=200, confidence=0.99, random_state=42
    )
    assert (res_99["log_rmse_ci_upper"] - res_99["log_rmse_ci_lower"]) > (
        res_80["log_rmse_ci_upper"] - res_80["log_rmse_ci_lower"]
    )


def test_predict_linear_pga_normalizes_dnn_and_preserves_ttr():
    """predict_linear_pga aplica np.exp apenas para Deep Neural Network* e mantém TTR direto."""
    import pandas as pd
    from evaluation import predict_linear_pga

    class _DummyPipeline:
        def __init__(self, out):
            self._out = np.asarray(out, dtype=float)

        def predict(self, df):
            return self._out

    df = pd.DataFrame({"x": [1.0, 2.0]})
    dnn_pipe = _DummyPipeline([0.0, 1.0])
    ttr_pipe = _DummyPipeline([2.5, 4.0])

    dnn_preds = predict_linear_pga("Deep Neural Network with PSA wpca_spectral_coefs", dnn_pipe, df)
    ttr_preds = predict_linear_pga("Random Forest with PSA wpca_spectral_coefs", ttr_pipe, df)

    np.testing.assert_allclose(dnn_preds, [1.0, np.e], rtol=1e-12)
    np.testing.assert_allclose(ttr_preds, [2.5, 4.0], rtol=1e-12)


def test_save_experiments_results_supports_extra_metrics_and_preserves_six_cols(tmp_path):
    """save_experiments_results mantém 6 colunas por padrão e grava 10 quando extra_metrics é fornecido."""
    import pandas as pd
    from evaluation import save_experiments_results

    experiments = {
        "Baseline RF": [0.5, 0.8, 0.4, 0.6, 0.3, 0.75],
    }

    legacy_csv = tmp_path / "legacy.csv"
    save_experiments_results(experiments, str(legacy_csv))
    df_legacy = pd.read_csv(legacy_csv)
    assert list(df_legacy.columns) == [
        "model_name",
        "test_rmse",
        "r2",
        "conf_interval_lower",
        "conf_interval_upper",
        "test_log_rmse",
        "log_r2",
    ]

    extended_csv = tmp_path / "extended.csv"
    extra = {
        "Baseline RF": {
            "sigma_total": 0.42,
            "tau": 0.21,
            "phi_s2s": 0.18,
            "phi_ss": 0.31,
        }
    }
    save_experiments_results(experiments, str(extended_csv), extra_metrics=extra)
    df_ext = pd.read_csv(extended_csv)
    assert list(df_ext.columns) == [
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
    ]
    assert df_ext.loc[0, "sigma_total"] == pytest.approx(0.42)
    assert df_ext.loc[0, "tau"] == pytest.approx(0.21)
    assert df_ext.loc[0, "phi_s2s"] == pytest.approx(0.18)
    assert df_ext.loc[0, "phi_ss"] == pytest.approx(0.31)



