"""Testes públicos da validação multi-split determinística em partições MILP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from test_v0005_training_tuning import _make_training_fixture


def _surrogate_train_fn(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    preprocessor: Any,
    model_name: str,
    variant_id: str | None,
) -> Pipeline:
    del df_test, model_name, variant_id
    pipe = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", DummyRegressor(strategy="mean")),
        ]
    )
    pipe.fit(df_train, df_train["peak_ground_acceleration"])
    return pipe


def test_run_multisplit_validation_produces_distinct_splits_and_csvs(
    tmp_path: Path,
) -> None:
    """run_multisplit_validation gera partições MILP distintas e grava os dois CSVs."""
    from run_multisplit import run_multisplit_validation

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    results_dir = tmp_path / "results_multisplit"

    out = run_multisplit_validation(
        n_splits=3,
        initial_seed=42,
        variants=["clusters_spectral_coefs", "wpca_spectral_coefs"],
        results_dir=results_dir,
        pga_path=pga_path,
        psa_v2_dir=psa_dir,
        prep_config=cfg,
        train_fn=_surrogate_train_fn,
        use_tuned_params=False,
    )

    per_split_path = results_dir / "multisplit_validation_per_split.csv"
    summary_path = results_dir / "multisplit_validation_summary.csv"
    assert per_split_path.is_file()
    assert summary_path.is_file()

    per_split_df = pd.read_csv(per_split_path)
    summary_df = pd.read_csv(summary_path)

    expected_cols = [
        "split_index",
        "seed",
        "test_events",
        "model_name",
        "test_rmse",
        "r2",
        "test_log_rmse",
        "log_r2",
        "sigma_total",
        "tau",
        "phi_s2s",
        "phi_ss",
    ]
    assert list(per_split_df.columns) == expected_cols
    assert sorted(per_split_df["split_index"].unique().tolist()) == [1, 2, 3]
    assert sorted(per_split_df["seed"].unique().tolist()) == [42, 43, 44]

    # 3 modelos (Base Surrogate + 2 variantes) x 3 splits = 9 linhas
    assert len(per_split_df) == 9

    # Cada split deve ter conjunto distinto de eventos de teste
    test_event_sets = [
        frozenset(str(val).split(";"))
        for val in per_split_df.drop_duplicates("split_index")["test_events"]
    ]
    assert len(set(test_event_sets)) == 3

    # Summary deve bater com média e desvio-padrão amostral (ddof=1)
    assert set(summary_df["model_name"]) == set(per_split_df["model_name"])
    for model_name, grp in per_split_df.groupby("model_name"):
        row = summary_df.loc[summary_df["model_name"] == model_name].iloc[0]
        assert np.isclose(row["test_rmse_mean"], grp["test_rmse"].mean())
        assert np.isclose(row["test_rmse_std"], grp["test_rmse"].std(ddof=1))
        assert np.isclose(row["tau_mean"], grp["tau"].mean())
        assert np.isclose(row["phi_s2s_std"], grp["phi_s2s"].std(ddof=1))

    assert "per_split_df" in out and "summary_df" in out


def test_split_1_matches_official_and_preserves_hard_constraints(
    tmp_path: Path,
) -> None:
    """Split 1 reproduz o protocolo oficial e todos os splits preservam restrições duras."""
    from data_preparation import prepare_data
    from test_v0005_split import _assign_stratum_oracle
    from run_multisplit import run_multisplit_validation

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    official = prepare_data(
        cluster_col="all",
        pga_path=pga_path,
        psa_v2_dir=psa_dir,
        random_state=42,
        use_v2=True,
        prep_config=cfg,
    )
    assert official.test_df is not None
    official_test_events = sorted(
        official.test_df["seismic_id"].astype(str).str.strip().unique().tolist()
    )

    out = run_multisplit_validation(
        n_splits=3,
        initial_seed=42,
        variants=["clusters_spectral_coefs"],
        results_dir=tmp_path / "res",
        pga_path=pga_path,
        psa_v2_dir=psa_dir,
        prep_config=cfg,
        train_fn=_surrogate_train_fn,
        use_tuned_params=False,
    )

    splits = out["splits"]
    assert splits[0]["test_event_ids"] == official_test_events

    for rec in splits:
        prep = rec["prepared"]
        train_pre = prep.train_pre_lof_df
        test_df = prep.test_df
        assert train_pre is not None and test_df is not None

        # Estações conhecidas
        assert set(test_df["station_key"]).issubset(set(train_pre["station_key"]))

        # Extremos globais de gcmt_mw retidos no treino pré-LOF
        eligible_mw = pd.to_numeric(prep.eligible_df["gcmt_mw"])
        train_mw = pd.to_numeric(train_pre["gcmt_mw"])
        assert float(train_mw.min()) == float(eligible_mw.min())
        assert float(train_mw.max()) == float(eligible_mw.max())

        # Todos os 4 estratos presentes em treino pré-LOF e teste
        train_strata = {_assign_stratum_oracle(float(m)) for m in train_mw}
        test_strata = {
            _assign_stratum_oracle(float(m)) for m in pd.to_numeric(test_df["gcmt_mw"])
        }
        assert len(train_strata) == 4
        assert len(test_strata) == 4


def test_multisplit_recalculates_encodings_without_test_psa_leakage(
    tmp_path: Path,
) -> None:
    """Alterar séries PSA apenas dos eventos de teste de um split não altera seus perfis/codificações."""
    from test_v0005_clustering import _build_custom_v2_fixture
    from run_multisplit import run_multisplit_validation

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path / "base")
    out_base = run_multisplit_validation(
        n_splits=2,
        initial_seed=42,
        variants=["clusters_spectral_coefs", "kmeans_dist_spectral_coefs", "wpca_spectral_coefs"],
        results_dir=tmp_path / "res_base",
        pga_path=pga_path,
        psa_v2_dir=psa_dir,
        prep_config=cfg,
        train_fn=_surrogate_train_fn,
        use_tuned_params=False,
    )

    split2_test_events = set(out_base["splits"][1]["test_event_ids"])

    # Reconstrói publicação PSA v2 válida perturbando apenas as séries dos eventos de teste do split 2
    pga_rows = pd.read_csv(pga_path).to_dict(orient="records")
    series_df = pd.read_csv(psa_dir / "psa_series.csv")
    records_df = pd.read_csv(psa_dir / "psa_records.csv")
    perturbed_rids = set(
        records_df.loc[
            records_df["seismic_id"].astype(str).isin(split2_test_events), "record_id"
        ].astype(str)
    )
    perturbed_sids = {
        str(sid)
        for sid in series_df.loc[
            series_df["record_id"].astype(str).isin(perturbed_rids), "series_id"
        ]
    }
    spectra_df = pd.read_csv(psa_dir / "psa_spectra.csv")
    periods = spectra_df["period_s"].astype(float).tolist()
    spectra_by_series = {
        col: spectra_df[col].astype(float).tolist()
        for col in spectra_df.columns
        if col != "period_s"
    }
    assert len(perturbed_sids) > 0
    for sid in perturbed_sids:
        spectra_by_series[sid] = [v * 1000.0 + 999.0 for v in spectra_by_series[sid]]

    pga_pert_path, psa_pert_dir = _build_custom_v2_fixture(
        tmp_path / "pert",
        pga_rows=pga_rows,
        periods=periods,
        spectra_by_series=spectra_by_series,
    )

    out_pert = run_multisplit_validation(
        n_splits=2,
        initial_seed=42,
        variants=["clusters_spectral_coefs", "kmeans_dist_spectral_coefs", "wpca_spectral_coefs"],
        results_dir=tmp_path / "res_pert",
        pga_path=pga_pert_path,
        psa_v2_dir=psa_pert_dir,
        prep_config=cfg,
        train_fn=_surrogate_train_fn,
        use_tuned_params=False,
    )

    prep_base_2 = out_base["splits"][1]["prepared"]
    prep_pert_2 = out_pert["splits"][1]["prepared"]
    assert prep_base_2.site_encoding_maps == prep_pert_2.site_encoding_maps
    assert prep_base_2.wpca_explained_variance == prep_pert_2.wpca_explained_variance


def test_multisplit_raises_runtime_error_when_n_splits_exceeds_feasible_partitions(
    tmp_path: Path,
) -> None:
    """Exceder o número de partições viáveis distintas levanta RuntimeError explícito."""
    from run_multisplit import run_multisplit_validation

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)
    with pytest.raises(RuntimeError, match="partições viáveis distintas"):
        run_multisplit_validation(
            n_splits=10,
            initial_seed=42,
            variants=["clusters_spectral_coefs"],
            results_dir=tmp_path / "res_infeasible",
            pga_path=pga_path,
            psa_v2_dir=psa_dir,
            prep_config=cfg,
            train_fn=_surrogate_train_fn,
            use_tuned_params=False,
        )


def test_multisplit_normalizes_dnn_predictions_and_supports_cli(
    tmp_path: Path,
) -> None:
    """Modelos Deep Neural Network são normalizados via predict_linear_pga e CLI funciona."""
    from sklearn.base import BaseEstimator, RegressorMixin
    from run_multisplit import main as multisplit_cli, run_multisplit_validation

    class _LogDummyRegressor(BaseEstimator, RegressorMixin):
        def fit(self, X: Any, y: Any) -> "_LogDummyRegressor":
            self.log_mean_ = float(np.mean(np.log(np.asarray(y, dtype=float))))
            return self

        def predict(self, X: Any) -> np.ndarray:
            return np.full(len(X), self.log_mean_, dtype=float)

    def _dnn_surrogate_train_fn(
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        preprocessor: Any,
        model_name: str,
        variant_id: str | None,
    ) -> Pipeline:
        del df_test, model_name, variant_id
        pipe = Pipeline([("preprocessor", preprocessor), ("model", _LogDummyRegressor())])
        pipe.fit(df_train, df_train["peak_ground_acceleration"])
        return pipe

    pga_path, psa_dir, cfg = _make_training_fixture(tmp_path)

    # Verifica CLI executando com argumentos explícitos
    cli_results = tmp_path / "cli_res"
    multisplit_cli(
        [
            "--n-splits",
            "2",
            "--initial-seed",
            "42",
            "--variants",
            "clusters_spectral_coefs",
            "--results-dir",
            str(cli_results),
            "--pga-path",
            str(pga_path),
            "--psa-v2-dir",
            str(psa_dir),
            "--no-tuned-params",
        ]
    )
    assert (cli_results / "multisplit_validation_per_split.csv").is_file()
    assert (cli_results / "multisplit_validation_summary.csv").is_file()

    # Verifica predict_linear_pga quando modelo tem prefixo Deep Neural Network
    from unittest.mock import patch
    import run_multisplit as rm

    with patch.object(
        rm,
        "_train_single_split",
        side_effect=lambda df_tr, df_te, **kw: {
            "Deep Neural Network": _dnn_surrogate_train_fn(
                df_tr, df_te, rm.get_variant_preprocessor(None), "Deep Neural Network", None
            )
        },
    ):
        out = run_multisplit_validation(
            n_splits=2,
            initial_seed=42,
            variants=[],
            results_dir=tmp_path / "dnn_norm_res",
            pga_path=pga_path,
            psa_v2_dir=psa_dir,
            prep_config=cfg,
            use_tuned_params=False,
        )
    per_split = out["per_split_df"]
    # Se não normalizasse exp(log_pga), test_rmse seria ~20 (erro entre ~3 e ~22) em vez de < 10
    assert (per_split["test_rmse"] < 10.0).all()

