# PGA_regression_with_PSA_clusters
This is the source code for the paper: "Refining PGA Prediction Models through Pseudo-Spectral Acceleration Clustering: A Machine Learning Approach"

pip install -r requirements.txt

python -m pipreqs.pipreqs ./ --force


python run_cluster_analysis.py

python run_tuning.py --model rf --encoding none --trials 500
python run_tuning.py --model xgb --encoding none --trials 500
python run_tuning.py --model dnn --encoding none --trials 100
python run_tuning.py --model rf --variant soil_class --trials 500
python run_tuning.py --model xgb --variant soil_class --trials 500
python run_tuning.py --model dnn --variant soil_class --trials 100
python run_tuning.py --model xgb --encoding all --trials 500  # alias retrocompatível: --cluster all


python main.py

python run_multisplit.py

python generate_figures.py

## Shared data preparation interface (`v0005`)

For a concise summary of how `earthquakes_pga.csv` and `publicacoes_psa/v0005` were generated and curated upstream in `pga_psa_preprocessing`, see [`docs/origem-dados-pga-psa.md`](docs/origem-dados-pga-psa.md).

The shared `prepare_data` entry point lives in [`data_preparation.py`](data_preparation.py) and runs independently of modeling/training modules. See the module docstring in [`data_preparation.py`](data_preparation.py) for the canonical first-use guide (inputs, five GMPE features in `V2_MODEL_NUM_FEATURES` — `gcmt_mw`, `log_hypocentral_distance`, `calculated_hypocentral_distance`, `log_depth`, `source_off_shore` —, `seismic_id` known-station split under `known_stations_mw_stratified_v3` with global `gcmt_mw` extremes covered in pre-LOF training, six lexicographic criteria with `target_test_ratio=0.2` (`1/5`) and `random_state=42`, `magnitude_envelope` and `test_mw_within_train_envelope`, the three active pre-LOF training spectral profiles (`spectral_coefs`, `spectral_means`, `spectral_horiz_means`) in `ln(H/V)` and `δS2S` over `[0.1, 2.0]` s valid trios, `sqrt(Δ ln T)`-weighted `KMeans` (`n_init=50`, no `MinMaxScaler`, `OPTIMAL_K_VALUES = {4, 4, 3}`) and `wPCA` (`PCA(svd_solver="full")` with `n_components = K` and `"max_abs_loading_positive"`) producing three Station Spectral Encodings (`hard_kmeans`, `kmeans_dist`, `wpca`) per profile, the isolated `soil_class` reported-soil baseline (4 consolidated macroclasses per station), `v7` persistence/binding with `site_encoding_policy`, `reported_soil_policy` and `variant_binding`, failure modes, and the methodological boundary of magnitude interpolation scope).

The legacy PSA CSVs (`earthquakes_psa.csv` and `earthquakes_psa_earthquakeid.csv`), the `use_v2=False` fallback, its dead modules (`data_loader`, `clustering`), and the pre-split historical monolith script have been removed. Previously saved artifacts in `paper_1_results_revised/` (including `v1`/`v2`/`v3`/`v4` artifacts and legacy tuning JSONs) are preserved strictly as historical references and are rejected on reload.

## Maintained consumers (`v0005` / `v7`)

- `main.py`, `run_tuning.py`, `run_multisplit.py`, `generate_figures.py`, `run_cluster_analysis.py`, `test_determinism.py`, and [`main.ipynb`](main.ipynb) all consume `prepare_data` on `publicacoes_psa/v0005` by default under `known_stations_mw_stratified_v3` (version `3.0`), using `gcmt_mw` as the analysis magnitude (preserving `magnitude` and `magnitude_type` as metadata) and `seismic_id` as the Event/group identifier.
- `main.py` and `main.ipynb` persist `experiment_context` (`psa_v2_experiment_context_v7`, recording `model_num_features`, `outlier_features`, `site_encoding_policy`, `reported_soil_policy`, and `site_encodings`) and bind saved pipelines via `.meta.json` (`psa_v2_model_binding_v7`, `save_pipelines(..., experiment_context=...)`). Loading pipelines with `LOAD_TRAINED_MODELS=True` or `load_pipelines(..., experiment_context=..., require_binding=True)` validates compatibility and rejects `v1`–`v6` or legacy artifacts (such as those in `paper_1_results_revised/`) or mismatched contexts with an explicit `ValueError`.
- Scientific evaluation reports linear PGA and `log(PGA)` metrics (`test_log_rmse`, `log_r2`), sequential empirical residual decomposition in `ln(PGA)` (`sigma_total`, `tau`, `phi_s2s`, `phi_ss`), station-level reported-soil audit (`soil_class_station_audit.csv`), paired block bootstrap by `seismic_id` (`paired_block_bootstrap.csv`, comparing `soil_class` and PSA variants against `none` and PSA variants directly against `soil_class`), and 5-split MILP validation (`run_multisplit.py` -> `multisplit_validation_per_split.csv`, `multisplit_validation_summary.csv`, including `soil_class`). `run_tuning.py` supports `--encoding` (`none`, `soil_class`, `hard_kmeans`, `kmeans_dist`, `wpca`, `all`) and `--variant`, optimizing `objective_metric="neg_log_rmse"` (`best_score_neg_log_rmse`).
- `run_cluster_analysis.py` generates `k_evaluation_<rep>.png`, `silhouette_visualizer_<rep>.png`, and `wpca_scree_<rep>.png` exclusively for the three active PSA profiles; `generate_figures.py` produces `fig_01`–`fig_09`, `fig_11`–`fig_14` (using `predict_linear_pga` for TTR and DNN), and `fig_15`–`fig_16` comparing `Baseline (No Site)`, `Reported Soil` (`soil_class`), `Hard K-Means`, `K-Means Dist`, and `wPCA`. See the module docstrings in [`main.py`](main.py), [`run_tuning.py`](run_tuning.py), and [`run_multisplit.py`](run_multisplit.py) for examples and diagnostics.

## Determinism verification (`v0005`)

- Run `python test_determinism.py` to execute `prepare_data(use_v2=True, cluster_col="all")` twice with the same inputs, configuration, and `config.RANDOM_STATE`, propagating `AssertionError` (non-zero exit code) on any divergence. See the module docstring in [`test_determinism.py`](test_determinism.py) for the canonical first-use guide, expected outputs, and methodological boundaries (internal tuning folds, DNN preprocessing, and unseen-station generalization remain separate).