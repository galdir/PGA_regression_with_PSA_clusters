# PGA_regression_with_PSA_clusters
This is the source code for the paper: "Refining PGA Prediction Models through Pseudo-Spectral Acceleration Clustering: A Machine Learning Approach"

pip install -r requirements.txt

python -m pipreqs.pipreqs ./ --force


python run_cluster_analysis.py

python run_tuning.py --model rf --cluster none --trials 500
python run_tuning.py --model xgb --cluster none --trials 500
python run_tuning.py --model dnn --cluster none --trials 100
python run_tuning.py --model xgb --cluster all --trials 500


python main.py

python generate_figures.py

## Shared data preparation interface (`v0005`)

For a concise summary of how `earthquakes_pga.csv` and `publicacoes_psa/v0005` were generated and curated upstream in `pga_psa_preprocessing`, see [`docs/origem-dados-pga-psa.md`](docs/origem-dados-pga-psa.md).

The shared `prepare_data` entry point lives in [`data_preparation.py`](data_preparation.py) and runs independently of modeling/training modules. See the module docstring in [`data_preparation.py`](data_preparation.py) for the canonical first-use guide (inputs, five GMPE features in `V2_MODEL_NUM_FEATURES` — `gcmt_mw`, `log_hypocentral_distance`, `calculated_hypocentral_distance`, `log_depth`, `source_off_shore` —, `seismic_id` known-station split under `known_stations_mw_stratified_v3` with global `gcmt_mw` extremes covered in pre-LOF training, six lexicographic criteria with `target_test_ratio=0.2` (`1/5`) and `random_state=42`, `magnitude_envelope` and `test_mw_within_train_envelope`, pre-LOF training spectral profiles in `ln(H/V)` and `δS2S` over `[0.1, 2.0]` s valid trios, `sqrt(Δ ln T)`-weighted `KMeans` (`n_init=50`, no `MinMaxScaler`) producing `station_key -> cluster_id` maps, `v5` persistence/binding with `clustering_policy`, failure modes, and the methodological boundary of magnitude interpolation scope without evaluating extrapolation outside the trained magnitude range or stability across multiple splits).

The legacy PSA CSVs (`earthquakes_psa.csv` and `earthquakes_psa_earthquakeid.csv`), the `use_v2=False` fallback, its dead modules (`data_loader`, `clustering`), and the pre-split historical monolith script have been removed. Previously saved artifacts in `paper_1_results_revised/` (including `v1`/`v2`/`v3`/`v4` artifacts and legacy tuning JSONs) are preserved strictly as historical references and are rejected on reload.

## Maintained consumers (`v0005`)

- `main.py`, `run_tuning.py`, `generate_figures.py`, `run_cluster_analysis.py`, `test_determinism.py`, and [`main.ipynb`](main.ipynb) all consume `prepare_data` on `publicacoes_psa/v0005` by default under `known_stations_mw_stratified_v3` (version `3.0`), using `gcmt_mw` as the analysis magnitude (preserving `magnitude` and `magnitude_type` as metadata) and `seismic_id` as the Event/group identifier.
- `main.py` and `main.ipynb` persist `experiment_context` (`psa_v2_experiment_context_v6`, recording `model_num_features`, `outlier_features`, `site_encoding_policy`, and `site_encodings`) and bind saved pipelines via `.meta.json` (`psa_v2_model_binding_v6`, `save_pipelines(..., experiment_context=...)`). Loading pipelines with `LOAD_TRAINED_MODELS=True` or `load_pipelines(..., experiment_context=..., require_binding=True)` validates compatibility and rejects `v1`–`v5` or legacy artifacts (such as those in `paper_1_results_revised/`) or mismatched contexts with an explicit `ValueError`. Both linear PGA and natural-log `log(PGA)` metrics (`test_log_rmse`, `log_r2`) are reported, and `run_tuning.py` optimizes `objective_metric="neg_log_rmse"` (`best_score_neg_log_rmse`). See the module docstrings in [`main.py`](main.py) and [`run_tuning.py`](run_tuning.py) for examples and diagnostics.

## Determinism verification (`v0005`)

- Run `python test_determinism.py` to execute `prepare_data(use_v2=True, cluster_col="all")` twice with the same inputs, configuration, and `config.RANDOM_STATE`, propagating `AssertionError` (non-zero exit code) on any divergence. See the module docstring in [`test_determinism.py`](test_determinism.py) for the canonical first-use guide, expected outputs, and methodological boundaries (internal tuning folds, DNN preprocessing, and unseen-station generalization remain separate).