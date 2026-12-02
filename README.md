# PGA_regression_with_PSA_clusters
This is the source code for the paper: "Refining PGA Prediction Models through Pseudo-Spectral Acceleration Clustering: A Machine Learning Approach"

pip install -r requirements.txt

python -m pipreqs.pipreqs ./ --force


python run_cluster_analysis.py

python run_tuning.py --model rf --cluster none --trials 500
python run_tuning.py --model xgb --cluster none --trials 500
python run_tuning.py --model dnn --cluster none --trials 100


python main.py

python generate_figures.py

## Shared data preparation interface (`v0005`)

The shared `prepare_data` entry point lives in [`data_preparation.py`](data_preparation.py) and runs independently of modeling/training modules. See the module docstring in [`data_preparation.py`](data_preparation.py) for the canonical first-use guide (inputs, `gcmt_mw` magnitude, `seismic_id` known-station split under `known_stations_mw_stratified_v3` with global `gcmt_mw` extremes covered in pre-LOF training, six lexicographic criteria with `target_test_ratio=0.2` (`1/5`) and `random_state=42`, `magnitude_envelope` and `test_mw_within_train_envelope`, pre-LOF training history over `[0.1, 2.0]` s valid trios, `station_key -> cluster_id` maps, `v3` persistence/binding, failure modes, and the methodological boundary of magnitude interpolation scope without evaluating extrapolation outside the trained magnitude range or stability across multiple splits).

The legacy PSA CSVs (`earthquakes_psa.csv` and `earthquakes_psa_earthquakeid.csv`) have been removed. [`peak_ground_acceleration_regression_with_psa_clusters_pre_split.py`](peak_ground_acceleration_regression_with_psa_clusters_pre_split.py) and previously saved artifacts in `paper_1_results_revised/` (including `v1`/`v2` artifacts) are preserved strictly as historical references.

## Maintained consumers (`v0005`)

- `main.py`, `run_tuning.py`, `generate_figures.py`, `run_cluster_analysis.py`, `test_determinism.py`, and [`main.ipynb`](main.ipynb) all consume `prepare_data` on `publicacoes_psa/v0005` by default under `known_stations_mw_stratified_v3` (version `3.0`), using `gcmt_mw` as the analysis magnitude (preserving `magnitude` and `magnitude_type` as metadata) and `seismic_id` as the Event/group identifier.
- `main.py` and `main.ipynb` persist `experiment_context` (`psa_v2_experiment_context_v3`) and bind saved pipelines via `.meta.json` (`psa_v2_model_binding_v3`, `save_pipelines(..., experiment_context=...)`). Loading pipelines with `LOAD_TRAINED_MODELS=True` or `load_pipelines(..., experiment_context=..., require_binding=True)` validates compatibility and rejects `v1`/`v2` or legacy artifacts (such as those in `paper_1_results_revised/`) or mismatched contexts with an explicit `ValueError`. See the module docstrings in [`main.py`](main.py) and [`run_tuning.py`](run_tuning.py) for examples and diagnostics.

## Determinism verification (`v0005`)

- Run `python test_determinism.py` to execute `prepare_data(use_v2=True, cluster_col="all")` twice with the same inputs, configuration, and `config.RANDOM_STATE`, propagating `AssertionError` (non-zero exit code) on any divergence. See the module docstring in [`test_determinism.py`](test_determinism.py) for the canonical first-use guide, expected outputs, and methodological boundaries (internal tuning folds, DNN preprocessing, and unseen-station generalization remain separate).