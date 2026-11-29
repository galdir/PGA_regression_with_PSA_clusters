# PGA_regression_with_PSA_clusters
This is the source code for the paper: "Refining PGA Prediction Models through Pseudo-Spectral Acceleration Clustering: A Machine Learning Approach"

pip install -r requirements.txt

python -m pipreqs.pipreqs ./ --force


python run_cluster_analysis.py

python run_tuning.py --model rf --cluster clusters_spectral_coefs

python .\main.py

## Shared data preparation interface

The shared `prepare_data` entry point lives in [`data_preparation.py`](data_preparation.py) and runs independently of modeling/training modules. See the module docstring in [`data_preparation.py`](data_preparation.py) for the canonical usage guide, prerequisites, and details on the transitory legacy adapter (`prepare_legacy_data`).

## Training and tuning flows (`v0005`)

- `run_tuning.py`, `main.py`, and [`main.ipynb`](main.ipynb) consume `prepare_data(use_v2=True, ...)` (`publicacoes_psa/v0005` by default), using `gcmt_mw` as the analysis magnitude (preserving `magnitude` and `magnitude_type` as metadata) and `seismic_id` as the Event/group identifier.
- `main.py` and `main.ipynb` persist `experiment_context` and bind saved pipelines via `.meta.json` (`save_pipelines(..., experiment_context=...)`). Loading pipelines with `LOAD_TRAINED_MODELS=True` or `load_pipelines(..., experiment_context=..., require_binding=True)` validates compatibility and rejects legacy artifacts (such as those in `paper_1_results_revised/`) or mismatched contexts with an explicit `ValueError`. See the module docstrings in [`main.py`](main.py) and [`run_tuning.py`](run_tuning.py) for examples and diagnostics.

## Determinism verification (`v0005`)

- Run `python test_determinism.py` to execute `prepare_data(use_v2=True, cluster_col="all")` twice with the same inputs, configuration, and `config.RANDOM_STATE`, propagating `AssertionError` (non-zero exit code) on any divergence. See the module docstring in [`test_determinism.py`](test_determinism.py) for the canonical first-use guide, expected outputs, and methodological boundaries (internal tuning folds, DNN preprocessing, and unseen-station generalization remain separate).