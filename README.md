# PGA_regression_with_PSA_clusters
This is the source code for the paper: "Refining PGA Prediction Models through Pseudo-Spectral Acceleration Clustering: A Machine Learning Approach"

pip install -r requirements.txt

python -m pipreqs.pipreqs ./ --force


python run_cluster_analysis.py

python run_tuning.py --model rf --cluster clusters_spectral_coefs

python .\main.py

## Shared data preparation interface

The shared `prepare_data` entry point lives in [`data_preparation.py`](data_preparation.py) and runs independently of modeling/training modules. See the module docstring in [`data_preparation.py`](data_preparation.py) for the canonical usage guide, prerequisites, and details on the transitory legacy adapter (`prepare_legacy_data`).