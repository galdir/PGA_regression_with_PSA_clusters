"""Script de execução para busca de hiperparâmetros (Hyperparameter Tuning).

Objetivo
--------
Isolar a etapa de otimização de hiperparâmetros (Random Forest, XGBoost e
Deep Neural Network) utilizando exclusivamente a preparação compartilhada no
contrato PSA v2 (``publicacoes_psa/v0005`` por padrão), com ``gcmt_mw`` como
magnitude da análise e ``seismic_id`` como identidade de Evento nos grupos de
validação cruzada (``GroupKFold``).

Pré-requisitos e entradas
-------------------------
- Catálogo PGA (padrão: ``config.RAW_EARTHQUAKES_PGA_PATH``) e diretório da
  publicação PSA v2 (padrão: ``config.DEFAULT_PSA_V2_DIR`` = ``publicacoes_psa/v0005``).
- Os dados são carregados e preparados via ``data_preparation.prepare_data(use_v2=True, ...)``,
  compartilhando o protocolo estratificado por ``gcmt_mw`` em estações
  conhecidas (``known_stations_mw_stratified_v3``, com cobertura dos extremos
  globais de ``gcmt_mw`` no treino pré-LOF em escopo de interpolação em
  magnitude), remoção de outliers (LOF) e perfis/clusters exclusivos de treino
  do fluxo principal (``main.py``). Consulte o guia canônico em
  ``data_preparation.py`` (e o ADR 0004) para detalhes do protocolo, restrições
  e critérios lexicográficos.

Como executar
-------------
.. code-block:: bash

    # Otimizar XGBoost base (sem clusters) com 100 tentativas
    python run_tuning.py --model xgb --trials 100

    # Otimizar Random Forest base com 500 tentativas (padrão)
    python run_tuning.py --model rf

    # Otimizar DNN base com 30 tentativas
    python run_tuning.py --model dnn --trials 30

    # Otimizar XGBoost com uma representação específica de cluster
    python run_tuning.py --model xgb --cluster clusters_spectral_means

Argumentos
----------
--model   : (Obrigatório) ``rf``, ``xgb`` ou ``dnn``.
--trials  : (Opcional) Número máximo de iterações. Padrão: 500 para RF/XGB, 100 para DNN.
--cluster : (Opcional) Coluna de cluster de ``config.CLUSTER_COLUMNS`` ou ``none`` (padrão).

Saída e efeitos observáveis
---------------------------
Grava ``tuning_results_<modelo>[_<cluster>].json`` em ``config.RESULTS_DIR`` com
``objective_metric`` igual a ``"neg_log_rmse"``, ``best_score_neg_log_rmse`` e
``best_params``.

Nota metodológica
-----------------
A otimização maximiza ``neg_root_mean_squared_error`` diretamente em ``log(PGA)``
(logaritmo natural), mantendo inalterados os espaços de busca e o protocolo de
LOF/clusters sobre o treino.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Callable

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import config
from data_preparation import format_preparation_summary, prepare_data
from modeling import get_preprocessor, tune_dnn, tune_random_forest, tune_xgboost

_DEFAULT_TRIALS = {"rf": 500, "xgb": 500, "dnn": 100}


def run_tuning_flow(
    *,
    model: str,
    cluster: str = "none",
    trials: int | None = None,
    pga_path: str | Path | None = None,
    psa_v2_dir: str | Path | None = None,
    prep_config: dict[str, Any] | None = None,
    results_dir: str | Path | None = None,
    random_state: int | None = None,
    tuners: dict[str, Callable[..., Any]] | None = None,
) -> dict[str, Any]:
    """Executa o fluxo de busca de hiperparâmetros sobre ``prepare_data(use_v2=True)``.

    Parâmetros
    ----------
    model:
        Identificador do modelo (``'rf'``, ``'xgb'`` ou ``'dnn'``).
    cluster:
        Coluna de cluster de ``config.CLUSTER_COLUMNS`` ou ``'none'`` (padrão).
    trials:
        Número máximo de iterações; quando omitido, usa o padrão do modelo.
    pga_path, psa_v2_dir, prep_config, random_state:
        Sobrescritas opcionais encaminhadas para ``prepare_data(use_v2=True)``.
    results_dir:
        Diretório onde ``tuning_results_<modelo>[_<cluster>].json`` será gravado.
    tuners:
        Mapeamento opcional ``model -> callable`` substituto para testes de integração.

    Retorno
    -------
    dict[str, Any]
        Dicionário com chaves ``prepared``, ``results`` e ``results_file``.

    Exceções
    --------
    ValueError, FileNotFoundError, RuntimeError
        Levantadas para modelo inválido, falha na preparação ou ausência de ``train_df``.
    """
    if model not in _DEFAULT_TRIALS:
        raise ValueError(f"Modelo inválido para tuning: '{model}'.")

    resolved_random_state = (
        config.RANDOM_STATE if random_state is None else random_state
    )
    resolved_results_dir = Path(results_dir or config.RESULTS_DIR)
    resolved_trials = trials if trials is not None else _DEFAULT_TRIALS[model]

    prepared = prepare_data(
        cluster_col=cluster,
        pga_path=pga_path,
        psa_v2_dir=psa_v2_dir,
        random_state=resolved_random_state,
        use_v2=True,
        prep_config=prep_config,
    )
    if prepared.train_df is None:
        raise ValueError("prepare_data(use_v2=True) não retornou train_df.")

    print(format_preparation_summary(prepared))

    df_train = prepared.train_df
    X_train = df_train.drop(columns=["peak_ground_acceleration"])
    y_train = df_train["peak_ground_acceleration"]
    groups = df_train["seismic_id"]

    if cluster != "none":
        preprocessor = get_preprocessor(
            num_attributes=config.V2_MODEL_NUM_FEATURES,
            cat_attributes=[cluster],
        )
        output_suffix = f"_{model}_{cluster}"
    else:
        preprocessor = get_preprocessor(num_attributes=config.V2_MODEL_NUM_FEATURES)
        output_suffix = f"_{model}"

    resolved_results_dir.mkdir(parents=True, exist_ok=True)
    results_file = resolved_results_dir / f"tuning_results{output_suffix}.json"

    print(
        f"\nIniciando busca de hiperparâmetros para: {model.upper()} "
        f"(Cluster: {cluster} | Magnitude: {config.ANALYSIS_MAGNITUDE_COLUMN})"
    )
    print(f"Máximo de iterações definidas: {resolved_trials}")

    tuner_map = tuners or {
        "rf": tune_random_forest,
        "xgb": tune_xgboost,
        "dnn": tune_dnn,
    }
    study = tuner_map[model](
        X_train,
        y_train,
        groups,
        preprocessor,
        n_trials=resolved_trials,
        random_state=resolved_random_state,
    )
    results = {
        "objective_metric": "neg_log_rmse",
        "best_score_neg_log_rmse": study.best_value,
        "best_params": study.best_params,
    }

    if model == "dnn":
        print("\nMelhores parâmetros encontrados para o DNN:")
        print(results["best_params"])

    with results_file.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print("\nBusca finalizada com sucesso!")
    print(f"Os melhores hiperparâmetros foram salvos em: {results_file}")

    return {
        "prepared": prepared,
        "results": results,
        "results_file": results_file,
    }


def main() -> None:
    """Ponto de entrada CLI para busca de hiperparâmetros."""
    parser = argparse.ArgumentParser(
        description="Executa a busca de hiperparâmetros por modelo."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["rf", "xgb", "dnn"],
        help="Modelo para otimizar: 'rf', 'xgb' ou 'dnn'",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Número de iterações máximas (Padrão: 500 para RF/XGB, 100 para DNN)",
    )
    parser.add_argument(
        "--cluster",
        type=str,
        default="none",
        choices=["none"] + config.CLUSTER_COLUMNS,
        help="Atributo de cluster para otimizar (padrão: 'none' para modelo base)",
    )
    args = parser.parse_args()

    run_tuning_flow(
        model=args.model,
        cluster=args.cluster,
        trials=args.trials,
    )


if __name__ == "__main__":
    main()
