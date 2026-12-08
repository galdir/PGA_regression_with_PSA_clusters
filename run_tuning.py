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
  magnitude), política de LOF (desativada por padrão via
  ``config.USE_LOF_OUTLIER_REMOVAL = False``, ADR 0007, com sobrescrita opcional
  em ``prep_config["use_lof"]``) e perfis/clusters exclusivos de treino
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

    # Otimizar XGBoost em lote para todos os clusters de estação configurados
    python run_tuning.py --model xgb --cluster all

Argumentos
----------
--model   : (Obrigatório) ``rf``, ``xgb`` ou ``dnn``.
--trials  : (Opcional) Número máximo de iterações. Padrão: 500 para RF/XGB, 100 para DNN.
--cluster : (Opcional) Coluna de cluster de ``config.CLUSTER_COLUMNS``, ``all`` (todos os clusters em lote) ou ``none`` (padrão).

Saída e efeitos observáveis
---------------------------
Grava ``tuning_results_<modelo>[_<cluster>].json`` em ``config.RESULTS_DIR`` com
``objective_metric`` igual a ``"neg_log_rmse"``, ``best_score_neg_log_rmse`` e
``best_params``. Com ``--cluster all``, grava incrementalmente um arquivo JSON
para cada coluna de ``config.CLUSTER_COLUMNS`` (sem gerar o arquivo base sem
cluster), sobrescrevendo arquivos pré-existentes e interrompendo imediatamente
(fail-fast) em caso de falha, preservando os arquivos já concluídos.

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


def _run_single_target_tuning(
    *,
    model: str,
    cluster_target: str,
    X_train: Any,
    y_train: Any,
    groups: Any,
    tuner_fn: Callable[..., Any],
    n_trials: int,
    random_state: int,
    results_dir: Path,
) -> dict[str, Any]:
    """Executa o tuning de um único alvo (``'none'`` ou coluna de cluster) e grava o JSON."""
    if cluster_target != "none":
        preprocessor = get_preprocessor(
            num_attributes=config.V2_MODEL_NUM_FEATURES,
            cat_attributes=[cluster_target],
        )
        output_suffix = f"_{model}_{cluster_target}"
    else:
        preprocessor = get_preprocessor(num_attributes=config.V2_MODEL_NUM_FEATURES)
        output_suffix = f"_{model}"

    results_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_dir / f"tuning_results{output_suffix}.json"

    print(
        f"\nIniciando busca de hiperparâmetros para: {model.upper()} "
        f"(Cluster: {cluster_target} | Magnitude: {config.ANALYSIS_MAGNITUDE_COLUMN})"
    )
    print(f"Máximo de iterações definidas: {n_trials}")

    study = tuner_fn(
        X_train,
        y_train,
        groups,
        preprocessor,
        n_trials=n_trials,
        random_state=random_state,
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
        "results": results,
        "results_file": results_file,
    }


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
        Coluna de cluster de ``config.CLUSTER_COLUMNS``, ``'none'`` (padrão)
        ou ``'all'`` para executar em lote todas as representações configuradas.
    trials:
        Número máximo de iterações; quando omitido, usa o padrão do modelo.
    pga_path, psa_v2_dir, prep_config, random_state:
        Sobrescritas opcionais encaminhadas para ``prepare_data(use_v2=True)``
        (incluindo ``prep_config["use_lof"]`` como booleano estrito; padrão
        herdado de ``config.USE_LOF_OUTLIER_REMOVAL = False``, ADR 0007).
        Os arquivos ``tuning_results_*.json`` mantêm o formato atual sem
        registrar ou validar ``use_lof``.
    results_dir:
        Diretório onde ``tuning_results_<modelo>[_<cluster>].json`` será gravado.
    tuners:
        Mapeamento opcional ``model -> callable`` substituto para testes de integração.

    Retorno
    -------
    dict[str, Any]
        Para chamadas unitárias (``'none'`` ou cluster específico), retorna
        ``{'prepared', 'results', 'results_file'}``. Para ``cluster='all'``,
        retorna ``{'prepared', 'runs'}``, com ``runs`` indexado pelo nome da
        coluna de cluster na ordem de ``config.CLUSTER_COLUMNS``.

    Exceções
    --------
    ValueError, FileNotFoundError, RuntimeError
        Levantadas para modelo/cluster inválido, coluna de cluster ausente,
        falha na preparação ou ausência de ``train_df``.
    """
    if model not in _DEFAULT_TRIALS:
        raise ValueError(f"Modelo inválido para tuning: '{model}'.")

    valid_clusters = ("none", "all", *config.CLUSTER_COLUMNS)
    if not isinstance(cluster, str) or cluster not in valid_clusters:
        raise ValueError(
            f"Valor inválido para cluster: {cluster!r}. "
            f"Opções aceitas: {', '.join(valid_clusters)}."
        )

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
    required_clusters = (
        tuple(config.CLUSTER_COLUMNS)
        if cluster == "all"
        else (() if cluster == "none" else (cluster,))
    )
    missing_clusters = [col for col in required_clusters if col not in df_train.columns]
    if missing_clusters:
        raise ValueError(
            "Coluna(s) de cluster ausente(s) no conjunto de treino preparado: "
            f"{', '.join(missing_clusters)}."
        )

    X_train = df_train.drop(columns=["peak_ground_acceleration"])
    y_train = df_train["peak_ground_acceleration"]
    groups = df_train["seismic_id"]

    tuner_map = tuners or {
        "rf": tune_random_forest,
        "xgb": tune_xgboost,
        "dnn": tune_dnn,
    }
    tuner_fn = tuner_map[model]

    if cluster == "all":
        runs = {
            cluster_target: _run_single_target_tuning(
                model=model,
                cluster_target=cluster_target,
                X_train=X_train,
                y_train=y_train,
                groups=groups,
                tuner_fn=tuner_fn,
                n_trials=resolved_trials,
                random_state=resolved_random_state,
                results_dir=resolved_results_dir,
            )
            for cluster_target in config.CLUSTER_COLUMNS
        }
        return {
            "prepared": prepared,
            "runs": runs,
        }

    single_run = _run_single_target_tuning(
        model=model,
        cluster_target=cluster,
        X_train=X_train,
        y_train=y_train,
        groups=groups,
        tuner_fn=tuner_fn,
        n_trials=resolved_trials,
        random_state=resolved_random_state,
        results_dir=resolved_results_dir,
    )
    return {
        "prepared": prepared,
        **single_run,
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
        choices=["none", "all"] + config.CLUSTER_COLUMNS,
        help=(
            "Atributo de cluster para otimizar, 'all' para todos os clusters "
            "configurados, ou 'none' para modelo base (padrão: 'none')"
        ),
    )
    args = parser.parse_args()

    run_tuning_flow(
        model=args.model,
        cluster=args.cluster,
        trials=args.trials,
    )


if __name__ == "__main__":
    main()
