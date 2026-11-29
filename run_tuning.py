"""
Script de execução para busca de hiperparâmetros (Hyperparameter Tuning).

Este módulo isola a etapa de otimização de modelos de Machine Learning
(Random Forest, XGBoost e Deep Neural Network) do pipeline principal.
Os resultados da busca são salvos automaticamente em arquivos JSON na pasta de resultados.

Como executar:
--------------
Via linha de comando, passe o modelo desejado e (opcionalmente) o número de tentativas:

    # Otimizar XGBoost com 100 tentativas
    python run_tuning.py --model xgb --trials 100

    # Otimizar Random Forest com 500 tentativas (padrão)
    python run_tuning.py --model rf
    
    # Otimizar Rede Neural (DNN) permitindo até 30 épocas de busca
    python run_tuning.py --model dnn --trials 30

    # Otimizar XGBoost usando uma feature específica de cluster
    python run_tuning.py --model xgb --cluster clusters_spectral_means

Argumentos:
-----------
--model  : (Obrigatório) 'rf' (Random Forest), 'xgb' (XGBoost) ou 'dnn' (Deep Neural Network).
--trials : (Opcional) Número máximo de iterações/épocas para a busca. Padrão: 500 para RF/XGB, 100 para DNN.
"""

import argparse
import json
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import config
from data_preparation import prepare_data
from modeling import get_preprocessor, tune_random_forest, tune_xgboost, tune_dnn

def main():
    parser = argparse.ArgumentParser(description="Executa a busca de hiperparâmetros por modelo.")
    parser.add_argument('--model', type=str, required=True, choices=['rf', 'xgb', 'dnn'],
                        help="Modelo para otimizar: 'rf' (Random Forest), 'xgb' (XGBoost) ou 'dnn' (Deep Neural Network)")
    parser.add_argument('--trials', type=int, default=None, 
                        help="Número de iterações/épocas máximas para a busca (Padrão: 300 para RF/XGB, 50 para DNN)")
    parser.add_argument('--cluster', type=str, default='none', choices=['none'] + config.CLUSTER_COLUMNS,
                        help="Atributo de cluster para otimizar (padrão: 'none' para modelo base)")
    args = parser.parse_args()

    # 1. Preparação dos Dados
    df_train, _ = prepare_data(cluster_col=args.cluster)
    
    X_train = df_train.drop(columns=['peak_ground_acceleration'])
    y_train = df_train['peak_ground_acceleration']
    groups = df_train['earthquake_id']

    if args.cluster != 'none':
        preprocessor = get_preprocessor(num_attributes=config.MODEL_NUM_FEATURES, cat_attributes=[args.cluster])
        output_suffix = f"_{args.model}_{args.cluster}"
    else:
        preprocessor = get_preprocessor(num_attributes=config.MODEL_NUM_FEATURES)
        output_suffix = f"_{args.model}"
    
    # 2. Configuração de Saída
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    results_file = os.path.join(config.RESULTS_DIR, f"tuning_results{output_suffix}.json")

    print(f"\nIniciando busca de hiperparâmetros para: {args.model.upper()} (Cluster: {args.cluster})")
    
    # 3. Execução da Busca por Modelo
    if args.model == 'rf':
        trials = args.trials if args.trials is not None else 500
        print(f"Máximo de iterações definidas: {trials}")
        study = tune_random_forest(X_train, y_train, groups, preprocessor, n_trials=trials, random_state=config.RANDOM_STATE)
        results = {
            "best_score_neg_rmse": study.best_value,
            "best_params": study.best_params
        }
        
    elif args.model == 'xgb':
        trials = args.trials if args.trials is not None else 500
        print(f"Máximo de iterações definidas: {trials}")
        study = tune_xgboost(X_train, y_train, groups, preprocessor, n_trials=trials, random_state=config.RANDOM_STATE)
        results = {
            "best_score_neg_rmse": study.best_value,
            "best_params": study.best_params
        }
        
    elif args.model == 'dnn':
        trials = args.trials if args.trials is not None else 100
        print(f"Máximo de iterações definidas: {trials}")
        study = tune_dnn(X_train, y_train, groups, preprocessor, n_trials=trials, random_state=config.RANDOM_STATE)
        
        results = {
            "best_score_neg_rmse": study.best_value,
            "best_params": study.best_params
        }
        
        print("\nMelhores parâmetros encontrados para o DNN:")
        print(results["best_params"])

    # 4. Salvando os resultados em disco
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
        
    print(f"\nBusca finalizada com sucesso!")
    print(f"Os melhores hiperparâmetros foram salvos em: {results_file}")

if __name__ == "__main__":
    main()