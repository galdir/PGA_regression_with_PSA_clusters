import copy
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import r2_score, root_mean_squared_error
from tensorflow.keras.models import load_model

import config
from psa_v2 import ExperimentContext, build_model_binding, validate_model_binding

def model_experiment(train_set: pd.DataFrame, test_set: pd.DataFrame, pipeline, experiments_dict: dict, experiment_name: str, target_col: str = 'peak_ground_acceleration', confidence: float = 0.95):
    """
    Treina o pipeline, calcula as predições e métricas (RMSE, R2, Intervalo de Confiança),
    e armazena os resultados em um dicionário.
    """
    print(f"Executando experimento: {experiment_name}...")
    
    # Treinamento
    pipeline.fit(train_set, train_set[target_col])
    
    # Avaliação no treino
    train_predictions = pipeline.predict(train_set)
    train_rmse = root_mean_squared_error(train_set[target_col], train_predictions)
    print(f"  -> Train RMSE: {train_rmse:.4f}")

    # Avaliação no teste
    predictions = pipeline.predict(test_set)
    test_rmse = root_mean_squared_error(test_set[target_col], predictions)
    print(f"  -> Test RMSE: {test_rmse:.4f}")
    
    r2 = r2_score(test_set[target_col], predictions)
    print(f"  -> Test R2: {r2:.4f}")

    # Cálculo do intervalo de confiança para os erros ao quadrado
    y_true = test_set[target_col].values.flatten()
    y_pred = np.array(predictions).flatten()
    squared_errors = (y_pred - y_true) ** 2
        
    conf_interval = np.sqrt(stats.t.interval(confidence, len(squared_errors) - 1,
                             loc=np.mean(squared_errors),
                             scale=stats.sem(squared_errors)))
    
    # Armazenar resultados
    experiments_dict[experiment_name] = [test_rmse, r2, conf_interval[0], conf_interval[1]]

    return test_rmse, r2, pipeline, experiments_dict


def _infer_cluster_col_from_pipeline_name(pipeline_name: str) -> str | None:
    for col in sorted(config.CLUSTER_COLUMNS, key=len, reverse=True):
        if col in pipeline_name:
            return col
    return None


def save_pipelines(
    trained_pipelines: dict,
    trained_pipelines_path: str,
    *,
    experiment_context: ExperimentContext | None = None,
    pipeline_cluster_cols: dict[str, str | None] | None = None,
):
    """Salva os pipelines treinados no disco.

    Lida especificamente com a separação do modelo Keras (DNN) do joblib e,
    quando ``experiment_context`` é informado, grava ``<nome>.meta.json`` com
    o vínculo do experimento, magnitude e mapa de clusters. O parâmetro
    opcional ``pipeline_cluster_cols`` mapeia ``pipeline_name -> cluster_col``;
    quando omitido, infere a coluna a partir de ``config.CLUSTER_COLUMNS`` no
    nome do pipeline (ou ``None`` quando ausente).
    """
    if not os.path.exists(trained_pipelines_path):
        os.makedirs(trained_pipelines_path)

    trained_pipelines_copy = copy.deepcopy(trained_pipelines)
    explicit_cols = pipeline_cluster_cols or {}

    for pipeline_name, pipeline in trained_pipelines_copy.items():
        print(f"Salvando pipeline: {pipeline_name}")
        filename = os.path.join(trained_pipelines_path, f'{pipeline_name}.joblib')
        
        if pipeline_name.startswith('Deep Neural Network'):
            # O modelo DNN não é bem suportado pelo joblib diretamente no pipeline Scikit-Learn.
            model = pipeline.named_steps['model']
            keras_path = os.path.join(trained_pipelines_path, f'{pipeline_name}.keras')
            model.save(keras_path)
            
            # Remover o modelo para salvar o resto do pipeline
            pipeline.steps[-1] = ('model', None)
            joblib.dump(pipeline, filename)
            
            # Restaurar o modelo
            pipeline.steps[-1] = ('model', model)
        else:
            joblib.dump(pipeline, filename)

        if experiment_context is not None:
            col = (
                explicit_cols[pipeline_name]
                if pipeline_name in explicit_cols
                else _infer_cluster_col_from_pipeline_name(pipeline_name)
            )
            binding = build_model_binding(experiment_context, cluster_col=col)
            meta_path = Path(trained_pipelines_path) / f"{pipeline_name}.meta.json"
            meta_path.write_text(
                json.dumps(binding, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )


def load_pipelines(
    trained_pipelines_path: str,
    *,
    experiment_context: ExperimentContext | None = None,
    require_binding: bool = False,
) -> dict:
    """Carrega pipelines previamente salvos.

    Reconstroi pipelines de Deep Neural Network associando o arquivo ``.keras``
    ao ``.joblib``. Quando ``require_binding=True`` ou ``experiment_context`` é
    informado, exige o arquivo de vínculo ``.meta.json`` e valida compatibilidade,
    rejeitando artefatos históricos sem vínculo com orientação clara.
    """
    trained_pipelines = {}
    
    if not os.path.exists(trained_pipelines_path):
        print(f"Caminho não encontrado: {trained_pipelines_path}")
        return trained_pipelines

    must_validate_binding = require_binding or experiment_context is not None

    for file_path in os.listdir(trained_pipelines_path):
        full_path = os.path.join(trained_pipelines_path, file_path)
        
        if os.path.isfile(full_path) and file_path.endswith('.joblib'):
            pipeline_name = file_path.split('.joblib')[0]
            if must_validate_binding:
                meta_path = Path(trained_pipelines_path) / f"{pipeline_name}.meta.json"
                if not meta_path.is_file():
                    raise ValueError(
                        f"Artefato histórico sem vínculo de experimento: '{pipeline_name}' "
                        f"em '{trained_pipelines_path}' não possui '{meta_path.name}'. "
                        "Não combine modelos antigos com novos rótulos v0005; re-treine "
                        "com prepare_data(use_v2=True) ou carregue sem vínculo apenas "
                        "para inspeção histórica."
                    )
                binding = json.loads(meta_path.read_text(encoding="utf-8"))
                required_fields = {
                    "binding_schema_version",
                    "context_hash",
                    "publication_version",
                    "analysis_magnitude_column",
                    "input_hashes",
                }
                missing_fields = sorted(required_fields - set(binding.keys()))
                if missing_fields:
                    raise ValueError(
                        f"Vínculo de modelo inválido ou legado em '{meta_path.name}' "
                        f"(campos ausentes: {missing_fields}). Re-treine com prepare_data(use_v2=True)."
                    )
                if experiment_context is not None:
                    expected_col = _infer_cluster_col_from_pipeline_name(pipeline_name)
                    validate_model_binding(
                        binding,
                        experiment_context,
                        expected_cluster_col=expected_col,
                    )

            print(f"Carregando pipeline: {pipeline_name}")
            
            pipeline = joblib.load(full_path)
            
            if pipeline_name.startswith('Deep Neural Network'):
                keras_path = os.path.join(trained_pipelines_path, f'{pipeline_name}.keras')
                dnn_model = load_model(keras_path, compile=False)
                # Adiciona o modelo de volta ao último passo
                pipeline.steps[-1] = ('model', dnn_model)
                
            trained_pipelines[pipeline_name] = pipeline

    return trained_pipelines


def save_experiments_results(experiments_dict: dict, filename: str):
    """Salva os resultados dos experimentos em um arquivo CSV para facilitar a leitura."""
    df = pd.DataFrame.from_dict(experiments_dict, orient='index', 
                                columns=['test_rmse', 'r2', 'conf_interval_lower', 'conf_interval_upper'])
    
    # Criar diretório se não existir
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    df.to_csv(filename, index_label='model_name')
    print(f"Resultados dos experimentos salvos em: {filename}")


def load_experiments_results(filename: str) -> dict:
    """Carrega os resultados dos experimentos de um arquivo CSV."""
    if os.path.exists(filename):
        df = pd.read_csv(filename, index_col='model_name')
        return df.T.to_dict('list')
    return {}
