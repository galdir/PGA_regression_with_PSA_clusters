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
from psa_v2 import (
    ExperimentContext,
    build_model_binding,
    validate_binding_structure,
    validate_model_binding,
)

def validate_positive_finite(values, *, name: str) -> np.ndarray:
    """Valida que todos os valores são finitos e estritamente positivos (> 0) para ``np.log``.

    Parâmetros
    ----------
    values : array-like
        Vetor ou série numérica a ser validada.
    name : str
        Nome do vetor usado na mensagem de erro diagnóstica.

    Retorno
    -------
    np.ndarray
        Vetor 1D ``float64`` validado.

    Exceções
    --------
    ValueError
        Levantada quando ``values`` está vazio, contém ``NaN``/``Inf`` ou valores ``<= 0``.
    """
    arr = np.asarray(values, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(
            f"Valores inválidos para log(PGA) em '{name}': o vetor não pode estar vazio."
        )
    if not np.isfinite(arr).all():
        raise ValueError(
            f"Valores inválidos para log(PGA) em '{name}': encontrados valores não finitos (NaN ou Inf)."
        )
    if not (arr > 0).all():
        raise ValueError(
            f"Valores inválidos para log(PGA) em '{name}': todos os valores devem ser estritamente positivos (> 0)."
        )
    return arr


def compute_regression_metrics(
    y_true,
    y_pred,
    *,
    confidence: float = 0.95,
) -> list[float]:
    """Calcula métricas em escala linear e em ``log(PGA)`` (logaritmo natural).

    Parâmetros
    ----------
    y_true : array-like
        Valores observados de PGA reportada (finitos e ``> 0``).
    y_pred : array-like
        Valores previstos de PGA em escala linear (finitos e ``> 0``).
    confidence : float, opcional
        Nível de confiança para o intervalo t-Student dos erros quadráticos
        (com limite inferior do MSE truncado em ``0.0`` antes de ``sqrt``).

    Retorno
    -------
    list[float]
        Lista com 6 métricas: ``[test_rmse, r2, conf_interval_lower, conf_interval_upper, test_log_rmse, log_r2]``.

    Exceções
    --------
    ValueError
        Levantada quando ``y_true`` ou ``y_pred`` contém valores não finitos ou ``<= 0``.
    """
    y_true_arr = validate_positive_finite(y_true, name="y_true")
    y_pred_arr = validate_positive_finite(y_pred, name="y_pred")

    test_rmse = float(root_mean_squared_error(y_true_arr, y_pred_arr))
    r2 = float(r2_score(y_true_arr, y_pred_arr))
    squared_errors = (y_pred_arr - y_true_arr) ** 2
    mse_interval = stats.t.interval(
        confidence,
        len(squared_errors) - 1,
        loc=np.mean(squared_errors),
        scale=stats.sem(squared_errors),
    )
    # Em distribuições muito assimétricas de erro quadrático, o limite inferior simétrico
    # do intervalo t-Student pode ficar negativo; truncar em 0 respeita MSE >= 0 e evita NaN.
    conf_interval = np.sqrt(np.maximum(mse_interval, 0.0))

    y_true_log = np.log(y_true_arr)
    y_pred_log = np.log(y_pred_arr)
    test_log_rmse = float(root_mean_squared_error(y_true_log, y_pred_log))
    log_r2 = float(r2_score(y_true_log, y_pred_log))

    return [
        test_rmse,
        r2,
        float(conf_interval[0]),
        float(conf_interval[1]),
        test_log_rmse,
        log_r2,
    ]


def print_test_metrics(metrics: list[float]) -> None:
    """Imprime as métricas de teste em escala linear e ``log(PGA)``."""
    test_rmse, r2, _, _, test_log_rmse, log_r2 = metrics
    print(f"  -> Test RMSE: {test_rmse:.4f}")
    print(f"  -> Test R2: {r2:.4f}")
    print(f"  -> Test Log RMSE: {test_log_rmse:.4f}")
    print(f"  -> Test Log R2: {log_r2:.4f}")


def model_experiment(train_set: pd.DataFrame, test_set: pd.DataFrame, pipeline, experiments_dict: dict, experiment_name: str, target_col: str = 'peak_ground_acceleration', confidence: float = 0.95):
    """
    Treina o pipeline, calcula as predições e métricas em escala linear e log(PGA)
    (RMSE, R2, Intervalo de Confiança, Log RMSE, Log R2), e armazena os resultados em um dicionário.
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
    metrics = compute_regression_metrics(
        test_set[target_col],
        predictions,
        confidence=confidence,
    )
    print_test_metrics(metrics)
    
    # Armazenar resultados
    experiments_dict[experiment_name] = metrics

    return metrics[0], metrics[1], pipeline, experiments_dict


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
                validate_binding_structure(binding, source_name=meta_path.name)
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
    """Salva os resultados dos experimentos em CSV (6 métricas por modelo: linear e log(PGA)).

    Espera que cada entrada de ``experiments_dict`` contenha 6 valores na ordem:
    ``test_rmse, r2, conf_interval_lower, conf_interval_upper, test_log_rmse, log_r2``.
    """
    df = pd.DataFrame.from_dict(
        experiments_dict,
        orient='index',
        columns=[
            'test_rmse',
            'r2',
            'conf_interval_lower',
            'conf_interval_upper',
            'test_log_rmse',
            'log_r2',
        ],
    )
    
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
