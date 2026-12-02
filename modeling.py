import tensorflow as tf
import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, BatchNormalization, Dropout

from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.linear_model import LinearRegression, ElasticNet
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb

import optuna
import keras_tuner as kt
from sklearn.model_selection import KFold, GroupKFold, cross_val_score
from sklearn.metrics import root_mean_squared_error
import numpy as np
import pandas as pd

from evaluation import validate_positive_finite

def get_preprocessor(num_attributes: list, cat_attributes: list = None) -> ColumnTransformer:
    """
    Cria o ColumnTransformer contendo as etapas de pré-processamento.
    Aplica StandardScaler para numéricos e OneHotEncoder para categóricos.
    """
    num_pipeline = Pipeline([
        ("standardize", StandardScaler()),
    ])
    
    transformers = [('num', num_pipeline, num_attributes)]
    
    if cat_attributes:
        cat_pipeline = make_pipeline(
            OneHotEncoder(handle_unknown="ignore")
        )
        # Inserindo o processador categórico no início da lista
        transformers.insert(0, ("cat", cat_pipeline, cat_attributes))
        
    return ColumnTransformer(transformers, remainder="drop")

def build_linear_regression(preprocessor: ColumnTransformer) -> Pipeline:
    """Constrói a pipeline para Regressão Linear."""
    return Pipeline([
        ('preprocessor', preprocessor),
        ('model', TransformedTargetRegressor(
            regressor=LinearRegression(),
            func=np.log,
            inverse_func=np.exp
        ))
    ])

def build_polynomial_regression(preprocessor: ColumnTransformer, degree: int = 2, include_bias: bool = False) -> Pipeline:
    """Constrói a pipeline para Regressão Polinomial."""
    new_transformers = []
    for name, transformer, columns in preprocessor.transformers:
        if name == 'num':
            # Copia o pipeline numérico para adicionar as features polinomiais e re-escalonar (corrige Problema 1 e 2)
            new_steps = transformer.steps.copy()
            new_steps.append(('poly', PolynomialFeatures(degree=degree, include_bias=include_bias)))
            new_steps.append(('scale_poly', StandardScaler()))
            new_transformers.append((name, Pipeline(new_steps), columns))
        else:
            new_transformers.append((name, transformer, columns))
            
    prep_poly = ColumnTransformer(new_transformers, remainder=preprocessor.remainder)

    return Pipeline([
        ('preprocessor', prep_poly),
        ('model', TransformedTargetRegressor(
            regressor=LinearRegression(),
            func=np.log,
            inverse_func=np.exp
        ))
    ])

def build_elasticnet(preprocessor: ColumnTransformer, alpha: float = 0.1, l1_ratio: float = 0.5, 
                     max_iter: int = 100000, degree: int = 2, include_bias: bool = False) -> Pipeline:
    """Constrói a pipeline para Regressão Polinomial com regularização ElasticNet."""
    new_transformers = []
    for name, transformer, columns in preprocessor.transformers:
        if name == 'num':
            new_steps = transformer.steps.copy()
            new_steps.append(('poly', PolynomialFeatures(degree=degree, include_bias=include_bias)))
            new_steps.append(('scale_poly', StandardScaler()))
            new_transformers.append((name, Pipeline(new_steps), columns))
        else:
            new_transformers.append((name, transformer, columns))
            
    prep_poly = ColumnTransformer(new_transformers, remainder=preprocessor.remainder)

    return Pipeline([
        ('preprocessor', prep_poly),
        ('model', TransformedTargetRegressor(
            regressor=ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=max_iter, random_state=42),
            func=np.log,
            inverse_func=np.exp
        ))
    ])

def build_random_forest(preprocessor: ColumnTransformer, n_estimators: int, 
                        max_depth: int, min_samples_split: int, 
                        min_samples_leaf: int, max_features: float) -> Pipeline:
    """Constrói a pipeline para Random Forest usando os melhores hiperparâmetros originais."""
    return Pipeline([
        ('preprocessor', preprocessor),
        ('model', TransformedTargetRegressor(
            regressor=RandomForestRegressor(
                max_features=max_features,
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                oob_score=False,
                warm_start=False,
                random_state=42
            ),
            func=np.log,
            inverse_func=np.exp
        ))
    ])

def build_xgboost(preprocessor: ColumnTransformer, n_estimators: int, 
                  learning_rate: float = 0.05, max_depth: int = 6, 
                  subsample: float = 0.8, colsample_bytree: float = 0.8, 
                  min_child_weight: int = 1, gamma: float = 0.0, 
                  reg_alpha: float = 1.0, reg_lambda: float = 1.0,
                  **kwargs) -> Pipeline:
    """Constrói a pipeline para XGBoost usando os melhores hiperparâmetros originais."""
    return Pipeline([
        ('preprocessor', preprocessor),
        ('model', TransformedTargetRegressor(
            regressor=xgb.XGBRegressor(
                objective='reg:squarederror',
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                min_child_weight=min_child_weight,
                gamma=gamma,
                reg_alpha=reg_alpha,
                reg_lambda=reg_lambda,
                random_state=42
            ),
            func=np.log,
            inverse_func=np.exp
        ))
    ])

def build_dnn_model(n_hidden_layers: int, n_neurons: int, 
                    activation: str, learning_rate: float,
                    dropout_rate: float, optimizer: str = "adam") -> Sequential:
    """
    Constrói e compila o modelo Keras (Deep Neural Network) 
    usando os melhores hiperparâmetros encontrados pelo Optuna.
    """
    model = Sequential()
    for _ in range(n_hidden_layers):
        model.add(Dense(n_neurons, activation=activation, kernel_initializer=tf.keras.initializers.HeNormal(seed=42)))
        model.add(BatchNormalization())
        if dropout_rate > 0.0:
            model.add(Dropout(dropout_rate))
    model.add(Dense(1))

    rmse_metric = tf.keras.metrics.RootMeanSquaredError(name='rmse')
    
    if optimizer == "sgd":
        opt = tf.keras.optimizers.SGD(learning_rate=learning_rate, clipnorm=1.0)
    elif optimizer == "nesterov":
        opt = tf.keras.optimizers.SGD(learning_rate=learning_rate, nesterov=True, momentum=0.9, clipnorm=1.0)
    elif optimizer == "adamw":
        opt = tf.keras.optimizers.AdamW(learning_rate=learning_rate, clipnorm=1.0)
    else:
        opt = tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0)
        
    model.compile(loss="mean_squared_error", optimizer=opt, metrics=[rmse_metric])
    return model


# ==============================================================================
# HYPERPARAMETER TUNING FUNCTIONS
# ==============================================================================

def tune_random_forest(X_train: pd.DataFrame, y_train: pd.Series, groups: pd.Series, preprocessor: ColumnTransformer, 
                       n_trials: int = 300, random_state: int = 42):
    """
    Executa a busca de hiperparâmetros para o Random Forest usando Optuna e GroupKFold
    (agrupando pelos IDs dos terremotos para evitar Data Leakage) diretamente em log(PGA).

    Espera ``y_train`` em escala linear com valores finitos e estritamente positivos
    (``> 0``), levantando ``ValueError`` caso contrário antes de aplicar ``np.log``.
    """
    y_train_log = np.log(validate_positive_finite(y_train, name="y_train"))

    def objective(trial):
        param = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 2000),
            'max_depth': trial.suggest_int('max_depth', 3, 50),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 20),
            'max_features': trial.suggest_float('max_features', 0.1, 1.0),
            'random_state': random_state,
            'n_jobs': -1
        }

        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', RandomForestRegressor(**param))
        ])

        gkf = GroupKFold(n_splits=5)
        score = cross_val_score(pipeline, X_train, y_train_log, cv=gkf, groups=groups,
                                scoring='neg_root_mean_squared_error').mean()
        return score

    # Adiciona o TPESampler com a semente para garantir reprodutibilidade na escolha dos parâmetros
    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction='maximize', sampler=sampler)
    study.optimize(objective, n_trials=n_trials)
    
    return study


def tune_xgboost(X_train: pd.DataFrame, y_train: pd.Series, groups: pd.Series, 
                 preprocessor: ColumnTransformer, n_trials: int = 300, random_state: int = 42):
    """
    Executa a busca de hiperparâmetros para o XGBoost usando Optuna e GroupKFold 
    (agrupando pelos IDs dos terremotos para evitar Data Leakage) diretamente em log(PGA).

    Espera ``y_train`` em escala linear com valores finitos e estritamente positivos
    (``> 0``), levantando ``ValueError`` caso contrário antes de aplicar ``np.log``.
    """
    y_train_log = np.log(validate_positive_finite(y_train, name="y_train"))

    def objective(trial):
        param = {
            'objective': 'reg:squarederror',
            'n_estimators': 2000, # Fixado em um valor alto; o early_stopping decide a parada
            'learning_rate': trial.suggest_float('learning_rate',  1e-4, 0.05, log=True), # Força um aprendizado mais lento (mais árvores)
            'max_depth': trial.suggest_int('max_depth', 2, 20), # Limita a profundidade para evitar overfit nas folhas
            'subsample': trial.suggest_float('subsample', 0.3, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.3, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 0, 25),
            'gamma': trial.suggest_float('gamma', 1e-4, 1.0, log=True),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True),
            'early_stopping_rounds': 50,
            'random_state': random_state,
            'n_jobs': -1,
        }

        gkf = GroupKFold(n_splits=5)
        rmses = []
        best_iterations = []
        
        # Loop manual para avaliar o erro diretamente em log(PGA) e usar Pruning (Optuna)
        for step, (train_idx, val_idx) in enumerate(gkf.split(X_train, y_train, groups=groups)):
            X_train_fold = X_train.iloc[train_idx]
            X_val_fold = X_train.iloc[val_idx]
            
            # Evita Data Leakage processando separadamente
            X_train_processed = preprocessor.fit_transform(X_train_fold)
            X_val_processed = preprocessor.transform(X_val_fold)
            
            y_train_fold_log = y_train_log[train_idx]
            y_val_fold_log = y_train_log[val_idx]
            
            model = xgb.XGBRegressor(**param)
            
            # Treinamento com Early Stopping (Validação acompanhando cada fold)
            model.fit(
                X_train_processed, y_train_fold_log,
                eval_set=[(X_val_processed, y_val_fold_log)],
                verbose=False
            )
            
            # Calcula o RMSE diretamente no espaço logarítmico
            preds_log = model.predict(X_val_processed)
            rmses.append(root_mean_squared_error(y_val_fold_log, preds_log))
            best_iterations.append(model.best_iteration)
            
            # Reporta a média atual para o Optuna; aborta a Trial se for ruim demais
            trial.report(-np.mean(rmses), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()
                
        # Registra a média do melhor número de árvores dessa trial.
        # Adicionamos 10% a mais (multiplicando por 1.1) porque no main.py 
        # o modelo final vai treinar com 100% dos dados (e não apenas os 80% do fold).
        # Logo, ele precisa de ligeiramente mais árvores para convergir.
        # trial.set_user_attr("optimal_trees", int(np.mean(best_iterations) * 1.1))
        trial.set_user_attr("optimal_trees", int(np.mean(best_iterations)))
        return -np.mean(rmses)

    # Adiciona Sampler determinístico e Pruner (ignora as primeiras 5 trials do estudo antes de começar a podar)
    sampler = optuna.samplers.TPESampler(seed=random_state)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=3)
    
    study = optuna.create_study(direction='maximize', sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials)
    
    # Envolvemos o Study para sobrescrever e injetar o n_estimators dinâmico ótimo
    # Assim o run_tuning.py salva o arquivo JSON corretamente sem precisar ser modificado.
    class StudyWrapper:
        def __init__(self, study):
            self.best_value = study.best_value
            self.best_params = study.best_params.copy()
            self.best_params['n_estimators'] = study.best_trial.user_attrs.get("optimal_trees", 500)
            
    return StudyWrapper(study)


def tune_dnn(X_train: pd.DataFrame, y_train: pd.Series, groups: pd.Series, 
             preprocessor: ColumnTransformer, n_trials: int = 100, random_state: int = 42):
    """
    Executa a busca de hiperparâmetros para a Deep Neural Network usando Optuna e GroupKFold
    diretamente em log(PGA).

    Espera ``y_train`` em escala linear com valores finitos e estritamente positivos
    (``> 0``), levantando ``ValueError`` caso contrário antes de aplicar ``np.log``.
    """
    y_train_log_all = np.log(validate_positive_finite(y_train, name="y_train"))

    def objective(trial):
        n_hidden_layers = trial.suggest_int("n_hidden_layers", 1, 3)
        n_neurons = trial.suggest_int("n_neurons", 16, 512, log=True)
        learning_rate = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
        optimizer = trial.suggest_categorical("optimizer", ["adam", "nesterov", "sgd"])
        activation = trial.suggest_categorical("activation", ["relu", "swish"])
        dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.5, step=0.1)

        gkf = GroupKFold(n_splits=5)
        rmses = []
        best_epochs = []

        for step, (train_idx, val_idx) in enumerate(gkf.split(X_train, y_train, groups=groups)):
            X_train_fold = X_train.iloc[train_idx]
            X_val_fold = X_train.iloc[val_idx]

            X_train_processed = preprocessor.fit_transform(X_train_fold)
            X_val_processed = preprocessor.transform(X_val_fold)

            y_train_log = y_train_log_all[train_idx]
            y_val_log = y_train_log_all[val_idx]

            model = build_dnn_model(n_hidden_layers, n_neurons, activation, learning_rate, dropout_rate, optimizer)
            es = tf.keras.callbacks.EarlyStopping(monitor='val_rmse', mode='min', patience=10, restore_best_weights=True)
            
            history = model.fit(
                X_train_processed, y_train_log,
                validation_data=(X_val_processed, y_val_log),
                epochs=100, batch_size=32, callbacks=[es], verbose=0
            )

            preds_log = model.predict(X_val_processed, verbose=0).flatten()
            
            if np.isnan(preds_log).any() or np.isinf(preds_log).any():
                raise optuna.TrialPruned("Model diverged resulting in NaN/Inf predictions.")
                
            rmses.append(root_mean_squared_error(y_val_log, preds_log))
            
            val_rmse_history = history.history['val_rmse']
            best_epochs.append(np.argmin(val_rmse_history) + 1)

            trial.report(-np.mean(rmses), step=step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        trial.set_user_attr("optimal_epochs", int(np.mean(best_epochs)))
        return -np.mean(rmses)

    sampler = optuna.samplers.TPESampler(seed=random_state)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    study = optuna.create_study(direction='maximize', sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials)

    class StudyWrapper:
        def __init__(self, study):
            self.best_value = study.best_value
            self.best_params = study.best_params.copy()
            self.best_params['optimal_epochs'] = study.best_trial.user_attrs.get("optimal_epochs", 50)
            
    return StudyWrapper(study)