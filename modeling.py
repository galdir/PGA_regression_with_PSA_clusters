import tensorflow as tf
import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Activation, BatchNormalization, Dense, Dropout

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

import config
from evaluation import validate_positive_finite
from psa_v2 import SiteEncodingSpec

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


def get_variant_preprocessor(spec: SiteEncodingSpec | None) -> ColumnTransformer:
    """Cria o ``ColumnTransformer`` adequado para uma variante de codificação de sítio.

    Variantes categóricas (``hard_kmeans`` e ``soil_class``) mantêm
    ``V2_MODEL_NUM_FEATURES`` no bloco numérico e direcionam ``feature_cols``
    para ``cat_attributes`` (``OneHotEncoder``); variantes contínuas
    (``kmeans_dist`` e ``wpca``) concatenam ``feature_cols`` em
    ``num_attributes`` com ``cat_attributes=None`` para habilitar interações
    polinomiais de grau 2 entre atributos GMPE e de sítio.
    """
    num_features = list(config.V2_MODEL_NUM_FEATURES)
    if spec is None:
        return get_preprocessor(num_attributes=num_features)
    if spec.is_categorical:
        return get_preprocessor(
            num_attributes=num_features,
            cat_attributes=list(spec.feature_cols),
        )
    return get_preprocessor(
        num_attributes=num_features + list(spec.feature_cols),
        cat_attributes=None,
    )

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

def build_random_forest(
    preprocessor: ColumnTransformer,
    n_estimators: int = 300,
    max_depth: int = 10,
    min_samples_split: int = 4,
    min_samples_leaf: int = 2,
    max_features: float = 0.7,
    max_samples: float | None = None,
) -> Pipeline:
    """Constrói a pipeline para Random Forest em ``log(PGA)``."""
    return Pipeline([
        ('preprocessor', preprocessor),
        ('model', TransformedTargetRegressor(
            regressor=RandomForestRegressor(
                max_features=max_features,
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                max_samples=max_samples,
                oob_score=False,
                warm_start=False,
                random_state=42
            ),
            func=np.log,
            inverse_func=np.exp
        ))
    ])

def build_xgboost(preprocessor: ColumnTransformer, n_estimators: int = 300, 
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

def build_dnn_model(
    n_hidden_layers: int,
    n_neurons: int,
    activation: str,
    learning_rate: float,
    dropout_rate: float,
    optimizer: str = "adamw",
    *,
    weight_decay: float = 1e-4,
    use_batch_norm: bool = False,
    funnel: bool = False,
    decay_steps: int | None = None,
    seed: int = 42,
) -> Sequential:
    """Constrói e compila a Deep Neural Network (Keras Sequential) em ``log(PGA)``.

    Aplica regularização L2 nos pesos densos (ou ``weight_decay`` desacoplado no
    ``AdamW``), ``BatchNormalization`` opcional pré-ativação, ``Dropout`` opcional,
    arquitetura opcional em funil e decaimento cosseno do *learning rate* quando
    ``decay_steps`` é fornecido.
    """
    model = Sequential()
    # Com AdamW o weight_decay já é desacoplado no otimizador; evitamos duplicar L2 nas camadas.
    use_kernel_l2 = weight_decay > 0.0 and optimizer != "adamw"

    for layer_idx in range(n_hidden_layers):
        units = max(8, n_neurons // (2 ** layer_idx)) if funnel else n_neurons
        regularizer = (
            tf.keras.regularizers.L2(weight_decay) if use_kernel_l2 else None
        )
        initializer = tf.keras.initializers.HeNormal(seed=seed + layer_idx)

        if use_batch_norm:
            model.add(
                Dense(
                    units,
                    use_bias=False,
                    kernel_initializer=initializer,
                    kernel_regularizer=regularizer,
                )
            )
            model.add(BatchNormalization())
            model.add(Activation(activation))
        else:
            model.add(
                Dense(
                    units,
                    activation=activation,
                    kernel_initializer=initializer,
                    kernel_regularizer=regularizer,
                )
            )

        if dropout_rate > 0.0:
            model.add(Dropout(dropout_rate, seed=seed + layer_idx))

    model.add(
        Dense(
            1,
            kernel_initializer=tf.keras.initializers.GlorotUniform(
                seed=seed + n_hidden_layers
            ),
        )
    )

    rmse_metric = tf.keras.metrics.RootMeanSquaredError(name="rmse")

    lr_schedule = (
        tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=learning_rate,
            decay_steps=decay_steps,
            alpha=0.05,
        )
        if decay_steps is not None and decay_steps > 0
        else learning_rate
    )

    if optimizer == "sgd":
        opt = tf.keras.optimizers.SGD(learning_rate=lr_schedule, clipnorm=1.0)
    elif optimizer == "nesterov":
        opt = tf.keras.optimizers.SGD(
            learning_rate=lr_schedule, nesterov=True, momentum=0.9, clipnorm=1.0
        )
    elif optimizer == "adamw":
        opt = tf.keras.optimizers.AdamW(
            learning_rate=lr_schedule, weight_decay=weight_decay, clipnorm=1.0
        )
    else:
        opt = tf.keras.optimizers.Adam(learning_rate=lr_schedule, clipnorm=1.0)

    model.compile(loss="mean_squared_error", optimizer=opt, metrics=[rmse_metric])
    return model


# ==============================================================================
# HYPERPARAMETER TUNING FUNCTIONS
# ==============================================================================

def tune_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups: pd.Series,
    preprocessor: ColumnTransformer,
    n_trials: int = 500,
    random_state: int = 42,
):
    """
    Executa a busca de hiperparâmetros para o Random Forest usando Optuna e GroupKFold
    (agrupando pelos IDs dos terremotos para evitar Data Leakage) diretamente em log(PGA).

    Inclui ``max_samples`` para subamostragem por árvore (descorrelação e regularização
    em dados agrupados por evento sísmico) e espaço de busca recalibrado para
    ``n_estimators``, ``max_depth``, ``min_samples_split``, ``min_samples_leaf`` e
    ``max_features``.

    Espera ``y_train`` em escala linear com valores finitos e estritamente positivos
    (``> 0``), levantando ``ValueError`` caso contrário antes de aplicar ``np.log``.
    """
    y_train_log = np.log(validate_positive_finite(y_train, name="y_train"))

    def objective(trial):
        param = {
            'n_estimators': trial.suggest_int('n_estimators', 200, 1000),
            'max_depth': trial.suggest_int('max_depth', 3, 20),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 60),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 15),
            'max_features': trial.suggest_float('max_features', 0.2, 1.0),
            'max_samples': trial.suggest_float('max_samples', 0.2, 1.0),
            'random_state': random_state,
            'n_jobs': -1,
        }

        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', RandomForestRegressor(**param))
        ])

        gkf = GroupKFold(n_splits=5)
        score = cross_val_score(
            pipeline,
            X_train,
            y_train_log,
            cv=gkf,
            groups=groups,
            scoring='neg_root_mean_squared_error',
        ).mean()
        return score

    # Adiciona o TPESampler com a semente para garantir reprodutibilidade na escolha dos parâmetros
    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction='maximize', sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    return study


def tune_xgboost(X_train: pd.DataFrame, y_train: pd.Series, groups: pd.Series, 
                 preprocessor: ColumnTransformer, n_trials: int = 500, random_state: int = 42):
    """
    Executa a busca de hiperparâmetros para o XGBoost usando Optuna e GroupKFold
    (agrupando pelos IDs dos terremotos para evitar Data Leakage) diretamente em log(PGA).

    O número de árvores (``n_estimators``) é otimizado diretamente como hiperparâmetro
    na validação cruzada — sem early stopping sobre o fold de validação — para eliminar
    o viés otimista de parada antecipada e avaliar exatamente a configuração treinada
    em ``main.py``. Não utiliza pruning intermediário devido à alta variância entre
    folds agrupados por evento sísmico.

    Espera ``y_train`` em escala linear com valores finitos e estritamente positivos
    (``> 0``), levantando ``ValueError`` caso contrário antes de aplicar ``np.log``.
    """
    y_train_log = np.log(validate_positive_finite(y_train, name="y_train"))

    def objective(trial):
        param = {
            'objective': 'reg:squarederror',
            'n_estimators': trial.suggest_int('n_estimators', 50, 800),
            'learning_rate': trial.suggest_float('learning_rate', 5e-3, 0.2, log=True),
            'max_depth': trial.suggest_int('max_depth', 1, 6),
            'subsample': trial.suggest_float('subsample', 0.3, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 50),
            'gamma': trial.suggest_float('gamma', 1e-4, 1.0, log=True),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-2, 100.0, log=True),
            'random_state': random_state,
            'n_jobs': -1,
        }

        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('model', xgb.XGBRegressor(**param))
        ])

        gkf = GroupKFold(n_splits=5)
        score = cross_val_score(
            pipeline,
            X_train,
            y_train_log,
            cv=gkf,
            groups=groups,
            scoring='neg_root_mean_squared_error',
        ).mean()
        return score

    # TPESampler com semente fixa para reprodutibilidade; sem pruner pois folds
    # agrupados por evento sísmico apresentam variância alta entre si.
    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction='maximize', sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    return study


def tune_dnn(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups: pd.Series,
    preprocessor: ColumnTransformer,
    n_trials: int = 100,
    random_state: int = 42,
):
    """Executa a busca de hiperparâmetros para a Deep Neural Network usando Optuna e GroupKFold
    diretamente em ``log(PGA)``.

    O número de épocas (``epochs``) e o ``batch_size`` são otimizados diretamente na
    validação cruzada — sem early stopping sobre o fold de validação e sem pruner
    intermediário — para eliminar o viés otimista de parada antecipada e avaliar
    exatamente a configuração treinada em ``main.py``.

    Espera ``y_train`` em escala linear com valores finitos e estritamente positivos
    (``> 0``), levantando ``ValueError`` caso contrário antes de aplicar ``np.log``.
    """
    y_train_log_all = np.log(validate_positive_finite(y_train, name="y_train"))

    def objective(trial):
        n_hidden_layers = trial.suggest_int("n_hidden_layers", 1, 3)
        n_neurons = trial.suggest_int("n_neurons", 16, 256, log=True)
        funnel = trial.suggest_categorical("funnel", [False, True])
        learning_rate = trial.suggest_float("learning_rate", 3e-4, 2e-2, log=True)
        optimizer = trial.suggest_categorical("optimizer", ["adamw", "adam", "nesterov"])
        activation = trial.suggest_categorical("activation", ["relu", "swish"])
        dropout_rate = trial.suggest_float("dropout_rate", 0.0, 0.4, step=0.1)
        weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True)
        use_batch_norm = trial.suggest_categorical("use_batch_norm", [False, True])
        batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
        epochs = trial.suggest_int("epochs", 25, 200)

        gkf = GroupKFold(n_splits=5)
        rmses = []

        for step, (train_idx, val_idx) in enumerate(
            gkf.split(X_train, y_train, groups=groups)
        ):
            # Limpa o grafo/memória entre folds e fixa seed determinística para reduzir ruído no TPE.
            tf.keras.backend.clear_session()
            fold_seed = random_state + step
            tf.keras.utils.set_random_seed(fold_seed)

            X_train_fold = X_train.iloc[train_idx]
            X_val_fold = X_train.iloc[val_idx]

            X_train_processed = preprocessor.fit_transform(X_train_fold)
            X_val_processed = preprocessor.transform(X_val_fold)

            y_train_log = y_train_log_all[train_idx]
            y_val_log = y_train_log_all[val_idx]

            steps_per_epoch = max(1, int(np.ceil(len(X_train_processed) / batch_size)))
            decay_steps = epochs * steps_per_epoch

            model = build_dnn_model(
                n_hidden_layers=n_hidden_layers,
                n_neurons=n_neurons,
                activation=activation,
                learning_rate=learning_rate,
                dropout_rate=dropout_rate,
                optimizer=optimizer,
                weight_decay=weight_decay,
                use_batch_norm=use_batch_norm,
                funnel=funnel,
                decay_steps=decay_steps,
                seed=fold_seed,
            )

            model.fit(
                X_train_processed,
                y_train_log,
                epochs=epochs,
                batch_size=batch_size,
                verbose=0,
            )

            preds_log = model.predict(X_val_processed, verbose=0).flatten()

            if np.isnan(preds_log).any() or np.isinf(preds_log).any():
                tf.keras.backend.clear_session()
                raise optuna.TrialPruned(
                    "Model diverged resulting in NaN/Inf predictions."
                )

            rmses.append(root_mean_squared_error(y_val_log, preds_log))

        tf.keras.backend.clear_session()
        return -float(np.mean(rmses))

    # TPESampler com semente fixa para reprodutibilidade; sem pruner pois folds
    # agrupados por evento sísmico apresentam variância alta entre si.
    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    return study