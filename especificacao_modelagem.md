# Especificação de Modelagem (Machine Learning)

## 1. Definição do Problema e Variáveis
* **Tipo de Tarefa**: Regressão.
* **Variável Alvo (Target)**: `peak_ground_acceleration` (PGA).
  * **Transformação do Alvo**: Todos os algoritmos usam `TransformedTargetRegressor` aplicando uma transformação Logarítmica (`np.log`) na entrada do treino e Exponencial (`np.exp`) na saída das predições.

### 1.1. Features Utilizadas (Input)
**Numéricas (Base — `config.V2_MODEL_NUM_FEATURES`):**
* `gcmt_mw` (`config.ANALYSIS_MAGNITUDE_COLUMN`, preservando `magnitude` e `magnitude_type` originais como metadados)
* `log_hypocentral_distance` (`np.log(calculated_hypocentral_distance)`)
* `calculated_hypocentral_distance`
* `log_depth` (`np.log(depth)`)
* `source_off_shore`

**Categóricas (Features de Estudo / Cluster PSA):**
* Avaliadas individualmente em pipelines separados:
  * `clusters_spectral_coefs`
  * `clusters_spectral_means`
  * `clusters_spectral_horiz_means`
  * `clusters_spectral_vert_means`

## 2. Pipeline de Pré-processamento
* **Numéricas**: Padronização através do `StandardScaler`.
* **Categóricas**: Codificação com `OneHotEncoder(handle_unknown="ignore")`.
* *Nota: Regressão Polinomial e ElasticNet aplicam um passo extra de `PolynomialFeatures(degree=2)` seguido de novo `StandardScaler` apenas na via numérica.*

## 3. Algoritmos Avaliados
1. **Linear Regression**
2. **Polynomial Regression** (Regressão Linear com expansão polinomial de grau 2)
3. **ElasticNet** (Regressão Polinomial + Regularização L1/L2)
4. **Random Forest Regressor**
5. **XGBoost Regressor** (Métrica interna: `reg:squarederror`)
6. **Deep Neural Network (DNN)**: Keras Sequential (Camadas Densas + BatchNormalization + Dropout opcional, ativador ReLU ou Swish).

## 4. Otimização de Hiperparâmetros (Tuning)
O ajuste de hiperparâmetros foi implementado de forma a proteger contra vazamento de dados, respeitando o agrupamento temporal/espacial dos terremotos.

### 4.1. Estratégia de Validação
* **Random Forest, XGBoost e Deep Neural Network**: Optuna aliado a `GroupKFold(n_splits=5)`. O `groups` é definido pela coluna `seismic_id`.
* **Métrica Objetivo**: Maximização de `neg_log_rmse` (`objective_metric="neg_log_rmse"`, `best_score_neg_log_rmse`) — isto é, `neg_root_mean_squared_error` diretamente em `log(PGA)` (`np.log`) — para Random Forest, XGBoost e DNN no Optuna (rejeitando JSONs legados sem `objective_metric="neg_log_rmse"`).
* **Nota metodológica**: A migração para `v0005`, o protocolo `known_stations_mw_stratified_v3` (versão `3.0`; consulte `data_preparation.py` e o ADR 0004) e os contratos `psa_v2_experiment_context_v6` / `psa_v2_model_binding_v6` estruturam o split externo único em estações conhecidas com cobertura dos extremos globais de `gcmt_mw` no treino pré-LOF (escopo de interpolação em magnitude: não avalia extrapolação fora dessa faixa nem estabilidade entre múltiplos splits) e o cálculo dos perfis espectrais (`ln(H/V)` e resíduos de sítio `δS2S`) e codificações (`hard_kmeans`, `kmeans_dist` e `wpca` ponderados em $\sqrt{\Delta \ln T}$ sem `MinMaxScaler`, `n_init=50`) exclusivamente no treino pré-LOF; o reajuste interno por fold e o pré-processamento interno da DNN permanecem escopo separado.

### 4.2. Detalhes de Busca e Regularização
* **Random Forest**: Ajusta `RandomForestRegressor` diretamente sobre `np.log(y_train)` dentro do `GroupKFold(n_splits=5)` do Optuna, otimizando `n_estimators` (`200..1000`), `max_depth` (`3..20`), `min_samples_split` (`2..60`), `min_samples_leaf` (`1..15`), `max_features` (`0.2..1.0`) e `max_samples` (`0.2..1.0`, subamostragem por árvore para descorrelação entre eventos sísmicos), mantendo `TransformedTargetRegressor` em `build_random_forest`.
* **XGBoost**:
  * Otimiza `n_estimators` diretamente no `GroupKFold(n_splits=5)` sem *early stopping* sobre o fold de validação e sem *pruning* intermediário (devido à alta variância entre folds agrupados por evento sísmico).
  * Avaliação do RMSE no Optuna é feita diretamente no espaço `log(PGA)` (sem inverter com `np.exp`).
* **DNN**:
  * Otimiza `epochs` (`25..200`) e `batch_size` (`16, 32, 64`) diretamente no `GroupKFold(n_splits=5)` sem *early stopping* sobre o fold de validação e sem *pruning* intermediário, com limpeza de sessão e seed determinística por fold, avaliando exatamente a configuração treinada em 100% de `df_train` no `main.py`.
  * Arquitetura e regularização tunáveis: `n_hidden_layers` (`1..3`), `n_neurons` (`16..256`), `funnel` (`False/True`), `use_batch_norm` (`False/True`, pré-ativação), `dropout_rate` (`0.0..0.4`), `weight_decay` (L2 nos pesos densos ou desacoplado no `AdamW`), ativação (`relu`, `swish`), otimizadores (`adamw`, `adam`, `nesterov`) e agenda `CosineDecay` de *learning rate*.
  * Avaliação do RMSE no Optuna é feita diretamente no espaço `log(PGA)` (sem inverter com `np.exp`).

## 5. Avaliação do Modelo (Evaluation)
Métricas acompanhadas para o conjunto de testes (exigindo valores finitos e estritamente positivos antes de `np.log`):
* **RMSE (`test_rmse`)** (Principal métrica de ranqueamento da tabela de resultados).
* **R² (`r2`)** (Coeficiente de Determinação na escala linear).
* **Intervalo de Confiança (95%) (`conf_interval_lower`, `conf_interval_upper`)**: Calculado estatisticamente (SciPy) usando a variância dos erros quadráticos das predições do conjunto de teste contra os valores reais.
* **Log RMSE (`test_log_rmse`)**: RMSE em logaritmo natural `log(PGA)`.
* **Log R² (`log_r2`)**: Coeficiente de Determinação em logaritmo natural `log(PGA)`.