# Especificação de Arquitetura e Pipeline de Dados

## 1. Visão Geral do Projeto
**Objetivo:** Prever a Aceleração de Pico no Solo (PGA - *Peak Ground Acceleration*) utilizando algoritmos de Machine Learning. O projeto testa a hipótese principal de que a introdução de atributos gerados por clusterização de perfis de Aceleração Pseudo-Espectral (PSA) reduz significativamente o erro das predições, suprindo a ausência de dados geológicos detalhados do solo.

## 2. Fontes de Dados (Contrato `publicacoes_psa/v0005`)
*(Para o resumo do pré-processamento, curadoria, QC e enriquecimento executados na origem em `pga_psa_preprocessing`, consulte [`docs/origem-dados-pga-psa.md`](docs/origem-dados-pga-psa.md).)*
* **Catálogo PGA (`earthquakes_pga.csv`)**: Contém os Registros de acelerograma com `record_id`, `seismic_id`, `station_key`, `file`, `gcmt_mw` (e `magnitude`/`magnitude_type` originais preservados), coordenadas epicentrais (`latitude`, `longitude`) distintas das coordenadas da estação, `calculated_hypocentral_distance`, `depth`, `source_off_shore` e `peak_ground_acceleration`.
* **Publicação PSA v2 (`publicacoes_psa/v0005`)**: Selecionada explicitamente por `config.DEFAULT_PSA_V2_DIR`, composta pelos 6 artefatos da publicação (manifesto, registros, séries, matriz espectral, máscara esparsa `psa_invalid_periods.csv` e grade de períodos), validados por esquema, serialização, hashes SHA-256 dos CSVs e hashes canônicos dos JSONs.
  *(Nota histórica: os CSVs legados `earthquakes_psa.csv` e `earthquakes_psa_earthquakeid.csv`, o caminho `use_v2=False`, os módulos mortos `data_loader`/`clustering` e a chave composta `station_earthquakeid` foram removidos.)*
* **Vínculo e Magnitude da Análise**:
  * PGA e PSA são vinculados por `record_id` com conferência de `seismic_id`, `station_key` e `file` (sem deduplicar arquivos distintos da mesma estação e Evento).
  * A Magnitude da análise é exclusivamente `gcmt_mw` confirmada (`config.ANALYSIS_MAGNITUDE_COLUMN`). Eventos inteiramente sem `gcmt_mw` ou Registros sem os atributos requeridos (`V2_REQUIRED_RAW_FEATURES`: `depth > 0`, `calculated_hypocentral_distance > 0`, `source_off_shore` finito e `peak_ground_acceleration` positiva/finita) são excluídos antes do split com diagnóstico por `record_id`. Mistura ou contradição de `gcmt_mw` dentro de um mesmo `seismic_id` é erro explícito.

## 3. Pipeline de Preparação Compartilhada (`data_preparation.prepare_data`)
Todos os consumidores mantidos (`main.py`, `run_tuning.py`, `generate_figures.py`, `run_cluster_analysis.py`, `test_determinism.py` e `main.ipynb`) compartilham a mesma interface pública `data_preparation.prepare_data(use_v2=True, ...)` (contrato único; `use_v2=False` e `psa_path` levantam `ValueError`):

### 3.1. Feature Engineering
* Cálculo de `log_hypocentral_distance` e `log_depth` via logaritmo natural (`np.log`), compondo as cinco features GMPE em `config.V2_MODEL_NUM_FEATURES` (`gcmt_mw`, `log_hypocentral_distance`, `calculated_hypocentral_distance`, `log_depth`, `source_off_shore`).
* Categorização (Binning) de variáveis contínuas (`gcmt_mw` com limites `6.08`, `6.5` e `7.2`, Profundidade, PGA).

### 3.2. Separação Treino / Teste em Estações Conhecidas (Data Split)
* **Protocolo**: `known_stations_mw_stratified_v3` (versão `3.0`), agrupando Eventos indivisíveis por `seismic_id`, preservando estações conhecidas, estratificando por `gcmt_mw` antes do LOF (sem exigir 13 Eventos fixos; `test_event_count` é rejeitado) e exigindo ao menos um Evento com $M_{\min}$ e ao menos um Evento com $M_{\max}$ globais de `gcmt_mw` em `train_pre_lof_df` (`magnitude_envelope` e `test_mw_within_train_envelope`).
* **Guia canônico**: Consulte `data_preparation.py` (e o ADR 0004) para os limites dos quatro estratos, a política de cobertura de extremos de `gcmt_mw`, os seis critérios lexicográficos sobre `config.V2_TARGET_TEST_RATIO = 0.2` (`1/5`), a certificação via `scipy.optimize.milp` e o desempate determinístico com `PCG64(config.RANDOM_STATE)`.

### 3.3. Tratamento de Outliers (LOF)
* **Política padrão (ADR 0007)**: Desativado por padrão via `config.USE_LOF_OUTLIER_REMOVAL = False` (com sobrescrita booleana estrita opcional via `prep_config["use_lof"]`). Quando desativado, `train_df` preserva integralmente todos os registros de `train_pre_lof_df` (`lof_removed_records == 0`, `history_policy["lof_applied_to"] == "none"`).
* **Algoritmo (quando ativado com `use_lof=True`)**: Local Outlier Factor (LOF) com 200 vizinhos (`config.V2_LOF_N_NEIGHBORS = 200`) e contaminação de `0.001` sobre `config.V2_OUTLIER_FEATURES` (usando `gcmt_mw`).
* **Aplicação**: Quando ativo, é aplicado **exclusivamente sobre `train_df`**. Não redefine o histórico elegível de treino (`train_pre_lof_df`), não refaz o split e não remove observações de `test_df`.

### 3.4. Processamento de Sinais PSA e Clusterização
Os perfis espectrais são construídos exclusivamente a partir dos `record_id` elegíveis de `train_pre_lof_df`:
1. **Faixa, Papéis e Máscara**:
   * Utiliza apenas os pontos publicados na faixa nominal inclusiva de `0.1` a `2.0` s (380 pontos em `v0005`, sem interpolação).
   * Exige exatamente uma Série de cada papel `V`, `H1` e `H2` por Registro (preservando horizontais oblíquas, sem assumir `EW`/`NS`).
   * Em cada estação e período, somente Registros com `V`, `H1` e `H2` simultaneamente válidos por `psa_invalid_periods.csv` e finitos contribuem com pesos iguais; as contagens de suporte são preservadas. Ausência de suporte em qualquer ponto solicitado gera erro explícito (sem preenchimento).
2. **Representações (3 perfis ativos)**:
   * `spectral_coefs`: Razão espectral logarítmica H/V por registro ($\ln(\sqrt{H_1 H_2} / V)$, sem epsilon), agregada pela média simples por estação e período.
   * `spectral_means`: Resíduos espectrais de sítio ($\delta S2S$) via OLS por período com intercepto sobre `V2_MODEL_NUM_FEATURES` aplicada a $\frac{1}{3}(\ln V + \ln H_1 + \ln H_2)$, agregados pela média simples por estação e período.
   * `spectral_horiz_means`: Resíduos espectrais de sítio ($\delta S2S$) via OLS por período com intercepto sobre `V2_MODEL_NUM_FEATURES` aplicada a $\frac{1}{2}(\ln H_1 + \ln H_2)$, agregados pela média simples por estação e período.
   *(Nota: `spectral_vert_means` foi removido no contrato `v6` por ausência de respaldo teórico isolado.)*
3. **Codificações espectrais de estação (`hard_kmeans`, `kmeans_dist`, `wpca`)**:
   * Pondera os perfis em $\sqrt{\Delta \ln T}$ (sem `MinMaxScaler` nem reescalonamento individual por estação) **somente sobre os perfis de treino pré-LOF**, preservando `config.OPTIMAL_K_VALUES`:
     * `spectral_coefs`: K = 4
     * `spectral_means`: K = 4
     * `spectral_horiz_means`: K = 3
   * `hard_kmeans` (`clusters_<rep>`): rótulo discreto ajustado via `KMeans` (`n_init=50`, semente explícita `config.RANDOM_STATE`).
   * `kmeans_dist` (`kmeans_dist_<rep>`): vetor contínuo das $K$ distâncias euclidianas aos centróides do mesmo `KMeans`.
   * `wpca` (`wpca_<rep>`): vetor contínuo dos $K$ primeiros componentes principais (`PCA(n_components=K, svd_solver="full")`) com convenção determinística de sinal (`"max_abs_loading_positive"`).
   * Produz mapas únicos `station_key -> codificação` por variante, aplicados a `train_df` e `test_df`. Estação desconhecida gera erro explícito (`ValueError`, sem consultar PSA de teste).

## 4. Persistência, Avaliação e Limites Metodológicos
* `ExperimentContext` (`experiment_context.json` sob esquema `psa_v2_experiment_context_v7`, `support_counts.csv`, `profile_<rep>.csv` para os três perfis ativos) registra hashes dos 7 insumos, `model_num_features`, `outlier_features`, `site_encoding_policy`, `reported_soil_policy`, bloco `site_encodings` (`site_encoding_specs`, mapas de `hard_kmeans`, `kmeans_dist`, `wpca` e `soil_class`, e `wpca_explained_variance`), configuração (incluindo `use_lof`), grade, IDs do split, `magnitude_envelope`, `invariants` (`test_mw_within_train_envelope`), política de histórico (`lof_applied_to`: `"none"` ou `"train_regression_only"`), metadados por representação (`profile_method`) e mapas vinculados.
* Os pipelines são salvos localmente (`.joblib` / `.keras`) com vínculo `.meta.json` sob esquema `psa_v2_model_binding_v7` (`save_pipelines` / `load_pipelines`, incluindo `model_num_features`, `site_encoding_policy`, `variant_id`, `variant_binding`, `magnitude_envelope_policy` e `train_pre_lof_mw_range`), rejeitando artefatos legados ou de protocolos/esquemas anteriores (`v1`–`v6`, como os resultados históricos em `./paper_1_results_revised/`).
* **Avaliação científica e validação multi-split**: `evaluation.compute_residual_decomposition` calcula $\sigma_{\text{total}}$, $\mu$, $\tau$, $\phi_{S2S}$ e $\phi_{SS}$ em $\ln(\text{PGA})$; `main.py` grava a auditoria de consolidação de solo por estação em `soil_class_station_audit.csv`; `evaluation.compute_paired_block_bootstrap` compara `soil_class` e as 9 variantes PSA contra o baseline `none` e também as 9 variantes PSA diretamente contra `soil_class` com reamostragem por `seismic_id`; `run_multisplit.py` executa 5 partições MILP distintas com cortes de exclusão (*no-good cuts*), incluindo `soil_class` no conjunto padrão de variantes e recalculando perfis e codificações estritamente no treino pré-LOF de cada split.
* **Limites metodológicos**: O split externo avalia novos Eventos em estações conhecidas dentro da faixa de `gcmt_mw` coberta pelo treino pré-LOF (**escopo de interpolação em magnitude**: não avalia extrapolação fora dessa faixa) e não demonstra generalização para estações nunca observadas; a validação interna por fold de tuning e o pré-processamento interno da DNN permanecem separados desta etapa. Consulte o guia canônico em `data_preparation.py`.
* **Reprodutibilidade**: Seeds fixadas globalmente (`config.RANDOM_STATE = 42`) e verificadas por `python test_determinism.py`.