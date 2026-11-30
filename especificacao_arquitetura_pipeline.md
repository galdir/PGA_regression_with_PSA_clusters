# Especificação de Arquitetura e Pipeline de Dados

## 1. Visão Geral do Projeto
**Objetivo:** Prever a Aceleração de Pico no Solo (PGA - *Peak Ground Acceleration*) utilizando algoritmos de Machine Learning. O projeto testa a hipótese principal de que a introdução de atributos gerados por clusterização de perfis de Aceleração Pseudo-Espectral (PSA) reduz significativamente o erro das predições, suprindo a ausência de dados geológicos detalhados do solo.

## 2. Fontes de Dados (Contrato `publicacoes_psa/v0005`)
* **Catálogo PGA (`earthquakes_pga.csv`)**: Contém os Registros de acelerograma com `record_id`, `seismic_id`, `station_key`, `file`, `gcmt_mw` (e `magnitude`/`magnitude_type` originais preservados), coordenadas epicentrais (`latitude`, `longitude`) distintas das coordenadas da estação, distâncias, ângulo de incidência, profundidade, `source_off_shore` e `peak_ground_acceleration`.
* **Publicação PSA v2 (`publicacoes_psa/v0005`)**: Selecionada explicitamente por `config.DEFAULT_PSA_V2_DIR`, composta pelos 6 artefatos da publicação (manifesto, registros, séries, matriz espectral, máscara esparsa `psa_invalid_periods.csv` e grade de períodos), validados por esquema, serialização, hashes SHA-256 dos CSVs e hashes canônicos dos JSONs.
  *(Nota histórica: os CSVs legados `earthquakes_psa.csv` e `earthquakes_psa_earthquakeid.csv`, assim como a chave composta `station_earthquakeid`, foram removidos após a migração.)*
* **Vínculo e Magnitude da Análise**:
  * PGA e PSA são vinculados por `record_id` com conferência de `seismic_id`, `station_key` e `file` (sem deduplicar arquivos distintos da mesma estação e Evento).
  * A Magnitude da análise é exclusivamente `gcmt_mw` confirmada (`config.ANALYSIS_MAGNITUDE_COLUMN`). Eventos inteiramente sem `gcmt_mw` ou Registros sem os atributos requeridos (`V2_REQUIRED_RAW_FEATURES`, ângulo positivo e PGA positiva/finita) são excluídos antes do split com diagnóstico por `record_id`. Mistura ou contradição de `gcmt_mw` dentro de um mesmo `seismic_id` é erro explícito.

## 3. Pipeline de Preparação Compartilhada (`data_preparation.prepare_data`)
Todos os consumidores mantidos (`main.py`, `run_tuning.py`, `generate_figures.py`, `run_cluster_analysis.py`, `test_determinism.py` e `main.ipynb`) compartilham a mesma interface pública `data_preparation.prepare_data(use_v2=True, ...)` (padrão):

### 3.1. Feature Engineering
* Cálculo do logaritmo do ângulo de incidência (`log_incidence_angle`).
* Categorização (Binning) de variáveis contínuas (`gcmt_mw` com limites `6.08`, `6.5` e `7.2`, Distância Epicentral, Profundidade, PGA).

### 3.2. Separação Treino / Teste em Estações Conhecidas (Data Split)
* **Agrupamento**: Eventos indivisíveis agrupados por `seismic_id`.
* **Restrições e Objetivo**: Fixa `13` Eventos no teste (`config.V2_TEST_EVENT_COUNT`), minimiza o desvio absoluto para `20%` dos Registros elegíveis (`config.V2_TARGET_TEST_RATIO = 0.2`) via otimização binária restrita (`scipy.optimize.milp` / HiGHS) e garante que toda estação presente no teste possua histórico no treino antes do LOF.
* **Desempate Determinístico**: Ordena `seismic_id` lexicograficamente, permuta com `numpy.random.PCG64(config.RANDOM_STATE)` e fixa cada Evento no treino quando ainda houver solução com o mesmo ótimo primário. Inviabilidade ou ausência de comprovação do ótimo falham explicitamente.

### 3.3. Tratamento de Outliers (LOF)
* **Algoritmo**: Local Outlier Factor (LOF) com 200 vizinhos (`config.V2_LOF_N_NEIGHBORS = 200`) e contaminação de `0.001` sobre `config.V2_OUTLIER_FEATURES` (usando `gcmt_mw`).
* **Aplicação**: Aplicado **exclusivamente sobre `train_df`**. Não redefine o histórico elegível de treino (`train_pre_lof_df`), não refaz o split e não remove observações de `test_df`.

### 3.4. Processamento de Sinais PSA e Clusterização
Os perfis espectrais são construídos exclusivamente a partir dos `record_id` elegíveis de `train_pre_lof_df`:
1. **Faixa, Papéis e Máscara**:
   * Utiliza apenas os pontos publicados na faixa nominal inclusiva de `0.1` a `2.0` s (380 pontos em `v0005`, sem interpolação).
   * Exige exatamente uma Série de cada papel `V`, `H1` e `H2` por Registro (preservando horizontais oblíquas, sem assumir `EW`/`NS`).
   * Em cada estação e período, somente Registros com `V`, `H1` e `H2` simultaneamente válidos por `psa_invalid_periods.csv` e finitos contribuem com pesos iguais; as contagens de suporte são preservadas. Ausência de suporte em qualquer ponto solicitado gera erro explícito (sem preenchimento).
2. **Representações**:
   * `spectral_coefs`: Razão espectral H/V (média aritmética de `H1/V` e `H2/V` das médias de componente, com `epsilon = 1e-9`).
   * `spectral_means`: Média aritmética dos três componentes `(V + H1 + H2) / 3`.
   * `spectral_horiz_means`: Média aritmética horizontal `(H1 + H2) / 2`.
   * `spectral_vert_means`: Média do componente vertical `V`.
3. **Clusterização (KMeans) e Mapa Único**:
   * Ajusta `MinMaxScaler` individual por estação e `KMeans` (`n_init=10`, semente explícita `config.RANDOM_STATE`) **somente sobre os perfis de treino**, preservando `config.OPTIMAL_K_VALUES`:
     * `spectral_coefs`: K = 5
     * `spectral_means`: K = 4
     * `spectral_horiz_means`: K = 4
     * `spectral_vert_means`: K = 3
   * Produz um único mapa `station_key -> cluster_id` por representação, aplicado a `train_df` e `test_df`. Estação sem rótulo no mapa de treino gera erro explícito (sem consultar PSA de teste).

## 4. Persistência, Avaliação e Limites Metodológicos
* `ExperimentContext` (`experiment_context.json`, `support_counts.csv`, `profile_<rep>.csv`) registra hashes dos 7 insumos, configuração, grade, IDs do split, política de histórico e mapas vinculados.
* Os pipelines são salvos localmente (`.joblib` / `.keras`) com vínculo `.meta.json` (`save_pipelines` / `load_pipelines`), rejeitando artefatos legados incompatíveis (como os resultados históricos em `./paper_1_results_revised/`).
* **Limites metodológicos**: O split externo avalia novos Eventos em estações conhecidas (não generaliza para estações nunca observadas); a validação interna por fold de tuning e o pré-processamento interno da DNN permanecem separados desta etapa.
* **Reprodutibilidade**: Seeds fixadas globalmente (`config.RANDOM_STATE = 42`) e verificadas por `python test_determinism.py`.