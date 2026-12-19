# Especificação: Gerador de Figuras (Análise Visual)

## 1. Visão Geral
Este documento especifica os requisitos para um novo script Python (ex: `generate_figures.py`) dedicado exclusivamente à geração das figuras e mapas para análise exploratória e resultados do projeto.
O objetivo é extrair essa responsabilidade do script de orquestração (`main.py`) e do notebook original, mantendo o código modular e organizado.

## 2. Entradas Necessárias
Para gerar todas as figuras, o script precisará carregar:
1. Dados preparados via `data_preparation.prepare_data(use_v2=True, cluster_col="all")` (`earthquakes_pga.csv` e os 6 artefatos de `publicacoes_psa/v0005`), usando `gcmt_mw` como magnitude da análise, coordenadas epicentrais (`latitude`, `longitude`) distintas das coordenadas da estação, papéis `V`/`H1`/`H2` (incluindo horizontais oblíquas) e faixa analítica nominal `[0.1, 2.0]` s com suporte de trios válidos.
2. *Shapefiles* do México para plotagem de mapas (`geopandas`).
3. As saídas de pré-processamento (amostra elegível, split por `seismic_id` em estações conhecidas, treino pré/pós-LOF, teste, perfis de treino, suportes e mapas de estação–cluster sem uso de PSA de teste).
4. O contexto de experimento (`ExperimentContext`) e os modelos/pipelines treinados vinculados (`.meta.json`) salvos em disco (rejeitando artefatos legados incompatíveis).

> **Nota sobre saídas históricas:** As figuras previamente gravadas em `./paper_1_results_revised/figures/` pertencem ao contrato legado anterior e não devem ser apresentadas como resultados da publicação `v0005`.

## 3. Diretório de Saída
As figuras deverão ser salvas em um diretório específico (ex: `./paper_1_results_revised/figures/`) com alta resolução (DPI adequado para publicação).

## 4. Lista de Figuras a Serem Geradas

O script deverá conter funções modulares para gerar exatamente as seguintes visualizações:

### 4.1. Análise Exploratória de Dados (EDA)
* **Figura 1: Mapa do Conjunto de Dados**
  * **Descrição:** Localização das estações sísmicas (círculos pretos) e dos epicentros dos terremotos (estrelas) no mapa do México.
  * **Detalhes:** A cor e o tamanho das estrelas devem indicar a magnitude dos terremotos.
* **Figura 2: Histogramas de Atributos**
  * **Descrição:** Matriz de subplots (ex: 4x3) com histogramas dos principais atributos do conjunto de dados, incluindo `log_hypocentral_distance` ("Log Hypocentral Distance") e `log_depth` ("Log Depth") no lugar de distância epicentral e ângulo de incidência.
  * **Detalhes:** Deve incluir uma linha contínua indicando a estimativa de densidade do kernel (`kde=True`).
* **Figura 3: Estudo de Caso de Evento Específico**
  * **Descrição:** Mapa com foco no terremoto de 12 (ou 19) de setembro de 2017.
  * **Detalhes:** Mostrar diversas estações localizadas a distâncias comparáveis do epicentro, posicionadas próximas umas das outras, evidenciando as variações notáveis na aceleração máxima do solo (PGA) registrada (tamanho/cor dos marcadores das estações baseados no PGA).

### 4.2. Análise de Sinais PSA (Pseudo-Spectral Accelerations)
* **Figura 4: Semelhança Intra-estação de PSAs**
  * **Descrição:** Subplots lado a lado mostrando PSAs de múltiplas ocorrências sísmicas.
  * **Detalhes:** À esquerda, PSAs da estação CALE; à direita, PSAs da estação ACAD. Objetivo: evidenciar a semelhança de formato dos sinais pertencentes à mesma estação independente do evento.
* **Figura 5: Vetores de Pré-processamento**
  * **Descrição:** Plot `1x3` mostrando os três perfis espectrais ativos de treino em escala logarítmica adimensional (sem `"cm/s²"`).
  * **Detalhes:** (a) Log Spectral Ratio (H/V) (`ln(H/V)`); (b) Three Axis Site Residuals (`δS2S`, `ln(PSA) Site Residual (δS2S)`); (c) Horizontal Site Residuals (`δS2S`).

### 4.3. Análise de Clusterização
* **Figura 6: Avaliação de Silhueta (Three Axis Site Residuals)**
  * **Descrição:** Gráficos da pontuação de silhueta (`SilhouetteVisualizer`) com `KMeans` (`n_init=50`) sobre a matriz ponderada em $\sqrt{\Delta \ln T}$ sem `MinMaxScaler`.
  * **Detalhes:** Avaliação de Ks (ex: 2 a 5) a partir dos resíduos de sítio de três eixos.
* **Figura 7: Agrupamentos KMeans - Resíduos de Sítio de Três Eixos (`δS2S`)**
  * **Descrição:** Curvas físicas não ponderadas e sem `MinMaxScaler` agrupadas em subplots (respeitando `config.OPTIMAL_K_VALUES['spectral_means'] = 4`), com `Period (s)` no eixo X e `δS2S (ln PSA)` no eixo Y. Sinais em cinza, média em vermelho.
* **Figura 8: Agrupamentos KMeans - Razão Espectral Logarítmica (`ln(H/V)`)**
  * **Descrição:** Curvas físicas não ponderadas e sem `MinMaxScaler` agrupadas em subplots (respeitando `config.OPTIMAL_K_VALUES['spectral_coefs'] = 4`), com `Period (s)` no eixo X e `ln(H/V)` no eixo Y.
* **Figura 9: Agrupamentos KMeans - Resíduos de Sítio Horizontais (`δS2S`)**
  * **Descrição:** Curvas físicas não ponderadas e sem `MinMaxScaler` agrupadas em subplots (respeitando `config.OPTIMAL_K_VALUES['spectral_horiz_means'] = 3`), com `Period (s)` no eixo X e `δS2S (ln PSA)` no eixo Y.
  *(Nota: `fig_10_kmeans_spectral_vert_means.png` foi removida no contrato `v6`.)*

### 4.4. Resultados de Modelagem e Regressão
* **Figura 11: PGA Medido vs Previsto (Baseline / Sem Cluster PSA)**
  * **Descrição:** Gráficos de dispersão (Scatter plot em escala log usando `evaluation.predict_linear_pga`) comparando os valores reais e previstos pelos modelos base (Random Forest, XGBoost, DNN, etc.).
  * **Detalhes:** Incluir a reta de identidade (y=x) pontilhada como referência.
* **Figura 12: PGA Medido vs Previsto (Com Cluster - Espectros Horizontais)**
  * **Descrição:** Idêntico à Figura 11, mas utilizando as previsões do modelo treinado com o atributo de clusterização de *Média de Espectros Horizontais* via `predict_linear_pga`.

### 4.5. Regionalização, Simulação e Comparação de Codificações
* **Figura 13: Mapa de Regionalização por Cluster**
  * **Descrição:** Mapa com a localização das estações sísmicas no México.
  * **Detalhes:** A cor dos círculos deve indicar explicitamente o cluster de *Média de Espectros Horizontais* a qual a estação pertence.
* **Figura 14: Simulação de PGA por Cluster (Terremoto Hipotético)**
  * **Descrição:** Gráfico de barras demonstrando o impacto direto do cluster na previsão de PGA utilizando `evaluation.predict_linear_pga` sobre o pipeline `Random Forest with PSA clusters_spectral_horiz_means` (eliminando dupla exponencial em `TransformedTargetRegressor` e normalizando escala para `Deep Neural Network*`).
  * **Detalhes:** PGA previsto para cada agrupamento de *média de espectros horizontais* (`0..K-1`, respeitando `OPTIMAL_K_VALUES['spectral_horiz_means']`) mantendo todas as outras variáveis constantes para um mesmo evento simulado.
* **Figura 15: Comparação de Codificações — `test_log_rmse` (`fig_15_comparacao_codificacoes_log_rmse.png`)**
  * **Descrição:** Gráfico comparativo gerado pelo handler `"encoding_comparison"` (quando `load_models=True` e há pipelines carregados) comparando `Baseline (No Site)`, `Reported Soil` (`soil_class`), `Hard K-Means`, `K-Means Dist` e `wPCA` em `test_log_rmse`.
* **Figura 16: Comparação de Codificações — Variabilidade $\phi_{S2S}$ (`fig_16_comparacao_codificacoes_phi_s2s.png`)**
  * **Descrição:** Gráfico comparativo gerado pelo handler `"encoding_comparison"` comparando `Baseline (No Site)`, `Reported Soil` (`soil_class`), `Hard K-Means`, `K-Means Dist` e `wPCA` quanto à redução de $\phi_{S2S}$ via `compute_residual_decomposition`.

## 5. Estrutura Proposta do Script
* `plot_eda_figures()`: Agrupa funções para as Figuras 1 a 3.
* `plot_psa_signals()`: Agrupa funções para as Figuras 4 e 5 (`1x3`).
* `plot_clustering_results()`: Agrupa funções para as Figuras 6 a 9.
* `plot_regression_results()`: Agrupa funções para as Figuras 11 e 12 (via `predict_linear_pga`).
* `plot_regionalization_and_simulation()`: Agrupa funções para as Figuras 13 e 14 (via `predict_linear_pga`).
* `plot_encoding_comparison()`: Gera Figuras 15 e 16 (handler `"encoding_comparison"`).
* `run_figures_pipeline()` / `main()`: Orquestra a geração e salva todas as figuras na pasta de resultados.