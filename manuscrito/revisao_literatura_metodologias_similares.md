# Pesquisa Científica: Metodologias Similares, Posicionamento para Publicação Q1 e Recomendações Técnicas

**Data:** 07 de dezembro de 2026  
**Escopo:** Levantamento bibliográfico de artigos científicos com metodologia correlata ao projeto *Refining PGA Prediction Models through Pseudo-Spectral Acceleration Clustering: A Machine Learning Approach*, seguido de análise crítica de competitividade para revistas de percentil alto (Q1), mapeamento de atributos (*features*) para modelos não lineares e estratégias pragmáticas de validação em múltiplos splits.

---

## 1. Síntese da Metodologia Atual do Repositório

O protocolo consolidado no repositório (`v0005`, descrito em [README.md](../README.md), [GLOSSARY.md](../GLOSSARY.md), [config.py](../config.py) e [data_preparation.py](../data_preparation.py)) apresenta os seguintes pilares:

- **Acervo e escopo:** 1.647 registros elegíveis de acelerogramas (72 eventos sísmicos distintos identificados por `seismic_id`, 149 estações no México), usando magnitude de momento confirmada do Global CMT (`gcmt_mw`) como magnitude da análise.
- **Atributos de fonte e trajetória (`V2_MODEL_NUM_FEATURES`):** `gcmt_mw`, `log_hypocentral_distance`, `calculated_hypocentral_distance`, `log_depth` e `source_off_shore`.
- **Caracterização de sítio sem $V_{S30}$ (somente no treino pré-LOF):** construção de perfis espectrais de estação na faixa de períodos válidos de $[0{,}1;\; 2{,}0]\text{ s}$ sob quatro representações:
  1. `clusters_spectral_coefs`: média por estação de $\ln(\sqrt{H_1 H_2}/V)$ (razão espectral H/V de PSA);
  2. `clusters_spectral_means`: média por estação dos resíduos espectrais de sítio ($\delta S2S$) considerando os três componentes;
  3. `clusters_spectral_horiz_means`: $\delta S2S$ dos componentes horizontais;
  4. `clusters_spectral_vert_means`: $\delta S2S$ do componente vertical.
- **Agrupamento não supervisionado:** *K-Means* ponderado por $\sqrt{\Delta \ln T}$ (`n_init=50`, sem `MinMaxScaler`), gerando um mapa único `station_key -> cluster_id` aplicado ao treino e ao teste sem vazamento do PSA de teste.
- **Divisão treino/teste:** protocolo `known_stations_mw_stratified_v3` (otimização MILP agrupada por `seismic_id`, estratificada por `gcmt_mw` com cobertura dos extremos globais no treino e exigência de estações conhecidas no teste — 59 eventos no treino pré-LOF e 13 eventos no teste).
- **Modelagem preditiva:** seis famílias de modelos prevendo $\ln(\text{PGA})$ via `TransformedTargetRegressor` (Regressão Linear, Regressão Polinomial, ElasticNet Polinomial, Random Forest, XGBoost e Deep Neural Network), avaliadas em escala linear e logarítmica ([modeling.py](../modeling.py), [evaluation.py](../evaluation.py)).

---

## 2. Artigos Científicos com Metodologia Similar

Os trabalhos mais próximos foram organizados em quatro eixos temáticos que se intersectam com o pipeline do projeto.

### Eixo 1 — Clusterização de resíduos espectrais de sítio ($\delta S2S$) em GMMs *(referências mais próximas)*

#### 1. Kotha, Cotton, & Bindi (2018)
- **Referência:** Kotha, S. R., Cotton, F., & Bindi, D. (2018). *A new approach to site classification: Mixed-effects Ground Motion Prediction Equation with spectral clustering of site amplification functions.* **Soil Dynamics and Earthquake Engineering**, 110, 318–329.
- **DOI:** https://doi.org/10.1016/j.soildyn.2018.01.051
- **Similaridade:** É a referência seminal mais próxima do pipeline de $\delta S2S$ do repositório. Extrai resíduos espectrais estação-a-estação ($\delta S2S(T)$) de registros de estações (KiK-net) e aplica agrupamento não supervisionado (*spectral clustering* / *k-means*) diretamente sobre as curvas de amplificação empírica para definir classes de sítio puramente orientadas a dados e reincorporá-las em uma GMPE.
- **Diferença:** Emprega GMPE paramétrica de efeitos mistos em vez de comparar múltiplos algoritmos de *Machine Learning* (RF, XGBoost, DNN), e não contrasta $\delta S2S$ com $\ln(\text{H/V})$ de PSA sob o mesmo protocolo.
- **Uso sugerido no manuscrito:** Citação obrigatória na Introdução, Revisão Bibliográfica e Discussão (principal ponto de comparação para redução de $\phi_{S2S}$ via clusterização de curvas $\delta S2S$).

#### 2. Bergamo et al. (2023)
- **Referência:** Bergamo, P., Fäh, D., Panzera, F., Cauzzi, C., Glueer, F., Perron, V., & Wiemer, S. (2023). *A site amplification model for Switzerland based on site-condition indicators and incorporating local response as measured at seismic stations.* **Bulletin of Earthquake Engineering**, 21, 5831–5865.
- **DOI:** https://doi.org/10.1007/s10518-023-01766-z
- **Similaridade:** Combina redução de dimensionalidade (UMAP) e agrupamento (*hierarchical clustering*) de respostas espectrais locais medidas em estações sísmicas para modelar amplificação de sítio e reduzir incerteza.
- **Diferença:** Integra indicadores geológicos e topográficos adicionais para extrapolar o modelo a locais não instrumentados, enquanto o protocolo atual foca em estações conhecidas (*known-station split*).

---

### Eixo 2 — Classificação de sítios via razão espectral H/V de PSA e *K-Means*

#### 3. Zhao et al. (2006)
- **Referência:** Zhao, J. X., Irikura, K., Zhang, J., Fukushima, Y., Somerville, P. G., Asano, A., Ohno, Y., Oouchi, T., Takahashi, T., & Ogawa, H. (2006). *An Empirical Site-Classification Method for Strong-Motion Stations in Japan Using H/V Response Spectral Ratio.* **Bulletin of the Seismological Society of America**, 96(3), 914–925.
- **DOI:** https://doi.org/10.1785/0120050124
- **Similaridade:** Referência clássica para o uso da razão espectral **H/V de espectros de resposta (PSA)** — exatamente a grandeza usada em `clusters_spectral_coefs` — na classificação de estações sem perfis geotécnicos completos.
- **Diferença:** Classifica estações a partir do período predominante e classes discretas de referência (SC I–IV), sem clusterização não supervisionada da curva espectral completa.

#### 4. Zhu, Pilz, & Cotton (2020)
- **Referência:** Zhu, C., Pilz, M., & Cotton, F. (2020). *Evaluation of a novel application of earthquake HVSR in site-specific amplification estimation.* **Soil Dynamics and Earthquake Engineering**, 139, 106301.
- **DOI:** https://doi.org/10.1016/j.soildyn.2020.106301
- **Similaridade:** Aplica **K-Means** sobre espectros de amplificação vertical (eHVSR) para agrupar estações com comportamentos espectrais semelhantes e corrigir a estimativa de amplificação de sítio a partir de H/V de terremotos.
- **Diferença:** Tem como objetivo final a estimação da função de transferência/amplificação espectral, e não o uso dos rótulos de cluster como atributos categóricos em regressores de PGA.

#### 5. Ji et al. (2020)
- **Referência:** Ji, K., Wen, R., Ren, Y., & Dhakal, Y. P. (2020). *Nonlinear seismic site response classification using K-means clustering algorithm: Case study of the September 6, 2018 Mw 6.6 Hokkaido Iburi-Tobu earthquake, Japan.* **Soil Dynamics and Earthquake Engineering**, 128, 105907.
- **DOI:** https://doi.org/10.1016/j.soildyn.2019.105907
- **Similaridade:** Utiliza *K-Means* sobre métricas derivadas de razão espectral H/V para classificar estações conforme sua resposta de sítio e comportamento não linear sem depender apenas de $V_{S30}$.

---

### Eixo 3 — *Machine Learning* em GMMs usando HVSR / perfis espectrais como *proxy* de sítio

#### 6. Zaker Esteghamati, Kottke, & Rodriguez-Marek (2022)
- **Referência:** Zaker Esteghamati, M., Kottke, A. R., & Rodriguez-Marek, A. (2022). *A Data-Driven Approach to Evaluate Site Amplification of Ground-Motion Models Using Vector Proxies Derived from Horizontal-to-Vertical Spectral Ratios.* **Bulletin of the Seismological Society of America**, 112(6), 3129–3143.
- **DOI:** https://doi.org/10.1785/0120220106
- **Similaridade:** Alinhamento direto com a motivação do manuscrito — utiliza **vetores espectrais de HVSR** como *proxy* de sítio em modelos de *Machine Learning* (Random Forest, SVM) para capturar efeitos locais em GMMs e reduzir $\phi_{S2S}$ sem depender exclusivamente de $V_{S30}$.
- **Diferença:** Injeta o vetor contínuo de HVSR diretamente nos modelos de ML, ao passo que o presente projeto comprime o perfil espectral da estação em rótulos discretos via *K-Means* (reduzindo dimensionalidade e viabilizando uso direto em modelos lineares e polinomiais).

#### 7. Zhu et al. (2022)
- **Referência:** Zhu, C., Cotton, F., Kawase, H., & Bradley, B. (2022). *How Well Can We Predict Earthquake Site Response So Far? Machine Learning vs. Physics-Based Modeling.* **Earthquake Spectra**, 39(1), 478–504.
- **DOI:** https://doi.org/10.1177/87552930221116399
- **Similaridade:** Avalia modelos de ML alimentados por *proxies* de sítio baseados em HVSR e características de estação para prever amplificação espectral, discutindo limites de generalização e ganho real frente a modelos físicos.

---

### Eixo 4 — Comparação de modelos de ML (RF, XGBoost, DNN) na previsão de PGA / GMPEs

#### 8. Kubo et al. (2020)
- **Referência:** Kubo, H., Kunugi, T., Suzuki, W., Suzuki, S., & Aoi, S. (2020). *Hybrid predictor for ground-motion intensity with machine learning and conventional ground motion prediction equation.* **Scientific Reports**, 10, 11871.
- **DOI:** https://doi.org/10.1038/s41598-020-68630-x
- **Similaridade:** Estudo de referência para previsão de PGA em escala logarítmica com ML (especialmente árvores/ensembles), destacando riscos de *overfitting* e extrapolação em magnitudes/distâncias extremas (diretamente ligado ao escopo de interpolação em magnitude definido no split `v3`).

#### 9. Wang et al. (2023)
- **Referência:** Wang, X., Wang, Z., Wang, J., & Li, Z. (2023). *Machine learning based ground motion site amplification prediction.* **Frontiers in Earth Science**, 11, 1053085.
- **DOI:** https://doi.org/10.3389/feart.2023.1053085
- **Similaridade:** Benchmark direto comparando **Random Forest, XGBoost e Deep Neural Networks (DNN)** em registros de estações sísmicas (KiK-net) para modelagem de efeitos de sítio e movimento forte.

#### 10. Mohammadi et al. (2023)
- **Referência:** Mohammadi, A., Karimzadeh, S., Banimahd, S. A., Ozsarac, V., & Lourenço, P. B. (2023). *The potential of region-specific machine-learning-based ground motion models: Application to Turkey.* **Soil Dynamics and Earthquake Engineering**, 171, 108008.
- **DOI:** https://doi.org/10.1016/j.soildyn.2023.108008
- **Similaridade:** Compara múltiplos algoritmos de ML (incluindo RF, XGBoost e redes neurais) na construção de GMMs regionais para PGA e PSA a partir de atributos de fonte, trajetória e sítio.

---

## 3. Matriz Comparativa

| Estudo | Perfil espectral da estação | Clusterização não supervisionada | Modelos preditivos | Alvo |
| :--- | :--- | :--- | :--- | :--- |
| **Kotha et al. (2018)** | $\delta S2S(T)$ | Sim (*Spectral* / *K-Means*) | GMPE efeitos mistos | PSA / PGA |
| **Bergamo et al. (2023)** | Resposta espectral local + indicadores geoespaciais | Sim (UMAP + *Hierarchical*) | Modelo empírico de amplificação | Amplificação de sítio |
| **Zhao et al. (2006)** | H/V de PSA | Não (classes SC I–IV por $T_0$) | Classificação empírica | Classe de sítio |
| **Zhu et al. (2020)** | eHVSR / amplificação vertical | Sim (*K-Means*) | Correção empírica (`c-HVSR`) | Amplificação de sítio |
| **Ji et al. (2020)** | Métricas de HVSR | Sim (*K-Means*) | Classificação de não-linearidade | Classe de resposta do solo |
| **Zaker Esteghamati et al. (2022)** | Vetor contínuo de HVSR | Não | ML (RF, SVM) | Amplificação / $\delta S2S$ |
| **Kubo et al. (2020) / Wang et al. (2023) / Mohammadi et al. (2023)** | *Proxies* locais / $V_{S30}$ / geometria | Não | RF, XGBoost, DNN | PGA / PSA / Amplificação |
| **Este trabalho** | $\ln(\text{H/V})$ de PSA **e** $\delta S2S(T)$ (3 eixos, H e V) | Sim (*K-Means* ponderado em $\sqrt{\Delta \ln T}$, só no treino) | Linear, Polinomial, ElasticNet, RF, XGBoost, DNN | $\ln(\text{PGA})$ em eventos inéditos |

---

## 4. Avaliação Crítica para Publicação em Revista Q1 (Percentil Alto)

### 4.1. Pontos fortes já em nível Q1
1. **Higiene contra *data leakage*:** reconciliação de catálogo com verificação por SHA-256 (`v0005`), uso de `gcmt_mw`, divisão agrupada por `seismic_id`, e construção de perfis espectrais, *K-Means* e LOF estritamente no treino.
2. **Sinal empírico consistente em $\ln(\text{PGA})$:** conforme [experiments_results.csv](../paper_1_results_revised/experiments_results.csv), `clusters_spectral_means` reduz `test_log_rmse` de **0,86–0,90** para **0,707–0,733** (redução de ~17% a 21%) e eleva `log_r2` de **~0,64** para **0,76**; `clusters_spectral_coefs` ($\ln(\text{H/V})$) reduz `test_log_rmse` em ~11% (0,865 → 0,766).
3. **Comparação controlada de representações sem $V_{S30}$:** contraste direto entre $\ln(\text{H/V})$ de PSA e $\delta S2S$ por componente sob o mesmo protocolo reprodutível.

### 4.2. Os 5 gargalos que hoje bloqueiam um aceite Q1
1. **Avaliação em um único split com apenas 13 eventos no teste:** em GMMs, a variabilidade entre eventos ($\delta B_e$) faz com que 1 ou 2 terremotos atípicos dominem o RMSE. Revisores Q1 exigem evidência de estabilidade em múltiplos splits agrupados por `seismic_id` + teste estatístico pareado por evento.
2. **Ausência de métricas e *baselines* padrão da sismologia de engenharia:**
   - Falta **decomposição de resíduos** em $\tau$ (entre-eventos), $\phi_{S2S}$ (estação-a-estação) e $\phi_{SS}$ (intra-estação) para comprovar que os clusters reduzem especificamente $\phi_{S2S}$.
   - Falta comparação contra *baseline* tradicional de sítio (`soil_type`, já presente em [earthquakes_pga.csv](../earthquakes_pga.csv)) e contra representação espectral contínua (ex.: PCA dos perfis), respondendo ao porquê de discretizar em clusters frente a Zaker Esteghamati et al. (2022) e Kotha et al. (2018).
3. **Paradoxo nos resultados atuais (escala log vs. linear e modelos simples vencendo ML complexo):**
   - Em [experiments_results.csv](../paper_1_results_revised/experiments_results.csv), `Linear Regression + clusters_spectral_means` alcança o melhor `test_log_rmse` (`0,7067`), superando RF (`0,7168`), XGBoost (`0,7072`) e DNN (`0,7329`).
   - Em escala linear, `XGBoost + clusters_spectral_means` (`R² = -0,103`) e `DNN + clusters_spectral_means` (`R² = -0,351`) degradam severamente.
   - Se o comportamento persistir após tuning específico (`USE_CLUSTER_SPECIFIC_TUNING = True`) e avaliação multi-split, deve ser reposicionado honestamente como um achado sobre parcimônia em catálogos com dezenas de eventos, em vez de prometer superioridade de modelos profundos.
4. **Pendências abertas do [BACKLOG.md](BACKLOG.md):** isolamento de LOF/clusters dentro da validação interna do tuning e da DNN, substituição do intervalo t-Student (hoje truncado em `0,0`) por incerteza agrupada por evento, correção das figuras e alinhamento integral do manuscrito.
5. **Posicionamento claro de novidade:** frente a Kotha et al. (2018) e Zaker Esteghamati et al. (2022), destacar como contribuição central a avaliação controlada e livre de vazamento entre $\ln(\text{H/V})$ de PSA, $\delta S2S$ por componente e classificação tradicional de solo em uma rede regional com escassez de $V_{S30}$ (cenário *partially non-ergodic / known-station*), analisando o *trade-off* entre complexidade do regressor, redução de $\phi_{S2S}$ e comportamento nos extremos em escala linear.

---

## 5. Atributos (*Features*) da Literatura para Destravar Modelos Não Lineares

Com apenas as 5 features atuais (`gcmt_mw`, `log_hypocentral_distance`, `calculated_hypocentral_distance`, `log_depth`, `source_off_shore`) + 1 variável categórica de 4 clusters, a relação com $\ln(\text{PGA})$ é quase integralmente linear/aditiva (forma clássica de GMPE), deixando pouco espaço para RF, XGBoost e DNN superarem a Regressão Linear.

Os atributos utilizados nos artigos correlatos que geram interações genuinamente não lineares são:

1. **Features espectrais contínuas da estação *(já deriváveis de `publicacoes_psa/v0005`, só no treino)*:**
   - Período/frequência fundamental de ressonância ($T_0$ ou $f_0$) e amplitude de pico ($A_0$) da curva média de $\ln(\text{H/V})$ da estação (Zhu et al., 2020, 2022; Zaker Esteghamati et al., 2022);
   - Médias de $\delta S2S$ ou $\ln(\text{H/V})$ por bandas de período (ex.: curto `0,1–0,3 s`, médio `0,3–1,0 s`, longo `1,0–2,0 s`) ou primeiros componentes principais (PCA) do perfil espectral — preservando resolução de alta frequência (crítica para PGA) e permitindo interações não lineares de resposta do solo com $(M_w, R)$.
2. **Regime tectônico e mecanismo focal *(derivável do Global CMT, já consultado para `gcmt_mw`)*:**
   - Estilo de falha (*normal*, *reverse/thrust*, *strike-slip* ou `rake`/`dip`) e distinção entre eventos **interface**, **intraplaca (*intraslab*)** e **crustais** (Kubo et al., 2020; Mohammadi et al., 2023; Kotha et al., 2018). No México, eventos *intraslab* produzem PGA de alta frequência substancialmente maior que eventos de interface de mesma magnitude e distância, criando forte interação não linear com profundidade, distância e `source_off_shore`.
3. **Geometria de propagação e localização epicentral *(já presentes em `earthquakes_pga.csv`)*:**
   - `latitude` e `longitude` do epicentro (capturam atenuação regional diferenciada, como antearco vs. cinturão vulcânico — Kubo et al., 2020; monitorar *overfitting* geográfico no GroupKFold);
   - `calculated_azimuth` (`sin(θ)`, `cos(θ)`), `calculated_incidence_angle` e `calculated_epicentral_distance` junto com `depth`.
4. ***Proxies* topográficos/geoespaciais abertos *(sem furo de sondagem)*:**
   - Declividade topográfica (*topographic slope*) e elevação/rugosidade extraídas de DEM aberto (SRTM/Copernicus) nas coordenadas da estação (Bergamo et al., 2023; Zhu et al., 2022; Wang et al., 2023).

**Ressalva de porte amostral:** nos estudos de KiK-net/K-NET onde DNN e XGBoost se destacam (Kubo et al., 2020; Wang et al., 2023), há centenas a milhares de eventos. Com **72 eventos**, Random Forest e XGBoost bem regularizados (com `USE_CLUSTER_SPECIFIC_TUNING = True`) tendem a se beneficiar dessas features, enquanto a DNN continua sujeita a maior variância.

---

## 6. Estratégias Pragmáticas para Validação em Múltiplos Splits

A preocupação com a explosão combinatória (6 modelos × 5 representações = 30 combinações) concentra-se no **custo do *tuning* exaustivo** (500 trials Optuna / 100 KerasTuner), não no *fit* em si (em ~1.300 registros, ajustar 5 splits de modelos lineares leva segundos; RF e XGBoost levam ~1–2 minutos; DNN leva ~5–10 minutos).

Três opções ordenadas por força perante revisores Q1:

| Opção | Desenho experimental | Custo computacional | Aceitação em revista Q1 |
| :--- | :--- | :--- | :--- |
| **1. Ouro (Recomendada)** | **5-fold agrupado por `seismic_id`** (ou 5 seeds do split MILP) recalculando perfis, clusters e LOF em cada *fold*, com **tuning enxuto** (ex.: 50 trials Optuna TPE para RF/XGB; 15–20 para DNN). | Moderado (minutos a poucas horas) | **Alta** — avalia quase todos os 72 eventos fora da amostra, reporta média ± DP e elimina viés de split único. |
| **2. Intermediária** | **Split principal único (`seed=42`)** para figuras detalhadas e estudo de caso + **subseção de sensibilidade em 5–10 seeds do split MILP** para as 30 combinações (com hiperparâmetros fixos/regularizados transparentes ou tuning leve em RF/XGB). | Baixo (poucos minutos) | **Boa** — neutraliza a principal crítica sobre os 13 eventos de teste mantendo o fluxo atual. |
| **3. Mínima** | **Split único + *block bootstrap* pareado por `seismic_id`** sobre $\Delta\text{log-RMSE}$ (modelo com cluster − baseline). | Muito baixo (segundos) | **Arriscada em Q1** (viável em Q2) — com apenas 13 blocos, os intervalos permanecem largos. |

---

## 7. Referências Bibliográficas

- Bergamo, P., Fäh, D., Panzera, F., Cauzzi, C., Glueer, F., Perron, V., & Wiemer, S. (2023). A site amplification model for Switzerland based on site-condition indicators and incorporating local response as measured at seismic stations. *Bulletin of Earthquake Engineering*, 21, 5831–5865. https://doi.org/10.1007/s10518-023-01766-z
- Ji, K., Wen, R., Ren, Y., & Dhakal, Y. P. (2020). Nonlinear seismic site response classification using K-means clustering algorithm: Case study of the September 6, 2018 Mw 6.6 Hokkaido Iburi-Tobu earthquake, Japan. *Soil Dynamics and Earthquake Engineering*, 128, 105907. https://doi.org/10.1016/j.soildyn.2019.105907
- Kotha, S. R., Cotton, F., & Bindi, D. (2018). A new approach to site classification: Mixed-effects Ground Motion Prediction Equation with spectral clustering of site amplification functions. *Soil Dynamics and Earthquake Engineering*, 110, 318–329. https://doi.org/10.1016/j.soildyn.2018.01.051
- Kubo, H., Kunugi, T., Suzuki, W., Suzuki, S., & Aoi, S. (2020). Hybrid predictor for ground-motion intensity with machine learning and conventional ground motion prediction equation. *Scientific Reports*, 10, 11871. https://doi.org/10.1038/s41598-020-68630-x
- Mohammadi, A., Karimzadeh, S., Banimahd, S. A., Ozsarac, V., & Lourenço, P. B. (2023). The potential of region-specific machine-learning-based ground motion models: Application to Turkey. *Soil Dynamics and Earthquake Engineering*, 171, 108008. https://doi.org/10.1016/j.soildyn.2023.108008
- Wang, X., Wang, Z., Wang, J., & Li, Z. (2023). Machine learning based ground motion site amplification prediction. *Frontiers in Earth Science*, 11, 1053085. https://doi.org/10.3389/feart.2023.1053085
- Zaker Esteghamati, M., Kottke, A. R., & Rodriguez-Marek, A. (2022). A Data-Driven Approach to Evaluate Site Amplification of Ground-Motion Models Using Vector Proxies Derived from Horizontal-to-Vertical Spectral Ratios. *Bulletin of the Seismological Society of America*, 112(6), 3129–3143. https://doi.org/10.1785/0120220106
- Zhao, J. X., Irikura, K., Zhang, J., Fukushima, Y., Somerville, P. G., Asano, A., Ohno, Y., Oouchi, T., Takahashi, T., & Ogawa, H. (2006). An Empirical Site-Classification Method for Strong-Motion Stations in Japan Using H/V Response Spectral Ratio. *Bulletin of the Seismological Society of America*, 96(3), 914–925. https://doi.org/10.1785/0120050124
- Zhu, C., Cotton, F., Kawase, H., & Bradley, B. (2022). How Well Can We Predict Earthquake Site Response So Far? Machine Learning vs. Physics-Based Modeling. *Earthquake Spectra*, 39(1), 478–504. https://doi.org/10.1177/87552930221116399
- Zhu, C., Pilz, M., & Cotton, F. (2020). Evaluation of a novel application of earthquake HVSR in site-specific amplification estimation. *Soil Dynamics and Earthquake Engineering*, 139, 106301. https://doi.org/10.1016/j.soildyn.2020.106301
