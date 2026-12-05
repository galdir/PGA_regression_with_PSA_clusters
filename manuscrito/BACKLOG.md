# Backlog da revisão do manuscrito v12

Anotação de 28 de novembro de 2026 com as pendências identificadas na comparação entre o [manuscrito v12](<Manuscript - v12 - IEEE_LAT template.md>) e os dados, código, modelos e resultados atuais. A ordem sugerida é corrigir o experimento, regenerar os resultados e então atualizar o artigo.

## Pendências na ordem sugerida

- [x] **Reconciliar o catálogo PGA na origem e integrar a regressão aos produtos versionados de PGA e PSA.** O catálogo reconciliado possui auditoria e Rejeições na origem, e os sete insumos copiados conferem por SHA-256. A regressão consome a publicação PSA v0005, vincula os Registros por `record_id` e preserva arquivos distintos da mesma estação e Evento, respeitando os componentes `V/H1/H2` e a Máscara de períodos válidos. O catálogo contém 1.687 Registros; a amostra elegível usa Mw GCMT confirmada e contém 1.647 Registros de 72 Eventos e 149 estações, com exclusões identificadas. Referências: [spec implementada](../.scratch/consumo-psa-v0005/spec.md), [preparação compartilhada](../data_preparation.py) e [integração do acervo](../tests/test_v0005_integration.py).

- [x] **Retomar o split por terremoto com cobertura de estações conhecidas.** O split determinístico agrupa Eventos indivisíveis por `seismic_id`, preserva todos os Registros elegíveis entre as partições e exige que toda estação do teste tenha histórico no treino anterior ao LOF. No acervo v0005, são 59 Eventos e 1.318 Registros no treino antes do LOF, e 13 Eventos e 329 Registros no teste. Referências: [contrato atual do split](../.scratch/consumo-psa-v0005/spec.md), [implementação](../known_station_split.py) e [testes do split](../tests/test_v0005_split.py).

- [x] **Construir os clusters de estação exclusivamente com PSA de treino.** Perfis, normalização e KMeans usam somente o histórico elegível de treino anterior ao LOF. Um único mapa `station_key -> cluster_id` por representação atribui os mesmos rótulos ao treino e ao teste, sem sobrescrita por clusters derivados dos espectros reservados. Os testes verificam que alterar apenas o PSA de teste preserva perfis, suportes, mapas e rótulos. Referências: [preparação dos perfis e mapas](../psa_v2.py), [orquestração](../main.py) e [testes de independência do PSA de teste](../tests/test_v0005_clustering.py).

- [ ] **Isolar o pré-processamento na validação interna.** O tuning prepara LOF e clusters antes da validação cruzada. Reavaliar o ajuste dessas etapas dentro de cada divisão, definindo o tratamento de estações sem histórico na parcela de treino. Na DNN final, o pré-processador também é ajustado antes de separar treino e validação. Referências: [preparação do tuning](../run_tuning.py), [validação cruzada](../modeling.py) e [treinamento final](../main.py).

- [ ] **Revisar a avaliação da incerteza e do ganho dos clusters.** O intervalo atual é calculado a partir dos erros quadráticos agregados; não é um intervalo de previsão de cada PGA. Definir uma comparação pareada entre modelos que considere a dependência dos registros de um mesmo terremoto, distinguindo redução observada de evidência de significância estatística. Referência: [avaliação](../evaluation.py).

- [ ] **Corrigir as figuras e conferir seus cenários.** O gerador usa K=4 para todos os gráficos de agrupamentos, enquanto a configuração usa H/V=5, três eixos=4, horizontal=4 e vertical=3. A simulação aplica uma segunda exponencial à saída do `TransformedTargetRegressor`, produzindo valores da ordem de 10³⁰. Conferir também a mudança do cenário simulado e a data do estudo de caso: o código usa 19 de setembro de 2017, enquanto o manuscrito informa dia 12. Referências: [gerador de figuras](../generate_figures.py) e [configuração](../config.py).

- [ ] **Regenerar os resultados com rastreabilidade.** Depois das correções, repetir os experimentos e gerar tabelas, modelos e figuras consistentes entre si. Registrar dados utilizados, IDs do split, sementes, configuração, ambiente, quantidade efetiva de tentativas do tuning e hiperparâmetros usados. Explicitar se os modelos com clusters reutilizam os parâmetros base ou usam tuning específico; atualmente `USE_CLUSTER_SPECIFIC_TUNING = False`, coerente com os RF salvos. Os ganhos atuais não devem virar metas de aceite para a nova execução.

- [ ] **Delimitar as afirmações sobre solo e aplicação futura.** O ganho preditivo não demonstra, por si só, classificação geotécnica. Os dados incluem descrições em `soil_type`, mas o fluxo atual não valida os clusters contra uma referência geotécnica. Distinguir novos terremotos em estações conhecidas, estações nunca observadas e avaliação cronológica. A aplicação com sensores portáteis e eventos fracos permanece uma proposta sem experimento específico.

- [ ] **Atualizar métodos, tabelas, figuras, resumo e conclusões do manuscrito.** Rever contagens da base e das categorias de magnitude, divisão treino/teste, LOF apenas no treino, transformação de PGA em logaritmo, exclusão do azimute, valores e critério de K, fórmula H/V e hiperparâmetros efetivos. O código calcula razões entre médias espectrais, o que deve ser distinguido de uma média das razões por evento. Atualizar a descrição da DNN para o procedimento efetivamente executado, conferir os períodos espectrais e substituir as afirmações de ganho universal, superioridade dos três eixos e redução de 10%. Corrigir também a inconsistência da v12 que atribui a menor mediana ao método vertical, embora a própria tabela antiga indique três eixos.

- [ ] **Alinhar a documentação do repositório ao protocolo consolidado.** Revisar [README](../README.md), [especificação de modelagem](../especificacao_modelagem.md), [arquitetura do pipeline](../especificacao_arquitetura_pipeline.md) e [especificação das figuras](../especificacao_gerador_figuras.md), preservando uma explicação consistente com o código e a execução usada no artigo.

## Ideias de novas features e experimentos complementares

Anotações para avaliar extensões de engenharia de atributos, especialmente para explorar melhor os modelos não-lineares (Random Forest, XGBoost e DNN) e reduzir o trade-off nos extremos em escala linear:

- [ ] **Testar features espaciais e de propagação já presentes no catálogo (maior potencial para modelos não-lineares).** Avaliar `latitude` e `longitude` do epicentro, `calculated_azimuth` codificado como `sin(θ)` e `cos(θ)` (evitando descontinuidade em 0°/360°), `calculated_incidence_angle` e `angle_to_the_nearest_horizontal_sensor` — todas disponíveis em [earthquakes_pga.csv](../earthquakes_pga.csv) com < 0,2% de ausentes e conhecidas *a priori*. Monitorar na validação cruzada agrupada por `seismic_id` o risco de *overfitting* geográfico em regiões com poucos eventos.

- [ ] **Testar representação contínua do sítio (experimento complementar para modelos não-lineares).** Avaliar o uso das distâncias contínuas de cada estação aos centróides do K-Means ou dos primeiros componentes principais (PCA) do perfil espectral PSA, sempre ajustados exclusivamente em `train_pre_lof_df`. Permite que árvores e DNN aprendam interações suaves entre resposta espectral, magnitude e distância, sem substituir a avaliação principal baseada em clusters discretos.

- [ ] **Avaliar termos físicos derivados de GMPEs clássicas.** Testar saturação em magnitude (`gcmt_mw²`), interação `gcmt_mw × log_hypocentral_distance`, saturação em campo próximo (`ln(sqrt(R² + c²))`) e interações `cluster × gcmt_mw` ou `cluster × log_hypocentral_distance` (para capturar resposta não-linear do solo em eventos fortes, onde `test_rmse` linear hoje se degrada mais).

- [ ] **Executar tuning específico ao adicionar features/clusters e definir escopo do `δS2S`.** Ao testar novas features, habilitar `USE_CLUSTER_SPECIFIC_TUNING = True` em [config.py](../config.py) para reotimizar RF, XGBoost e DNN em [run_tuning.py](../run_tuning.py) no novo espaço de entrada. Decidir explicitamente se as novas features entram apenas na regressão de PGA ou também no OLS que calcula os resíduos de sítio (`δS2S`) em [data_preparation.py](../data_preparation.py).

- [ ] **Preservar restrições contra vazamento e preservar a hipótese dos clusters.** Não incluir `duration` (medida *a posteriori* no acelerograma — *data leakage* operacional) nem `station_latitude`, `station_longitude` ou `station_key` (memorizariam estações conhecidas e anulariam o papel dos clusters). Se `soil_type` for aproveitado após padronização dos rótulos, usá-lo apenas como *baseline* comparativo (*clusters de PSA vs. classificação tradicional de solo*).

## Referência dos resultados anteriores às correções

Os números abaixo registram a divergência encontrada. Como a amostra e o protocolo mudaram entre a v12 e a execução atual, a diferença absoluta de RMSE não mede uma piora isolada dos modelos. A execução atual ainda apresenta as pendências metodológicas listadas acima.

| Indicador | Manuscrito v12 | Resultados atuais |
| --- | --- | --- |
| RMSE do RF sem clusters | 34,82 cm/s² | 48,26 cm/s² |
| Melhor representação para RF | Três eixos | Horizontal |
| RMSE do melhor RF | 31,19 cm/s² | 46,26 cm/s² |
| R² do melhor RF | 0,76 | 0,507 |
| Redução sobre o RF sem clusters | 10,43% | 4,16% |

A base atual tem 1.663 registros PGA brutos e 1.643 após o cruzamento com PSA, em 168 estações. O treino contém 1.302 registros antes do LOF e 1.300 depois; o teste mantém 341. O arquivo PSA contém 4.848 espectros, 1.616 pares estação–ID de terremoto e 65 IDs de terremoto. Essas contagens devem ser atualizadas após a reconciliação dos identificadores. A distinção entre terremotos, pares estação–evento e espectros precisa aparecer no artigo.

Na [tabela atual dos 30 experimentos](../paper_1_results_revised/experiments_results.csv), o RF horizontal tem o menor RMSE absoluto. O maior ganho percentual é do XGBoost com três eixos, de 4,62%. O ElasticNet praticamente não muda; algumas combinações pioram. As medianas de RMSE são 52,26 sem clusters, 52,68 para H/V, 51,22 para três eixos, 51,53 para horizontal e 53,13 para vertical.
