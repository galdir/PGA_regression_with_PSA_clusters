# Backlog da revisão do manuscrito v12

Anotação de 28 de novembro de 2026 com as pendências identificadas na comparação entre o [manuscrito v12](<Manuscript - v12 - IEEE_LAT template.md>) e os dados, código, modelos e resultados atuais. A ordem sugerida é corrigir o experimento, regenerar os resultados e então atualizar o artigo.

## Pendências na ordem sugerida

- [ ] **Reconciliar o catálogo PGA na origem e integrar a regressão aos produtos versionados de PGA e PSA.** Concentrar a reconciliação no repositório `C:\github\pga_psa_preprocessing`: o CSV PGA consumido pela regressão é idêntico ao `earthquakes_pga_legado.csv`. Distinguir o mesmo arquivo importado com metadados conflitantes de arquivos distintos da mesma estação e Evento, como `CALE8509.191` e `CALE8509.192`, que a publicação PSA atual preserva separadamente. Reconciliar cada Registro de acelerograma com seu cabeçalho e sua Tabela PGA, preservando a escala da magnitude e a proveniência. No construtor PGA, revisar a comparação de horários conforme a precisão publicada, o inventário que inclui tabelas `.xls` como acelerogramas e a identidade do Evento, separando o Identificador sísmico do sufixo do Pacote do Evento. O teste dos dois eventos de 18/04/2002 publicou zero registros porque a comparação temporal exige igualdade entre segundos inteiros da tabela e frações de segundo dos cabeçalhos. Após essas correções, gerar o catálogo com auditoria e Rejeições e adaptar a regressão para vincular PGA e PSA por `record_id`, agrupar o split por `seismic_id` e construir os perfis por `station_key`. Consumir uma publicação PSA versionada respeitando os componentes `V/H1/H2` e a Máscara de períodos válidos, sem deduplicar apenas por estação–Evento. A amostra e suas contagens deverão ser recalculadas após a integração. Referências: [construtor do catálogo PGA](../../pga_psa_preprocessing/earthquakes_pga.py), [contrato de publicação PSA](../../pga_psa_preprocessing/README.md) e [carregamento da regressão](../data_loader.py).

- [ ] **Retomar o split por terremoto com cobertura de estações conhecidas.** A divisão atual deixa 12 estações exclusivamente no teste, afetando 13 das 341 observações de teste. Aproveitar a [especificação local existente](../.scratch/refatoracao-split-estacoes-conhecidas/spec.md), preservando a independência por terremoto e evitando excluir registros após o sorteio. As contagens do protótipo dessa especificação devem ser revistas após a reconciliação dos dados. Referência: [divisão atual](../preprocessing.py).

- [ ] **Construir os clusters de estação exclusivamente com PSA de treino.** O dicionário unificado de `generate_clusters` dá prioridade aos rótulos calculados com PSA de teste e os aplica também ao treino. Na representação horizontal, essa sobrescrita muda o cluster de 47 estações e afeta 440 registros de treino. Atribuir ao teste os clusters das estações conhecidos pelo treino, sem consultar os espectros dos eventos reservados. Referências: [clusterização](../clustering.py) e [orquestração](../main.py).

- [ ] **Isolar o pré-processamento na validação interna.** O tuning prepara LOF e clusters antes da validação cruzada. Reavaliar o ajuste dessas etapas dentro de cada divisão, definindo o tratamento de estações sem histórico na parcela de treino. Na DNN final, o pré-processador também é ajustado antes de separar treino e validação. Referências: [preparação do tuning](../run_tuning.py), [validação cruzada](../modeling.py) e [treinamento final](../main.py).

- [ ] **Revisar a avaliação da incerteza e do ganho dos clusters.** O intervalo atual é calculado a partir dos erros quadráticos agregados; não é um intervalo de previsão de cada PGA. Definir uma comparação pareada entre modelos que considere a dependência dos registros de um mesmo terremoto, distinguindo redução observada de evidência de significância estatística. Referência: [avaliação](../evaluation.py).

- [ ] **Corrigir as figuras e conferir seus cenários.** O gerador usa K=4 para todos os gráficos de agrupamentos, enquanto a configuração usa H/V=5, três eixos=4, horizontal=4 e vertical=3. A simulação aplica uma segunda exponencial à saída do `TransformedTargetRegressor`, produzindo valores da ordem de 10³⁰. Conferir também a mudança do cenário simulado e a data do estudo de caso: o código usa 19 de setembro de 2017, enquanto o manuscrito informa dia 12. Referências: [gerador de figuras](../generate_figures.py) e [configuração](../config.py).

- [ ] **Regenerar os resultados com rastreabilidade.** Depois das correções, repetir os experimentos e gerar tabelas, modelos e figuras consistentes entre si. Registrar dados utilizados, IDs do split, sementes, configuração, ambiente, quantidade efetiva de tentativas do tuning e hiperparâmetros usados. Explicitar se os modelos com clusters reutilizam os parâmetros base ou usam tuning específico; atualmente `USE_CLUSTER_SPECIFIC_TUNING = False`, coerente com os RF salvos. Os ganhos atuais não devem virar metas de aceite para a nova execução.

- [ ] **Delimitar as afirmações sobre solo e aplicação futura.** O ganho preditivo não demonstra, por si só, classificação geotécnica. Os dados incluem descrições em `soil_type`, mas o fluxo atual não valida os clusters contra uma referência geotécnica. Distinguir novos terremotos em estações conhecidas, estações nunca observadas e avaliação cronológica. A aplicação com sensores portáteis e eventos fracos permanece uma proposta sem experimento específico.

- [ ] **Atualizar métodos, tabelas, figuras, resumo e conclusões do manuscrito.** Rever contagens da base e das categorias de magnitude, divisão treino/teste, LOF apenas no treino, transformação de PGA em logaritmo, exclusão do azimute, valores e critério de K, fórmula H/V e hiperparâmetros efetivos. O código calcula razões entre médias espectrais, o que deve ser distinguido de uma média das razões por evento. Atualizar a descrição da DNN para o procedimento efetivamente executado, conferir os períodos espectrais e substituir as afirmações de ganho universal, superioridade dos três eixos e redução de 10%. Corrigir também a inconsistência da v12 que atribui a menor mediana ao método vertical, embora a própria tabela antiga indique três eixos.

- [ ] **Alinhar a documentação do repositório ao protocolo consolidado.** Revisar [README](../README.md), [especificação de modelagem](../especificacao_modelagem.md), [arquitetura do pipeline](../especificacao_arquitetura_pipeline.md) e [especificação das figuras](../especificacao_gerador_figuras.md), preservando uma explicação consistente com o código e a execução usada no artigo.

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
