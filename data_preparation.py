"""Interface pública compartilhada para preparação de dados de regressão de PGA.

Objetivo
--------
Fornecer o ponto de entrada único ``prepare_data`` para carregar os insumos,
validar contratos, aplicar engenharia de atributos e formar a amostra elegível
sem depender dos módulos de modelagem, tuning ou execução em linha de comando.

Pré-requisitos e entradas
-------------------------
- Dependências do ambiente instaladas (``pandas``, ``numpy``, ``scikit-learn``,
  ``scipy`` com solver MILP HiGHS em ``scipy.optimize.milp``).
- **Caminho PSA v2 / v0005 (contrato único)**: executado exclusivamente
  (``use_v2=True`` por padrão; ``use_v2=False`` e ``psa_path`` foram removidos
  e levantam ``ValueError``). Lê o Catálogo PGA (padrão:
  ``config.RAW_EARTHQUAKES_PGA_PATH``) e o diretório da publicação PSA v2
  (padrão explícito: ``config.DEFAULT_PSA_V2_DIR``, isto é,
  ``publicacoes_psa/v0005``), sem busca automática pela versão mais recente nem
  fallback para CSVs legados. Exige os seis artefatos PSA v2, as cinco features
  GMPE (``gcmt_mw``, ``log_hypocentral_distance``,
  ``calculated_hypocentral_distance``, ``log_depth`` e ``source_off_shore``)
  com positividade de ``depth`` e ``calculated_hypocentral_distance``, e
  confere hashes, esquema, tríades ``V``/``H1``/``H2``, máscara esparsa,
  vínculo por ``record_id`` e coerência de ``gcmt_mw`` por ``seismic_id``.
- Os arquivos de entrada são apenas lidos e permanecem intactos.

Exemplos mínimos
----------------
Caminho PSA v2 (v0005 por padrão, retorna ``PreparedData`` sem exigir clusters):

.. code-block:: python

    from data_preparation import prepare_data

    prepared = prepare_data(use_v2=True, cluster_col="all")
    df_eligible = prepared.eligible_df
    df_train_pre_lof = prepared.train_pre_lof_df
    df_train = prepared.train_df
    df_test = prepared.test_df
    split_info = prepared.split_info
    cluster_maps = prepared.cluster_maps
    counts = prepared.diagnostics["counts"]

Persistência, recarga e aplicação em novo Evento sem PSA:

.. code-block:: python

    from data_preparation import (
        assign_clusters_from_context,
        assign_site_encodings_from_context,
        load_experiment_context,
        save_experiment_context,
        trace_contributing_records,
    )
    from evaluation import load_pipelines, save_pipelines

    save_experiment_context(prepared, "artifacts/v0005_context")
    ctx = load_experiment_context("artifacts/v0005_context")
    df_new_labeled = assign_site_encodings_from_context(df_new_event, ctx, variants="all")
    contribs = trace_contributing_records(ctx, prepared.psa_bundle)

    # Vínculo com modelos treinados:
    save_pipelines(trained_pipelines, "artifacts/pipelines", experiment_context=ctx)
    loaded = load_pipelines("artifacts/pipelines", experiment_context=ctx, require_binding=True)

Saída e efeitos observáveis
---------------------------
- Retorna ``PreparedData`` com ``eligible_df`` (usando
  ``gcmt_mw`` como magnitude da análise e preservando ``magnitude`` e
  ``magnitude_type`` originais), ``catalog_df``, ``psa_bundle``,
  ``exclusions_df`` (um registro por ``record_id`` excluído, sem duplicar
  contagem por múltiplos motivos), ``diagnostics`` (versão, hashes dos 7
  insumos, contagens e resumo do split) e, por padrão (``run_split=True``),
  ``train_pre_lof_df``, ``train_df``, ``test_df`` e ``split_info``. Quando
  ``cluster_col`` (coluna de ``config.CLUSTER_COLUMNS`` ou ``"all"``) ou
  ``prep_config={"run_clusters": True}`` é solicitado, expõe também
  ``profiles``, ``support_counts``, ``cluster_maps`` e
  ``diagnostics["clustering"]``.
- O split (protocolo ``known_stations_mw_stratified_v3``, versão ``3.0``) agrupa
  Eventos indivisíveis por ``seismic_id`` e estratifica a população elegível
  pré-LOF pela Magnitude da análise (``gcmt_mw``) em quatro Estratos fixos:
  ``<= 6,08``, ``(6,08, 6,5]``, ``(6,5, 7,2]`` e ``> 7,2``. Exige ao menos um
  Evento por estrato em cada partição, estações do teste contidas nas estações
  do treino pré-LOF e **cobertura dos extremos globais de ``gcmt_mw`` no
  treino pré-LOF** (ao menos um Evento com ``M_min`` e ao menos um Evento com
  ``M_max`` em ``train_pre_lof_df``, registrados em
  ``split_info["magnitude_envelope"]`` e verificados por
  ``split_info["invariants"]["test_mw_within_train_envelope"]``). Minimiza em
  ordem lexicográfica seis critérios de desvio absoluto para
  ``target_test_ratio`` (racional decimal canônico, padrão ``0,2`` = ``1/5``):
  maior desvio, soma dos desvios e desvio total de Registros por/entre
  estratos, seguidos dos três equivalentes para Eventos, com certificação por
  granularidade inteira exata. O desempate ordena ``seismic_id``
  lexicograficamente, permuta com ``numpy.random.PCG64(random_state)`` (padrão
  ``42``) e prefere treino quando todos os seis ótimos são preservados. A
  quantidade de Eventos de teste decorre da otimização; informar
  ``test_event_count`` na configuração v2 levanta ``ValueError`` (inclusive com
  ``run_split=False`` ou valor nulo). Por padrão, a remoção de outliers com LOF
  vem desativada (``config.USE_LOF_OUTLIER_REMOVAL = False``, ADR 0007), de modo
  que ``train_df`` preserva todos os Registros de ``train_pre_lof_df``; quando
  ativado explicitamente via ``config.USE_LOF_OUTLIER_REMOVAL = True`` ou
  ``prep_config={"use_lof": True}`` (booleano estrito), o LOF atua apenas sobre
  ``train_df``, sem refazer o split nem alterar ``train_pre_lof_df`` ou
  ``test_df``.
- **Política de máscara e histórico pré-LOF**: os perfis espectrais usam apenas
  os ``record_id`` elegíveis de ``train_pre_lof_df`` na faixa nominal inclusiva
  de ``0,1`` a ``2,0`` s (380 pontos em ``v0005``, sem interpolação). Em cada
  estação e período, somente Registros com ``V``, ``H1`` e ``H2``
  simultaneamente válidos por ``psa_invalid_periods.csv`` e finitos contribuem:
  ``spectral_coefs`` calcula a média por estação de ``ln(sqrt(H1*H2)/V)`` e
  ``spectral_means``/``spectral_horiz_means``/``spectral_vert_means`` calculam
  médias por estação de Resíduos espectrais de sítio (``δS2S`` via OLS contra
  ``V2_MODEL_NUM_FEATURES``). A ponderação em ``sqrt(Delta ln T)`` (sem
  ``MinMaxScaler``) e o ``KMeans`` (``n_init=50``, semente explícita,
  ``config.OPTIMAL_K_VALUES`` = ``4`` para as quatro representações) são
  ajustados somente no treino, gerando um mapa único ``station_key -> cluster_id``
  aplicado a ``train_df`` e ``test_df``.

Política de contrato, limites e falhas
--------------------------------------
- Todos os consumidores mantidos (``main.py``, ``run_tuning.py``,
  ``generate_figures.py``, ``run_cluster_analysis.py``, ``test_determinism.py``
  e ``main.ipynb``) utilizam exclusivamente o contrato ``v0005``. Os dois CSVs
  PSA legados foram removidos e não há fallback silencioso.
- **Limite metodológico do split e dos clusters**: a divisão avalia novos
  Eventos em estações conhecidas (com histórico no treino) dentro da faixa de
  ``gcmt_mw`` observada no treino pré-LOF (**escopo de interpolação em
  magnitude**: não avalia extrapolação fora dessa faixa) por meio de uma
  **única partição** estratificada; não demonstra generalização para estações
  nunca observadas, **não demonstra estabilidade entre diferentes splits** e não
  altera a validação interna por fold de tuning nem o pré-processamento da DNN.
  As contagens do snapshot ``v0005`` (por exemplo, 1.647 Registros elegíveis em
  72 Eventos e 149 estações, com 330 Registros de teste e 1.317 de treino
  pré-LOF) são **exemplos verificáveis** desse acervo, não invariantes de
  publicações futuras; redução de RMSE ou ganho dos clusters não são critérios
  de aceite desta preparação.
- No caminho v2, ausência de artefatos, divergência de hash, identidade vazia ou
  duplicada, inconsistência entre ``NaN`` e ``psa_invalid_periods.csv``,
  conflito de identidade ou mistura/contradição de ``gcmt_mw`` no mesmo
  ``seismic_id``, amostra elegível vazia, parâmetros inválidos ou entrada
  inviável para o split (incluindo conflito entre cobertura de extremos de
  ``gcmt_mw``, estações conhecidas e estratos completos) levantam
  ``FileNotFoundError`` ou ``ValueError`` sem relaxar cobertura nem reduzir
  Eventos de teste.
- Indisponibilidade de ``scipy.optimize.milp``, falha operacional do solver ou
  ausência de comprovação do ótimo global levantam ``RuntimeError``.
- **Persistência, rastreabilidade e vínculo de modelos**:
  ``save_experiment_context`` grava ``experiment_context.json`` (esquema
  ``psa_v2_experiment_context_v7``, ``context_hash``, publicação, ``gcmt_mw``,
  ``model_num_features``, ``outlier_features``, ``site_encoding_policy``,
  bloco ``site_encodings`` com ``site_encoding_specs``, ``reported_soil_policy``,
  mapas das três
  codificações e ``wpca_explained_variance``, hashes dos 7 insumos, configuração
  sem ``test_event_count``, grade, política de histórico, split pré/pós-LOF com
  protocolo ``known_stations_mw_stratified_v3`` e versão ``3.0``,
  ``magnitude_envelope``, ``invariants`` com ``test_mw_within_train_envelope``,
  estratos com limites e fechamento, alvo racional normalizado, semente,
  hierarquia, política de desempate, controles numéricos, seis objetivos,
  evidências de certificação e metadados por representação ativa com
  ``profile_method``, ``K`` e semente), ``support_counts.csv`` e
  ``profile_<representacao>.csv`` apenas para os três perfis ativos.
  ``load_experiment_context`` verifica integridade por ``context_hash`` e
  rejeita contextos anteriores (``psa_v2_experiment_context_v1`` a ``v6``),
  ``test_event_count``, ``spectral_vert_means`` ou metadados adulterados
  (inclusive ``model_num_features`` / ``outlier_features`` /
  ``site_encoding_policy`` / ``site_encodings`` mesmo quando ``context_hash``
  é recalculado) com ``ValueError``, sem migração silenciosa.
  ``trace_contributing_records`` valida os hashes do ``PsaV2Bundle`` e rastreia
  ``record_id`` contribuintes apenas do treino pré-LOF.
  ``assign_site_encodings_from_context`` (e ``assign_clusters_from_context`` para
  ``hard_kmeans``) atribui codificações a estações conhecidas sem exigir PSA e
  falha com ``ValueError`` para estação desconhecida ou variante inexistente.
  ``save_pipelines`` / ``load_pipelines`` (``evaluation.py``) vinculam modelos via
  ``.meta.json`` (esquema ``psa_v2_model_binding_v7`` com identidade,
  ``model_num_features``, ``site_encoding_policy``, ``variant_id``,
  ``variant_binding``, parâmetros do protocolo de split,
  ``magnitude_envelope_policy`` e ``train_pre_lof_mw_range``) e rejeitam
  artefatos de protocolos anteriores (``psa_v2_model_binding_v1`` a ``v6``),
  vínculos incompatíveis ou produtos históricos sem vínculo (como os artefatos
  legados em ``paper_1_results_revised/``) com orientação explícita.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from psa_v2 import (
    ExperimentContext,
    PreparedData,
    PsaV2Bundle,
    SiteEncodingSpec,
    assign_clusters_from_context,
    assign_site_encodings_from_context,
    build_experiment_context,
    build_model_binding,
    build_site_encoding_policy,
    build_site_encoding_spec,
    format_preparation_summary,
    load_experiment_context,
    prepare_v2_population,
    save_experiment_context,
    trace_contributing_records,
    validate_model_binding,
)


def prepare_data(
    cluster_col: str | None = None,
    *,
    pga_path: str | Path | None = None,
    psa_path: str | Path | None = None,
    random_state: int | None = None,
    use_v2: bool | None = True,
    psa_v2_dir: str | Path | None = None,
    prep_config: dict[str, Any] | None = None,
) -> PreparedData:
    """Prepara os dados através da interface pública compartilhada.

    Executa exclusivamente o contrato PSA v2 (selecionando
    ``publicacoes_psa/v0005`` explicitamente via ``config.DEFAULT_PSA_V2_DIR``,
    sem busca pela versão mais recente nem fallback legado) e retorna
    ``PreparedData`` com a amostra elegível, split por ``seismic_id`` em
    estações conhecidas, histórico pré-LOF, perfis espectrais e mapas
    ``station_key -> cluster_id``.

    Aceita ``prep_config["use_lof"]`` (booleano estrito; padrão herdado de
    ``config.USE_LOF_OUTLIER_REMOVAL = False``, ADR 0007) para controlar a
    remoção de outliers com LOF sobre ``train_df``.
    Levanta ``ValueError`` se ``use_v2=False``, se ``psa_path`` for informado
    ou se ``use_lof`` não for booleano estrito.
    """
    if use_v2 is False:
        raise ValueError(
            "O caminho legado use_v2=False foi removido; utilize exclusivamente "
            "o contrato PSA v2 (padrão: publicacoes_psa/v0005)."
        )
    if psa_path is not None:
        raise ValueError(
            "O parâmetro legado 'psa_path' foi removido; utilize exclusivamente "
            "o contrato PSA v2 (padrão: publicacoes_psa/v0005)."
        )
    return prepare_v2_population(
        pga_path=pga_path,
        psa_v2_dir=psa_v2_dir,
        random_state=random_state,
        prep_config=prep_config,
        cluster_col=cluster_col,
    )
