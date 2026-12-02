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
- **Caminho PSA v2 / v0005 (padrão único)**: ativado por padrão
  (``use_v2=True``) ou explicitamente por ``psa_v2_dir`` / ``prep_config``.
  Lê o Catálogo PGA (padrão: ``config.RAW_EARTHQUAKES_PGA_PATH``) e o diretório
  da publicação PSA v2 (padrão explícito: ``config.DEFAULT_PSA_V2_DIR``, isto é,
  ``publicacoes_psa/v0005``), sem busca automática pela versão mais recente nem
  fallback para CSVs legados (``earthquakes_psa.csv`` e
  ``earthquakes_psa_earthquakeid.csv`` foram removidos). Exige os seis
  artefatos PSA v2 e confere hashes, esquema, tríades ``V``/``H1``/``H2``,
  máscara esparsa, vínculo por ``record_id`` e coerência de ``gcmt_mw`` por
  ``seismic_id``.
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
        load_experiment_context,
        save_experiment_context,
        trace_contributing_records,
    )
    from evaluation import load_pipelines, save_pipelines

    save_experiment_context(prepared, "artifacts/v0005_context")
    ctx = load_experiment_context("artifacts/v0005_context")
    df_new_labeled = assign_clusters_from_context(df_new_event, ctx, cluster_col="all")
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
  ``run_split=False`` ou valor nulo). O LOF atua apenas sobre ``train_df``, sem
  refazer o split nem alterar ``train_pre_lof_df`` ou ``test_df``.
- **Política de máscara e histórico pré-LOF**: os perfis espectrais usam apenas
  os ``record_id`` elegíveis de ``train_pre_lof_df`` na faixa nominal inclusiva
  de ``0,1`` a ``2,0`` s (380 pontos em ``v0005``, sem interpolação). Em cada
  estação e período, somente Registros com ``V``, ``H1`` e ``H2``
  simultaneamente válidos por ``psa_invalid_periods.csv`` e finitos contribuem
  com pesos iguais. A normalização individual por estação e o ``KMeans``
  (``n_init=10``, semente explícita, ``config.OPTIMAL_K_VALUES`` = ``4`` para
  as quatro representações) são ajustados somente no treino, gerando um mapa
  único ``station_key -> cluster_id`` aplicado a ``train_df`` e ``test_df``.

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
  ``psa_v2_experiment_context_v3``, ``context_hash``, publicação, ``gcmt_mw``,
  hashes dos 7 insumos, configuração sem ``test_event_count``, grade, política de
  histórico, split pré/pós-LOF com protocolo ``known_stations_mw_stratified_v3``
  e versão ``3.0``, ``magnitude_envelope``, ``invariants`` com
  ``test_mw_within_train_envelope``, estratos com limites e fechamento, alvo
  racional normalizado, semente, hierarquia, política de desempate, controles
  numéricos, seis objetivos, evidências de certificação e metadados por
  representação com ``K`` e semente), ``support_counts.csv`` e
  ``profile_<representacao>.csv``. ``load_experiment_context`` verifica
  integridade por ``context_hash`` e rejeita contextos anteriores
  (``psa_v2_experiment_context_v1`` e ``psa_v2_experiment_context_v2``),
  ``test_event_count`` ou metadados adulterados (inclusive quando
  ``context_hash`` é recalculado) com ``ValueError``, sem migração silenciosa.
  ``trace_contributing_records`` valida os hashes do ``PsaV2Bundle`` e rastreia
  ``record_id`` contribuintes apenas do treino pré-LOF.
  ``assign_clusters_from_context`` atribui rótulos a estações conhecidas sem
  exigir PSA e falha com ``ValueError`` para estação desconhecida.
  ``save_pipelines`` / ``load_pipelines`` (``evaluation.py``) vinculam modelos via
  ``.meta.json`` (esquema ``psa_v2_model_binding_v3`` com identidade,
  parâmetros do protocolo de split, ``magnitude_envelope_policy`` e
  ``train_pre_lof_mw_range``) e rejeitam artefatos de protocolos anteriores
  (``psa_v2_model_binding_v1`` e ``psa_v2_model_binding_v2``), vínculos
  incompatíveis ou produtos históricos sem vínculo (como os artefatos legados
  em ``paper_1_results_revised/``) com orientação explícita.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, overload

import pandas as pd

import config
from clustering import (
    add_clusters,
    calculate_psa_means,
    generate_clusters,
    split_psa_columns,
)
from data_loader import get_common_records, load_pga_data, load_psa_data
from preprocessing import (
    create_features,
    remove_outliers,
    split_train_test_by_earthquake,
)
from psa_v2 import (
    ExperimentContext,
    PreparedData,
    PsaV2Bundle,
    assign_clusters_from_context,
    build_experiment_context,
    build_model_binding,
    format_preparation_summary,
    load_experiment_context,
    prepare_v2_population,
    save_experiment_context,
    trace_contributing_records,
    validate_model_binding,
)

LEGACY_CLUSTER_MAPPING: dict[str, str] = {
    "clusters_spectral_coefs": "spectral_coefs",
    "clusters_spectral_means": "spectral_means",
    "clusters_spectral_horiz_means": "spectral_horiz_means",
    "clusters_spectral_vert_means": "spectral_vert_means",
}


def prepare_legacy_data(
    cluster_col: str | None = None,
    *,
    pga_path: str | None = None,
    psa_path: str | None = None,
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adaptador histórico mantido apenas para fixtures legadas explícitas.

    Carrega o catálogo PGA e uma matriz PSA wide legada informada via
    ``psa_path``, aplica engenharia de atributos, divide por ``earthquake_id``,
    remove outliers no treino com LOF e, quando ``cluster_col`` é informado
    (e diferente de ``'none'``), calcula os perfis espectrais e atribui clusters
    KMeans.

    Nenhum consumidor mantido utiliza este adaptador. Levanta ``ValueError``
    quando ``psa_path`` não é informado, pois os CSVs PSA legados foram
    removidos.
    """
    resolved_pga_path = pga_path or config.RAW_EARTHQUAKES_PGA_PATH
    if psa_path is None:
        raise ValueError(
            "Os CSVs PSA legados (earthquakes_psa.csv e "
            "earthquakes_psa_earthquakeid.csv) foram removidos; "
            "utilize o contrato PSA v2 (padrão: publicacoes_psa/v0005)."
        )
    resolved_psa_path = psa_path
    resolved_random_state = (
        config.RANDOM_STATE if random_state is None else random_state
    )

    print("Carregando e preparando os dados...")
    df_pga = load_pga_data(resolved_pga_path)
    df_psa = load_psa_data(resolved_psa_path)

    df_pga_common = get_common_records(df_pga, df_psa)
    df_pga_common = create_features(df_pga_common)

    df_train, df_test = split_train_test_by_earthquake(
        df_pga_common,
        test_size=0.2,
        random_state=resolved_random_state,
    )

    df_train_clean = remove_outliers(
        df_train,
        features=config.OUTLIER_FEATURES,
        n_neighbors=200,
    )

    if cluster_col and cluster_col != "none":
        print(f"Processando e adicionando a feature de cluster: {cluster_col}...")
        train_ids = df_train["earthquake_id"].unique()
        test_ids = df_test["earthquake_id"].unique()

        df_psa_train, df_psa_test = split_psa_columns(df_psa, train_ids, test_ids)

        train_means = calculate_psa_means(df_psa_train)
        test_means = calculate_psa_means(df_psa_test)

        mean_key = LEGACY_CLUSTER_MAPPING[cluster_col]
        k_val = config.OPTIMAL_K_VALUES.get(mean_key, 4)

        clusters_dict = generate_clusters(
            train_means[mean_key],
            test_means[mean_key],
            k=k_val,
            random_state=resolved_random_state,
        )
        df_train_clean, lost_train = add_clusters(
            df_train_clean, clusters_dict, cluster_col
        )
        df_test, lost_test = add_clusters(df_test, clusters_dict, cluster_col)

        if lost_train or lost_test:
            print(
                f"Aviso: {len(lost_train)} estações órfãs (sem cluster) no treino "
                f"e {len(lost_test)} no teste para {cluster_col}."
            )
            if lost_train:
                print(f"  - Órfãs no Treino (serão removidas): {lost_train}")
            if lost_test:
                print(f"  - Órfãs no Teste: {lost_test}")

        if lost_train:
            df_train_clean = df_train_clean.dropna(subset=[cluster_col])

    return df_train_clean, df_test


@overload
def prepare_data(
    cluster_col: str | None = None,
    *,
    pga_path: str | Path | None = None,
    psa_path: str | Path,
    random_state: int | None = None,
    use_v2: bool | None = False,
    psa_v2_dir: None = None,
    prep_config: None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]: ...


@overload
def prepare_data(
    cluster_col: str | None = None,
    *,
    pga_path: str | Path | None = None,
    psa_path: None = None,
    random_state: int | None = None,
    use_v2: bool | None = True,
    psa_v2_dir: str | Path | None = None,
    prep_config: dict[str, Any] | None = None,
) -> PreparedData: ...


def prepare_data(
    cluster_col: str | None = None,
    *,
    pga_path: str | Path | None = None,
    psa_path: str | Path | None = None,
    random_state: int | None = None,
    use_v2: bool | None = None,
    psa_v2_dir: str | Path | None = None,
    prep_config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame] | PreparedData:
    """Prepara os dados através da interface pública compartilhada.

    Executa por padrão o contrato PSA v2 (selecionando ``publicacoes_psa/v0005``
    explicitamente via ``config.DEFAULT_PSA_V2_DIR``, sem busca pela versão mais
    recente nem fallback legado) e retorna ``PreparedData`` com a amostra
    elegível, split por ``seismic_id`` em estações conhecidas, histórico
    pré-LOF, perfis espectrais e mapas ``station_key -> cluster_id``.

    Quando ``psa_path`` é fornecido explicitamente sem ``use_v2=True``, delega
    para ``prepare_legacy_data`` retornando ``(df_train_clean, df_test)``.
    Levanta ``ValueError`` se ``psa_path`` for combinado com ``use_v2=True`` ou
    se ``use_v2=False`` for informado sem ``psa_path``.
    """
    resolved_use_v2 = (
        use_v2
        if use_v2 is not None
        else (psa_path is None or psa_v2_dir is not None or prep_config is not None)
    )
    if resolved_use_v2:
        if psa_path is not None:
            raise ValueError(
                "Não informe 'psa_path' legado junto com o contrato PSA v2."
            )
        return prepare_v2_population(
            pga_path=pga_path,
            psa_v2_dir=psa_v2_dir,
            random_state=random_state,
            prep_config=prep_config,
            cluster_col=cluster_col,
        )

    return prepare_legacy_data(
        cluster_col=cluster_col,
        pga_path=str(pga_path) if pga_path is not None else None,
        psa_path=str(psa_path) if psa_path is not None else None,
        random_state=random_state,
    )
