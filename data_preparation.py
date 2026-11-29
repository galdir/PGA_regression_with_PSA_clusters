"""Interface pública compartilhada para preparação de dados de regressão de PGA.

Objetivo
--------
Fornecer o ponto de entrada único ``prepare_data`` para carregar os insumos,
validar contratos, aplicar engenharia de atributos e formar a amostra elegível
sem depender dos módulos de modelagem, tuning ou execução em linha de comando.

Pré-requisitos e entradas
-------------------------
- Dependências do ambiente instaladas (``pandas``, ``numpy``, ``scikit-learn``).
- **Caminho PSA v2 / v0005 (recomendado)**: ativado explicitamente por
  ``use_v2=True``, ``psa_v2_dir`` ou ``prep_config``. Lê o Catálogo PGA
  (padrão: ``config.RAW_EARTHQUAKES_PGA_PATH``) e o diretório da publicação PSA
  v2 (padrão explícito: ``config.DEFAULT_PSA_V2_DIR``, isto é,
  ``publicacoes_psa/v0005``), sem busca automática pela versão mais recente nem
  fallback para o CSV legado. Exige os seis artefatos PSA v2 e confere hashes,
  esquema, tríades ``V``/``H1``/``H2``, máscara esparsa, vínculo por
  ``record_id`` e coerência de ``gcmt_mw`` por ``seismic_id``.
- **Adaptador legado transitório** (``prepare_legacy_data``): usado apenas
  enquanto consumidores antigos não migrados chamam ``prepare_data`` sem
  parâmetros v2.
- Os arquivos de entrada são apenas lidos e permanecem intactos.

Exemplos mínimos
----------------
Caminho PSA v2 (v0005 por padrão, retorna ``PreparedData`` sem exigir clusters):

.. code-block:: python

    from data_preparation import prepare_data

    prepared = prepare_data(use_v2=True)
    df_eligible = prepared.eligible_df
    df_exclusions = prepared.exclusions_df
    counts = prepared.diagnostics["counts"]

Adaptador legado transitório (consumidores ainda em migração):

.. code-block:: python

    from data_preparation import prepare_data

    df_train, df_test = prepare_data(cluster_col="clusters_spectral_means")

Saída e efeitos observáveis
---------------------------
- No caminho v2, retorna ``PreparedData`` com ``eligible_df`` (usando
  ``gcmt_mw`` como magnitude da análise e preservando ``magnitude`` e
  ``magnitude_type`` originais), ``catalog_df``, ``psa_bundle``,
  ``exclusions_df`` (um registro por ``record_id`` excluído, sem duplicar
  contagem por múltiplos motivos) e ``diagnostics`` (versão, hashes dos 7
  insumos e contagens de catálogo, ``gcmt_mw``, elegíveis e exclusões).
- No adaptador legado, retorna ``(df_train_clean, df_test)``.

Política de transição e falhas
------------------------------
- A coexistência entre o adaptador legado e o contrato v0005 é explícita:
  não há detecção automática de formato nem fallback silencioso.
- No caminho v2, ausência de artefatos, divergência de hash, identidade vazia ou
  duplicada, inconsistência entre ``NaN`` e ``psa_invalid_periods.csv``,
  conflito de identidade ou mistura/contradição de ``gcmt_mw`` no mesmo
  ``seismic_id``, ou amostra elegível vazia levantam ``FileNotFoundError`` ou
  ``ValueError`` com diagnóstico explícito.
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
from psa_v2 import PreparedData, PsaV2Bundle, prepare_v2_population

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
    """Adaptador transitório que preserva o contrato legado de preparação.

    Carrega o catálogo PGA e a matriz PSA wide legada, aplica engenharia de
    atributos, divide por ``earthquake_id``, remove outliers no treino com LOF
    e, quando ``cluster_col`` é informado (e diferente de ``'none'``), calcula
    os perfis espectrais e atribui clusters KMeans.

    Este adaptador é transitório e existe apenas para manter compatibilidade com
    os consumidores atuais durante a migração para o contrato v0005.
    """
    resolved_pga_path = pga_path or config.RAW_EARTHQUAKES_PGA_PATH
    resolved_psa_path = psa_path or config.RAW_EARTHQUAKES_PSA_PATH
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
    psa_path: str | Path | None = None,
    random_state: int | None = None,
    use_v2: bool = False,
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
    use_v2: bool = True,
    psa_v2_dir: str | Path | None = None,
    prep_config: dict[str, Any] | None = None,
) -> PreparedData: ...


def prepare_data(
    cluster_col: str | None = None,
    *,
    pga_path: str | Path | None = None,
    psa_path: str | Path | None = None,
    random_state: int | None = None,
    use_v2: bool = False,
    psa_v2_dir: str | Path | None = None,
    prep_config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame] | PreparedData:
    """Prepara os dados através da interface pública compartilhada.

    Quando ``use_v2=True``, ``psa_v2_dir`` ou ``prep_config`` é informado,
    executa explicitamente o contrato PSA v2 (selecionando ``publicacoes_psa/v0005``
    por padrão, sem busca pela versão mais recente nem fallback legado) e retorna
    ``PreparedData`` com a amostra elegível e diagnósticos pré-split.

    Caso contrário, delega explicitamente ao adaptador transitório
    ``prepare_legacy_data`` para manter compatibilidade com os consumidores ainda
    em migração.
    """
    if use_v2 or psa_v2_dir is not None or prep_config is not None:
        if psa_path is not None:
            raise ValueError(
                "Não informe 'psa_path' legado junto com o contrato PSA v2."
            )
        if cluster_col is not None or random_state is not None:
            raise ValueError(
                "Nesta etapa pré-split do contrato PSA v2, 'cluster_col' e "
                "'random_state' não são aceitos."
            )
        return prepare_v2_population(
            pga_path=pga_path,
            psa_v2_dir=psa_v2_dir,
            prep_config=prep_config,
        )

    return prepare_legacy_data(
        cluster_col=cluster_col,
        pga_path=str(pga_path) if pga_path is not None else None,
        psa_path=str(psa_path) if psa_path is not None else None,
        random_state=random_state,
    )
