"""Interface pública compartilhada para preparação de dados de regressão de PGA.

Objetivo
--------
Fornecer o ponto de entrada único ``prepare_data`` para carregar os insumos,
aplicar engenharia de atributos, dividir eventos entre treino e teste, remover
outliers no treino e atribuir clusters espectrais sem depender dos módulos de
modelagem, tuning ou execução em linha de comando.

Pré-requisitos e entradas
-------------------------
- Dependências do ambiente instaladas (``pandas``, ``numpy``, ``scikit-learn``).
- No estado atual de transição, o adaptador legado lê o catálogo PGA em CSV
  (``config.RAW_EARTHQUAKES_PGA_PATH`` por padrão) e a matriz PSA wide legada
  (``config.RAW_EARTHQUAKES_PSA_PATH`` por padrão), ou caminhos explícitos
  informados via ``pga_path`` e ``psa_path``.
- ``random_state`` controla a semente do split e do KMeans (padrão:
  ``config.RANDOM_STATE``).
- Os arquivos de entrada são apenas lidos e permanecem intactos.

Exemplo mínimo
--------------
.. code-block:: python

    from data_preparation import prepare_data

    df_train, df_test = prepare_data(cluster_col="clusters_spectral_means")

Saída e efeitos observáveis
---------------------------
Retorna a tupla ``(df_train_clean, df_test)`` com as features criadas,
exclusão de outliers apenas no treino (LOF) e, quando ``cluster_col`` é
informado (diferente de ``None`` ou ``'none'``), a coluna de cluster atribuída
por ``station_key``.

Política de transição e falhas
------------------------------
- ``prepare_legacy_data`` é um **adaptador transitório** que mantém o contrato
  usado pelos consumidores atuais durante a migração para a publicação PSA
  v0005.
- A coexistência entre o caminho legado e o futuro caminho v0005 é explícita:
  não há detecção automática de formato nem fallback silencioso.
- Passar uma ``cluster_col`` fora de ``LEGACY_CLUSTER_MAPPING`` levanta
  ``KeyError``.
"""

from __future__ import annotations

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


def prepare_data(
    cluster_col: str | None = None,
    *,
    pga_path: str | None = None,
    psa_path: str | None = None,
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepara os conjuntos de treino e teste através da interface pública compartilhada.

    Nesta etapa de isolamento, delega explicitamente ao adaptador transitório
    ``prepare_legacy_data``, sem detecção automática de formato nem fallback.
    """
    return prepare_legacy_data(
        cluster_col=cluster_col,
        pga_path=pga_path,
        psa_path=psa_path,
        random_state=random_state,
    )
