"""Análise e diagnóstico de agrupamentos (seleção de K) sobre perfis de treino v0005.

Objetivo
--------
Avaliar agrupamentos ``KMeans`` (Elbow/Inércia e Silhouette Score) exclusivamente
sobre os perfis espectrais de estação construídos a partir dos Eventos de treino
pré-LOF no contrato PSA v2 (``publicacoes_psa/v0005`` por padrão), preservando os
valores configurados em ``config.OPTIMAL_K_VALUES`` sem atualização automática.

Pré-requisitos e entradas
-------------------------
- Catálogo PGA (padrão: ``config.RAW_EARTHQUAKES_PGA_PATH``) e diretório da
  publicação PSA v2 (padrão: ``config.DEFAULT_PSA_V2_DIR`` = ``publicacoes_psa/v0005``).
- Os dados são preparados exclusivamente via ``data_preparation.prepare_data(use_v2=True, cluster_col="all")``,
  seguindo o protocolo estratificado por ``gcmt_mw`` em estações conhecidas
  (``known_stations_mw_stratified_v3``, com ``seismic_id`` como identidade de
  Evento/grupo e cobertura dos extremos globais de ``gcmt_mw`` no treino
  pré-LOF em escopo de interpolação em magnitude; consulte o guia canônico em
  ``data_preparation.py``):
  - **Magnitude**: usa ``gcmt_mw`` como magnitude da análise, preservando
    ``magnitude`` e ``magnitude_type`` originais como metadados.
  - **Componentes**: utiliza os papéis ``V``, ``H1`` e ``H2`` vinculados via
    ``psa_series.csv`` (incluindo horizontais oblíquas, sem assumir orientação
    cardeal EW/NS).
  - **Períodos e suporte**: restringe os perfis à faixa analítica nominal
    ``[0.1, 2.0]`` s (380 pontos em ``v0005``), exigindo trios ``V``/``H1``/``H2``
    simultaneamente válidos pela máscara esparsa e finitos por estação e período.
  - **Perfis e ponderação**: constrói os perfis de treino pré-LOF em
    ``ln(H/V)`` (``spectral_coefs``) e resíduos de sítio ``δS2S`` via OLS contra
    ``V2_MODEL_NUM_FEATURES``, ponderados em ``sqrt(Delta ln T)`` sem
    ``MinMaxScaler`` e ajustados com ``KMeans`` (``n_init=50``).
  - **Independência do teste**: Eventos de teste nunca contribuem para os perfis,
    ponderação, clusterização ou diagnósticos de seleção de ``K``.

Como executar
-------------
.. code-block:: bash

    python run_cluster_analysis.py

Saída e efeitos observáveis
---------------------------
- Grava ``k_evaluation_<representacao>.png``,
  ``silhouette_visualizer_<representacao>.png`` e
  ``wpca_scree_<representacao>.png`` em ``config.RESULTS_DIR`` para os três
  perfis ativos (``spectral_coefs``, ``spectral_means`` e
  ``spectral_horiz_means``).
- Exibe no console o comparativo diagnóstico entre sugestões de ``K`` e os
  valores configurados em ``config.OPTIMAL_K_VALUES`` (que permanecem inalterados).

Limites das saídas históricas
-----------------------------
- Os arquivos ``k_evaluation_*.png`` e ``silhouette_visualizer_*.png`` já
  presentes em ``paper_1_results_revised/`` são saídas históricas do contrato
  legado e não devem ser interpretados como resultados da publicação ``v0005``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from yellowbrick.cluster import KElbowVisualizer, SilhouetteVisualizer

import config
from data_preparation import format_preparation_summary, prepare_data
from psa_v2 import V2_KMEANS_N_INIT, prepare_clustering_matrix

_REPRESENTATION_TITLES: dict[str, str] = {
    "spectral_coefs": "Log Spectral Ratio (H/V)",
    "spectral_means": "Three Axis Site Residuals (δS2S)",
    "spectral_horiz_means": "Horizontal Site Residuals (δS2S)",
}


def plot_cluster_metrics(
    df_train_mean: pd.DataFrame,
    title: str,
    output_path: str | Path,
    *,
    k_range: Iterable[int] = range(2, 9),
    random_state: int | None = None,
) -> tuple[int, int | None]:
    """Gera e salva o gráfico combinando o Método do Cotovelo e Silhouette Score."""
    resolved_seed = config.RANDOM_STATE if random_state is None else random_state
    ks = list(k_range)
    df_weighted_t = prepare_clustering_matrix(df_train_mean)

    inertias: list[float] = []
    silhouette_scores: list[float] = []
    best_k = -1
    best_score = -1.0

    for k in ks:
        kmeans = KMeans(
            n_clusters=k, random_state=resolved_seed, n_init=V2_KMEANS_N_INIT
        )
        labels = kmeans.fit_predict(df_weighted_t)
        inertias.append(float(kmeans.inertia_))

        score = float(silhouette_score(df_weighted_t, labels))
        silhouette_scores.append(score)
        if score > best_score:
            best_score = score
            best_k = k

    fig_dummy, ax_dummy = plt.subplots()
    km_elbow = KMeans(random_state=resolved_seed, n_init=V2_KMEANS_N_INIT)
    elbow_vis = KElbowVisualizer(
        km_elbow, k=(min(ks), max(ks) + 1), timings=False, ax=ax_dummy
    )
    elbow_vis.fit(df_weighted_t)
    elbow_k = elbow_vis.elbow_value_
    plt.close(fig_dummy)

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color = "tab:blue"
    ax1.set_xlabel("Number of Clusters (k)")
    ax1.set_ylabel("Inertia (Elbow)", color=color)
    ax1.plot(ks, inertias, marker="o", color=color)
    ax1.tick_params(axis="y", labelcolor=color)

    ax2 = ax1.twinx()
    color = "tab:orange"
    ax2.set_ylabel("Silhouette Score", color=color)
    ax2.plot(ks, silhouette_scores, marker="s", linestyle="--", color=color)
    ax2.tick_params(axis="y", labelcolor=color)

    plt.title(f"Cluster Evaluation (Train Profiles): {title}")
    fig.tight_layout()

    plt.savefig(output_path)
    plt.close()
    print(f"Gráfico salvo em: {output_path}")

    return best_k, int(elbow_k) if elbow_k is not None else None


def plot_silhouette_visualizers(
    df_train_mean: pd.DataFrame,
    title: str,
    output_path: str | Path,
    *,
    ks: Iterable[int] = (2, 3, 4, 5),
    random_state: int | None = None,
) -> None:
    """Gera o grid de SilhouetteVisualizer apenas sobre os perfis de treino."""
    resolved_seed = config.RANDOM_STATE if random_state is None else random_state
    k_list = list(ks)
    df_weighted_t = prepare_clustering_matrix(df_train_mean)

    n_cols = 2
    n_rows = max(1, (len(k_list) + 1) // 2)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10, 3.5 * n_rows))
    fig.suptitle(f"Silhouette Analysis (Train Profiles): {title}")

    axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]
    for idx, k in enumerate(k_list):
        km = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=V2_KMEANS_N_INIT,
            max_iter=300,
            random_state=resolved_seed,
        )
        visualizer = SilhouetteVisualizer(km, colors="yellowbrick", ax=axes_flat[idx])
        visualizer.fit(df_weighted_t)
        visualizer.finalize()

    for extra_idx in range(len(k_list), len(axes_flat)):
        axes_flat[extra_idx].axis("off")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Gráfico SilhouetteVisualizer salvo em: {output_path}")


def plot_wpca_scree(
    df_train_mean: pd.DataFrame,
    title: str,
    output_path: str | Path,
    *,
    k_configured: int,
    max_components: int = 15,
) -> list[float]:
    """Gera e salva o scree plot do wPCA sobre os perfis de treino ponderados.

    Ajusta ``PCA(svd_solver="full")`` com ``min(max_components, n_stations, n_periods)``
    componentes sobre a matriz ponderada em ``sqrt(Delta ln T)``, plota a
    variância individual e acumulada em porcentagem (0–100%) destacando o limiar
    de 90% e ``n_components = k_configured``, e grava o PNG em ``output_path``.

    Retorno
    -------
    list[float]
        Razões de variância explicada (``0..1``) dos componentes avaliados.

    Exceções
    --------
    ValueError
        Levantada quando ``n_components < 1``.
    """
    df_weighted_t = prepare_clustering_matrix(df_train_mean)
    n_stations, n_periods = df_weighted_t.shape
    n_components = min(int(max_components), int(n_stations), int(n_periods))
    if n_components < 1:
        raise ValueError(
            "Matriz de perfis insuficiente para calcular componentes principais do wPCA."
        )

    pca = PCA(n_components=n_components, svd_solver="full")
    pca.fit(df_weighted_t)
    explained = [float(val) for val in pca.explained_variance_ratio_]
    explained_pct = np.asarray(explained, dtype=float) * 100.0
    cumulative_pct = np.cumsum(explained_pct)
    components = np.arange(1, n_components + 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(
        components,
        explained_pct,
        alpha=0.7,
        color="tab:blue",
        label="Individual Explained Variance (%)",
    )
    ax.plot(
        components,
        cumulative_pct,
        marker="o",
        color="tab:orange",
        linewidth=2,
        label="Cumulative Explained Variance (%)",
    )
    ax.axhline(
        90.0,
        color="tab:red",
        linestyle="--",
        linewidth=1.5,
        label="90% Variance Threshold",
    )
    if 1 <= k_configured <= n_components:
        ax.axvline(
            k_configured,
            color="tab:green",
            linestyle=":",
            linewidth=2,
            label=f"n_components = K ({k_configured})",
        )

    ax.set_xticks(components)
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance (%)")
    ax.set_ylim(0.0, 105.0)
    ax.set_title(f"wPCA Scree Plot (Train Profiles): {title}")
    ax.legend(loc="best")
    fig.tight_layout()

    plt.savefig(output_path)
    plt.close()
    print(f"Gráfico wPCA Scree salvo em: {output_path}")
    return explained


def run_cluster_analysis_flow(
    *,
    pga_path: str | Path | None = None,
    psa_v2_dir: str | Path | None = None,
    prep_config: dict[str, Any] | None = None,
    results_dir: str | Path | None = None,
    random_state: int | None = None,
    k_range: Iterable[int] = range(2, 9),
    silhouette_ks: Iterable[int] = (2, 3, 4, 5),
    metrics_plot_fn: Callable[..., tuple[int, int | None]] | None = None,
    silhouette_plot_fn: Callable[..., None] | None = None,
    scree_plot_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Executa diagnósticos de agrupamento e seleção de K sobre ``prepare_data(use_v2=True)``.

    Usa apenas os perfis de treino pré-LOF (``prepared.profiles``) e preserva
    ``config.OPTIMAL_K_VALUES`` sem atualização automática.

    Parâmetros
    ----------
    pga_path, psa_v2_dir, prep_config, random_state:
        Sobrescritas opcionais encaminhadas para ``prepare_data(use_v2=True)``.
    results_dir:
        Diretório onde os gráficos ``k_evaluation_*.png`` e
        ``silhouette_visualizer_*.png`` serão gravados.
    k_range:
        Intervalo de valores de ``K`` avaliados em ``plot_cluster_metrics``.
    silhouette_ks:
        Valores de ``K`` exibidos no grid de ``SilhouetteVisualizer``.
    metrics_plot_fn, silhouette_plot_fn, scree_plot_fn:
        Callbacks substitutos opcionais para testes de integração.

    Retorno
    -------
    dict[str, Any]
        Dicionário com chaves ``prepared``, ``optimal_silhouette_ks``,
        ``optimal_elbow_ks``, ``configured_k_values`` e
        ``wpca_explained_variance``.

    Exceções
    --------
    ValueError, FileNotFoundError, RuntimeError
        Levantadas quando a preparação falha ou não retorna perfis e suportes.
    """
    resolved_random_state = (
        config.RANDOM_STATE if random_state is None else random_state
    )
    resolved_results_dir = Path(results_dir or config.RESULTS_DIR)
    resolved_results_dir.mkdir(parents=True, exist_ok=True)

    print("Preparando dados no contrato PSA v2 / v0005...")
    prepared = prepare_data(
        cluster_col="all",
        pga_path=pga_path,
        psa_v2_dir=psa_v2_dir,
        random_state=resolved_random_state,
        use_v2=True,
        prep_config=prep_config,
    )
    if prepared.profiles is None or prepared.support_counts is None:
        raise ValueError(
            "prepare_data(use_v2=True, cluster_col='all') não retornou perfis e suportes."
        )
    print(format_preparation_summary(prepared))

    plot_metrics = metrics_plot_fn or plot_cluster_metrics
    plot_silhouette = silhouette_plot_fn or plot_silhouette_visualizers
    plot_scree = scree_plot_fn or plot_wpca_scree

    print("Analisando métricas apenas sobre perfis espectrais de treino...")
    optimal_sil_ks: dict[str, int] = {}
    optimal_elbow_ks: dict[str, int | None] = {}
    configured_k_values = dict(config.OPTIMAL_K_VALUES)
    diag_k_values = prepared.diagnostics.get("clustering", {}).get("k_values", {})

    for rep_key, title in _REPRESENTATION_TITLES.items():
        df_profile = prepared.profiles[rep_key]
        metrics_out = resolved_results_dir / f"k_evaluation_{rep_key}.png"
        sil_out = resolved_results_dir / f"silhouette_visualizer_{rep_key}.png"
        scree_out = resolved_results_dir / f"wpca_scree_{rep_key}.png"

        best_sil_k, elbow_k = plot_metrics(
            df_profile,
            title,
            str(metrics_out),
            k_range=k_range,
            random_state=resolved_random_state,
        )
        optimal_sil_ks[rep_key] = best_sil_k
        optimal_elbow_ks[rep_key] = elbow_k

        plot_silhouette(
            df_profile,
            title,
            str(sil_out),
            ks=silhouette_ks,
            random_state=resolved_random_state,
        )

        k_val = int(diag_k_values.get(rep_key, configured_k_values.get(rep_key, 4)))
        plot_scree(
            df_profile,
            title,
            str(scree_out),
            k_configured=k_val,
        )

    print("\n" + "=" * 55)
    print("RESUMO DOS MELHORES Ks (Silhouette vs Elbow | Apenas Treino)")
    print("=" * 55)
    for rep_key, title in _REPRESENTATION_TITLES.items():
        print(f" -> {title} ({rep_key}):")
        print(f"      Maior Silhouette Score : K = {optimal_sil_ks[rep_key]}")
        print(f"      Método do Cotovelo     : K = {optimal_elbow_ks[rep_key]}")
        print(f"      K configurado (mantido): K = {configured_k_values.get(rep_key)}")

    most_common_sil = Counter(optimal_sil_ks.values()).most_common(1)[0][0]
    elbow_non_null = [v for v in optimal_elbow_ks.values() if v is not None]
    most_common_elbow = (
        Counter(elbow_non_null).most_common(1)[0][0] if elbow_non_null else None
    )

    print(f"\nSugestão diagnóstica de K (Moda Silhouette): K = {most_common_sil}")
    print(f"Sugestão diagnóstica de K (Moda Cotovelo)  : K = {most_common_elbow}\n")

    wpca_explained_variance = {
        rep: [float(v) for v in vals]
        for rep, vals in (prepared.wpca_explained_variance or {}).items()
    }

    return {
        "prepared": prepared,
        "optimal_silhouette_ks": optimal_sil_ks,
        "optimal_elbow_ks": optimal_elbow_ks,
        "configured_k_values": configured_k_values,
        "wpca_explained_variance": wpca_explained_variance,
    }


def main() -> None:
    """Ponto de entrada CLI da análise de agrupamentos."""
    run_cluster_analysis_flow()


if __name__ == "__main__":
    main()
