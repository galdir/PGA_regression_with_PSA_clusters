"""Geração de figuras exploratórias, espectrais, de clusterização e regressão (v0005).

Objetivo
--------
Gerar as 14 figuras de análise do projeto consumindo exclusivamente a preparação
compartilhada ``data_preparation.prepare_data(use_v2=True, cluster_col="all")``
e os vínculos explícitos do contrato PSA v2 (``publicacoes_psa/v0005`` por padrão),
seguindo o protocolo estratificado por ``gcmt_mw`` em estações conhecidas
(``known_stations_mw_stratified_v3``, com ``seismic_id`` como identidade de
Evento/grupo, cobertura dos extremos globais de ``gcmt_mw`` no treino pré-LOF
em escopo de interpolação em magnitude; consulte o guia canônico em
``data_preparation.py``), sem depender do contrato PSA legado nem recalcular
clusters com PSA de teste.

Pré-requisitos e entradas
-------------------------
- Catálogo PGA (padrão: ``config.RAW_EARTHQUAKES_PGA_PATH``) e diretório da
  publicação PSA v2 (padrão: ``config.DEFAULT_PSA_V2_DIR`` = ``publicacoes_psa/v0005``).
- Shapefiles do México (``ne_110m_admin_0_countries.shp`` / ``.shx``) para os
  mapas geográficos.
- Pipelines treinados vinculados ao ``ExperimentContext``
  (``psa_v2_experiment_context_v6`` e ``psa_v2_model_binding_v6`` via
  ``.meta.json``) em ``config.TRAINED_PIPELINES_DIR`` para as figuras de
  regressão e simulação (Figuras 11, 12 e 14).
- **Magnitude e coordenadas**: usa ``gcmt_mw`` como magnitude da análise (com
  rótulos indicando ``Mw GCMT``) e distingue coordenadas epicentrais do catálogo
  (``latitude``, ``longitude``) das coordenadas da estação
  (``station_latitude``, ``station_longitude``).
- **Componentes e períodos**: seleciona Séries PSA pelos vínculos explícitos
  ``record_id`` → ``series_id`` e papéis ``V``, ``H1`` e ``H2`` (incluindo
  horizontais oblíquas), aplicando ``psa_invalid_periods.csv`` na faixa
  analítica nominal ``[0.1, 2.0]`` s (380 pontos em ``v0005``).
- **Perfis e espectros descritivos**: visualizações de perfis e clusters usam
  somente os perfis de treino pré-LOF (``prepared.profiles``), o suporte
  (``prepared.support_counts``) e os valores de ``K`` configurados. Espectros
  individuais exibidos na Figura 4 têm caráter estritamente descritivo e nunca
  retornam à construção dos atributos ou rótulos.

Como executar
-------------
.. code-block:: bash

    python generate_figures.py

Saída e efeitos observáveis
---------------------------
- Grava as figuras em ``<RESULTS_DIR>/figures/`` (padrão:
  ``./paper_1_results_revised/figures/``).
- Exige vínculo compatível (``.meta.json``) ao carregar modelos salvos e
  diagnostica artefatos legados incompatíveis com ``ValueError``.

Limites das saídas históricas
-----------------------------
- As figuras e modelos previamente salvos em ``paper_1_results_revised/``
  pertencem ao contrato legado anterior e não devem ser apresentados como
  resultados da publicação ``v0005``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable
import urllib.request
import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from yellowbrick.cluster import SilhouetteVisualizer

import config
from data_preparation import (
    build_experiment_context,
    format_preparation_summary,
    prepare_data,
)
from evaluation import load_pipelines
from main import set_global_seeds
from psa_v2 import (
    CLUSTER_COL_TO_REP,
    PsaV2Bundle,
    V2_KMEANS_N_INIT,
    V2_PERIOD_RANGE,
    _prepare_masked_series_arrays,
    _select_analytical_periods,
    apply_cluster_map,
    prepare_clustering_matrix,
)

warnings.filterwarnings("ignore", category=FutureWarning)

FIGURES_DIR = os.path.join(config.RESULTS_DIR, "figures")


def download_shapefiles() -> str:
    """Baixa os shapefiles do México caso não existam localmente."""
    base_url = "https://raw.githubusercontent.com/galdir/PGA_regression_with_PSA_clusters/main/"
    files = ["ne_110m_admin_0_countries.shp", "ne_110m_admin_0_countries.shx"]
    for f in files:
        if not os.path.exists(f):
            print(f"Baixando shapefile {f}...")
            urllib.request.urlretrieve(base_url + f, f)
    return "ne_110m_admin_0_countries.shp"


def longitude_formatter(x: float, pos: int) -> str:
    return f"{x}°W"


def latitude_formatter(x: float, pos: int) -> str:
    return f"{x}°N"


def extract_station_series_for_plot(
    psa_bundle: PsaV2Bundle,
    eligible_df: pd.DataFrame,
    station_key: str,
    *,
    period_range: tuple[float, float] = V2_PERIOD_RANGE,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Extrai Séries PSA descritivas de uma estação pelos vínculos explícitos ``V``/``H1``/``H2``.

    Seleciona apenas ``record_id`` elegíveis da estação, resolve ``series_id``
    em ``psa_bundle.series_df`` (incluindo horizontais oblíquas ``H1``/``H2``)
    e aplica a máscara esparsa na faixa analítica ``period_range``.
    """
    selected_idx, selected_periods = _select_analytical_periods(
        psa_bundle.spectra_df, period_range
    )
    station_mask = eligible_df["station_key"].astype(str) == str(station_key)
    station_record_ids = set(
        eligible_df.loc[station_mask, "record_id"].astype(str).tolist()
    )
    if not station_record_ids:
        return selected_periods, pd.DataFrame(index=selected_periods)

    series_lookup, masked_arrays = _prepare_masked_series_arrays(
        station_record_ids, psa_bundle, selected_idx.tolist()
    )
    ordered_series_ids = [
        series_lookup[(rid, comp)]
        for rid in sorted(station_record_ids)
        for comp in ("V", "H1", "H2")
        if (rid, comp) in series_lookup
    ]
    data = {sid: masked_arrays[sid] for sid in ordered_series_ids}
    return selected_periods, pd.DataFrame(data, index=selected_periods)


def plot_eda_figures(
    df_pga_common: pd.DataFrame,
    world: Any,
    *,
    figures_dir: str | Path = FIGURES_DIR,
) -> None:
    """Gera Figuras 1 a 3 (EDA) usando ``gcmt_mw`` e coordenadas epicentrais do catálogo."""
    print("Gerando Figuras de Análise Exploratória (EDA)...")
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = df_pga_common.copy()
    df["date"] = pd.to_datetime(df["date"])
    mag_col = config.ANALYSIS_MAGNITUDE_COLUMN

    locations = [[-99.1332, 19.4326, "Mexico City"]]

    # Figura 1: Mapa do Conjunto de Dados (epicentro vs estação)
    fig, ax1 = plt.subplots(figsize=(6, 4))
    world.plot(
        ax=ax1, edgecolor="black", facecolor="green", linewidth=1, zorder=1, alpha=0.5
    )

    sns.scatterplot(
        ax=ax1,
        data=df,
        x="longitude",
        y="latitude",
        size=mag_col,
        hue=mag_col,
        sizes=(40, 400),
        zorder=2,
        palette=sns.color_palette("Reds", as_cmap=True),
        marker=(8, 1, 0),
    )

    sns.scatterplot(
        ax=ax1,
        data=df,
        x="station_longitude",
        y="station_latitude",
        zorder=3,
        color="black",
        s=30,
        label="Seismic Station",
    )

    ax1.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax1.yaxis.set_major_locator(ticker.MultipleLocator(1))
    ax1.xaxis.set_major_formatter(ticker.FuncFormatter(longitude_formatter))
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(latitude_formatter))

    ax1.set_xlabel("Longitude", labelpad=10)
    ax1.set_ylabel("Latitude", labelpad=10)
    ax1.set_xlim([-106, -90])
    ax1.set_ylim([13, 22])
    plt.xticks(rotation=45)
    plt.legend(frameon=True, title="Magnitude (Mw GCMT)")
    plt.tight_layout()
    plt.savefig(out_dir / "fig_01_mapa_conjunto_dados.png", dpi=300)
    plt.close()

    # Figura 2: Histogramas de Atributos
    fig, axs = plt.subplots(4, 3, figsize=(9, 10))
    plt.subplots_adjust(hspace=0.5, wspace=0.3)

    features = [
        (mag_col, "Magnitude (Mw GCMT)"),
        ("peak_ground_acceleration", "Peak ground acceleration (cm/s²)"),
        ("depth", "Depth (km)"),
        ("latitude", "Epicenter Latitude (°)"),
        ("longitude", "Epicenter Longitude (°)"),
        ("station_latitude", "Station Latitude (°)"),
        ("station_longitude", "Station Longitude (°)"),
        ("log_hypocentral_distance", "Log Hypocentral Distance"),
        ("log_depth", "Log Depth"),
        ("calculated_azimuth", "Azimuth (°)"),
        ("date", "Date"),
        ("calculated_hypocentral_distance", "Hypocentral Distance (km)"),
    ]

    for i, (col, label) in enumerate(features):
        row, col_idx = divmod(i, 3)
        if col not in df.columns:
            axs[row, col_idx].axis("off")
            continue
        if col == "date":
            sns.histplot(data=df, x=col, kde=True, bins=8, ax=axs[row, col_idx])
            axs[row, col_idx].tick_params(axis="x", rotation=45)
        else:
            sns.histplot(data=df, x=col, kde=True, ax=axs[row, col_idx])
        axs[row, col_idx].set_xlabel(label)

    plt.tight_layout()
    plt.savefig(out_dir / "fig_02_histogramas_atributos.png", dpi=300)
    plt.close()

    # Figura 3: Estudo de Caso de Evento Específico
    one_event = df[df["date"].dt.strftime("%Y-%m-%d") == "2017-09-19"]
    if not one_event.empty:
        fig, ax1 = plt.subplots(figsize=(5, 6))
        world.plot(
            ax=ax1,
            edgecolor="black",
            facecolor="green",
            linewidth=1,
            zorder=1,
            alpha=0.5,
        )
        for lon, lat, name in locations:
            ax1.plot(lon, lat, "ko", markersize=3)
            ax1.text(lon, lat, name, color="w", fontsize=8, ha="right", va="bottom")

        sns.scatterplot(
            ax=ax1,
            data=one_event,
            x="longitude",
            y="latitude",
            color="red",
            s=1000,
            zorder=2,
            marker=(8, 1, 0),
        )
        sns.scatterplot(
            ax=ax1,
            data=one_event,
            x="station_longitude",
            y="station_latitude",
            zorder=3,
            hue="peak_ground_acceleration",
            size="peak_ground_acceleration",
            palette=sns.color_palette("flare", as_cmap=True),
            sizes=(20, 200),
        )

        ax1.set_xlim([-99, -97.5])
        ax1.set_ylim([18, 19.2])
        ax1.xaxis.set_major_locator(ticker.MultipleLocator(1))
        ax1.yaxis.set_major_locator(ticker.MultipleLocator(0.5))
        ax1.xaxis.set_major_formatter(ticker.FuncFormatter(longitude_formatter))
        ax1.yaxis.set_major_formatter(ticker.FuncFormatter(latitude_formatter))

        ax1.set_xlabel("Longitude", labelpad=10)
        ax1.set_ylabel("Latitude", labelpad=10)
        plt.legend(frameon=True, title="Peak Ground Acceleration", loc="lower right")
        plt.tight_layout()
        plt.savefig(out_dir / "fig_03_estudo_evento_2017.png", dpi=300)
        plt.close()


def plot_psa_signals(
    psa_bundle: PsaV2Bundle,
    train_means: dict[str, pd.DataFrame],
    *,
    eligible_df: pd.DataFrame,
    support_counts: pd.DataFrame | None = None,
    figures_dir: str | Path = FIGURES_DIR,
) -> None:
    """Gera Figuras 4 e 5 respeitando a faixa analítica ``[0.1, 2.0]`` s e vínculos ``V``/``H1``/``H2``.

    Eventuais espectros de teste exibidos na Figura 4 têm caráter puramente
    descritivo e não retornam à construção de perfis ou clusters.
    """
    print("Gerando Figuras de Sinais PSA...")
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Figura 4: Semelhança Intra-estação de PSAs (descritiva, via V/H1/H2)
    cale_periods, cale_df = extract_station_series_for_plot(
        psa_bundle, eligible_df, "CALE"
    )
    acad_periods, acad_df = extract_station_series_for_plot(
        psa_bundle, eligible_df, "ACAD"
    )

    if not cale_df.empty and not acad_df.empty:
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        axs[0].plot(cale_periods, cale_df.to_numpy(dtype=float))
        axs[0].set_xlabel("Period (s)")
        axs[0].set_ylabel("Acceleration (cm/s²)")
        axs[0].set_title("Station: CALE (V/H1/H2)")

        axs[1].plot(acad_periods, acad_df.to_numpy(dtype=float))
        axs[1].set_xlabel("Period (s)")
        axs[1].set_ylabel("Acceleration (cm/s²)")
        axs[1].set_title("Station: ACAD (V/H1/H2)")

        plt.tight_layout()
        plt.savefig(out_dir / "fig_04_semelhanca_psa.png", dpi=300)
        plt.close()

    # Figura 5: Vetores de Pré-processamento (perfis de treino na faixa analítica)
    fig, axs = plt.subplots(2, 2, figsize=(10, 8))
    if support_counts is not None and not support_counts.empty:
        min_support = int(support_counts.min().min())
        max_support = int(support_counts.max().max())
        fig.suptitle(
            f"Training Spectral Profiles (0.1–2.0 s | Valid Trio Support: {min_support}–{max_support})",
            y=1.01,
        )
    specs = [
        ((0, 0), "spectral_coefs", "ln(H/V)", "(a) Log Spectral Ratio (H/V)"),
        ((0, 1), "spectral_means", "ln(PSA) Site Residual (δS2S)", "(b) Three Axis Site Residuals (δS2S)"),
        ((1, 0), "spectral_horiz_means", "ln(PSA) Site Residual (δS2S)", "(c) Horizontal Site Residuals (δS2S)"),
        ((1, 1), "spectral_vert_means", "ln(PSA) Site Residual (δS2S)", "(d) Vertical Site Residuals (δS2S)"),
    ]
    for (r_idx, c_idx), rep_key, ylabel, title in specs:
        df_rep = train_means[rep_key]
        periods = df_rep.index.to_numpy(dtype=float)
        axs[r_idx, c_idx].plot(periods, df_rep.to_numpy(dtype=float))
        axs[r_idx, c_idx].set_ylabel(ylabel)
        axs[r_idx, c_idx].set_title(title)
        if r_idx == 1:
            axs[r_idx, c_idx].set_xlabel("Period (s)")

    plt.tight_layout()
    plt.savefig(out_dir / "fig_05_vetores_pre_processamento.png", dpi=300)
    plt.close()


def plot_clustering_results(
    train_means: dict[str, pd.DataFrame],
    *,
    k_values: dict[str, int] | None = None,
    cluster_maps: dict[str, dict[str, int]] | None = None,
    random_state: int | None = None,
    figures_dir: str | Path = FIGURES_DIR,
) -> None:
    """Gera Figuras 6 a 10 usando exclusivamente perfis de treino e K configurado."""
    print("Gerando Figuras de Clusterização (apenas perfis de treino)...")
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_seed = config.RANDOM_STATE if random_state is None else random_state
    resolved_k_values = (
        dict(k_values) if k_values is not None else dict(config.OPTIMAL_K_VALUES)
    )

    df_weighted_t = prepare_clustering_matrix(train_means["spectral_means"])

    # Figura 6: Avaliação de Silhueta
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    for idx, k in enumerate([2, 3, 4, 5]):
        km = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=V2_KMEANS_N_INIT,
            max_iter=300,
            random_state=resolved_seed,
        )
        row_idx, col_idx = divmod(idx, 2)
        visualizer = SilhouetteVisualizer(
            km, colors="yellowbrick", ax=ax[row_idx][col_idx]
        )
        visualizer.fit(df_weighted_t)
        ax[row_idx][col_idx].set_title(f"K = {k}")
    plt.tight_layout()
    plt.savefig(out_dir / "fig_06_silhouette_spectral_means.png", dpi=300)
    plt.close()

    # Figuras 7 a 10: Agrupamentos KMeans (respeitando K configurado)
    mapping = {
        "spectral_means": (
            "fig_07_kmeans_spectral_means.png",
            "Three Axis Site Residuals (δS2S)",
            "δS2S (ln PSA)",
        ),
        "spectral_coefs": (
            "fig_08_kmeans_spectral_coefs.png",
            "Log Spectral Ratio (H/V)",
            "ln(H/V)",
        ),
        "spectral_horiz_means": (
            "fig_09_kmeans_spectral_horiz_means.png",
            "Horizontal Site Residuals (δS2S)",
            "δS2S (ln PSA)",
        ),
        "spectral_vert_means": (
            "fig_10_kmeans_spectral_vert_means.png",
            "Vertical Site Residuals (δS2S)",
            "δS2S (ln PSA)",
        ),
    }

    for key, (filename, title, ylabel) in mapping.items():
        df_profile = train_means[key]
        k_val = int(resolved_k_values.get(key, config.OPTIMAL_K_VALUES.get(key, 4)))
        df_profile_weighted_t = prepare_clustering_matrix(df_profile)

        if cluster_maps is not None and key in cluster_maps:
            labels = np.array(
                [int(cluster_maps[key][str(st)]) for st in df_profile_weighted_t.index],
                dtype=int,
            )
        else:
            km = KMeans(
                n_clusters=k_val,
                random_state=resolved_seed,
                n_init=V2_KMEANS_N_INIT,
            )
            labels = km.fit_predict(df_profile_weighted_t)

        periods = df_profile.index.to_numpy(dtype=float)
        profile_values = df_profile.T.to_numpy(dtype=float)
        fig, axs = plt.subplots(1, k_val, figsize=(3 * k_val, 3), sharey=True)
        axs_list = [axs] if k_val == 1 else list(axs)
        fig.suptitle(f"KMeans Clustering (Train) - {title}", y=1.05)

        for label in range(k_val):
            cluster_signals = [
                profile_values[idx]
                for idx in range(len(labels))
                if labels[idx] == label
            ]
            for sig in cluster_signals:
                axs_list[label].plot(periods, sig, c="gray", alpha=0.4)
            if cluster_signals:
                axs_list[label].plot(
                    periods,
                    np.average(np.vstack(cluster_signals), axis=0),
                    c="red",
                    linewidth=2,
                )
            axs_list[label].set_xlabel("Period (s)")
            axs_list[label].set_title(f"Cluster {label}")
        axs_list[0].set_ylabel(ylabel)

        plt.tight_layout()
        plt.savefig(out_dir / filename, dpi=300, bbox_inches="tight")
        plt.close()


def plot_regression_results(
    df_test: pd.DataFrame,
    pipelines: dict[str, Any],
    *,
    figures_dir: str | Path = FIGURES_DIR,
) -> None:
    """Gera Figuras 11 e 12 (Scatter PGA medido vs previsto)."""
    print("Gerando Figuras de Resultados de Regressão...")
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def plot_scatter(model_name: str, filename: str, title: str) -> None:
        if model_name not in pipelines:
            print(f"Modelo '{model_name}' não encontrado nos pipelines salvos. Pulando {filename}.")
            return

        pipeline = pipelines[model_name]
        preds = np.asarray(pipeline.predict(df_test)).flatten()

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.scatterplot(
            x=np.log(df_test["peak_ground_acceleration"]),
            y=np.log(np.abs(preds)),
            ax=ax,
            alpha=0.6,
        )

        lims = [-4, 7]
        ax.plot(lims, lims, "r--", alpha=0.75, zorder=0)

        ax.set_xlabel("Measured ln(PGA)")
        ax.set_ylabel("Predicted ln(PGA)")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(title)

        plt.tight_layout()
        plt.savefig(out_dir / filename, dpi=300)
        plt.close()

    plot_scatter("Random Forest", "fig_11_scatter_baseline.png", "Random Forest (Baseline)")
    plot_scatter(
        "Random Forest with PSA clusters_spectral_horiz_means",
        "fig_12_scatter_com_cluster_horiz.png",
        "Random Forest (with Horizontal Spectra Cluster)",
    )


def plot_regionalization_and_simulation(
    df_full: pd.DataFrame,
    df_test: pd.DataFrame,
    pipelines: dict[str, Any],
    world: Any,
    *,
    k_values: dict[str, int] | None = None,
    figures_dir: str | Path = FIGURES_DIR,
) -> None:
    """Gera Figuras 13 e 14 (Mapa de Regionalização e Simulação de PGA por Cluster)."""
    print("Gerando Figuras de Regionalização e Simulação...")
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_k_values = (
        dict(k_values) if k_values is not None else dict(config.OPTIMAL_K_VALUES)
    )

    # Figura 13: Mapa de Regionalização por Cluster
    fig, ax1 = plt.subplots(figsize=(8, 6))
    world.plot(
        ax=ax1, edgecolor="black", facecolor="green", linewidth=1, zorder=1, alpha=0.5
    )

    sns.scatterplot(
        ax=ax1,
        data=df_full,
        x="station_longitude",
        y="station_latitude",
        hue="clusters_spectral_horiz_means",
        s=50,
        zorder=2,
        palette=sns.color_palette(
            "colorblind",
            n_colors=df_full["clusters_spectral_horiz_means"].nunique(),
        ),
    )

    ax1.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax1.yaxis.set_major_locator(ticker.MultipleLocator(1))
    ax1.xaxis.set_major_formatter(ticker.FuncFormatter(longitude_formatter))
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(latitude_formatter))

    ax1.set_xlabel("Longitude", labelpad=10)
    ax1.set_ylabel("Latitude", labelpad=10)
    ax1.set_xlim([-106, -90])
    ax1.set_ylim([13, 22])
    plt.xticks(rotation=45)
    plt.legend(frameon=True, title="Horizontal Spectra Cluster (H1, H2)")
    plt.tight_layout()
    plt.savefig(out_dir / "fig_13_mapa_regionalizacao.png", dpi=300)
    plt.close()

    # Figura 14: Simulação de PGA por Cluster
    model_name = "Random Forest with PSA clusters_spectral_horiz_means"
    if model_name in pipelines and not df_test.empty:
        pipeline = pipelines[model_name]
        base_simulation = df_test.iloc[[0]].copy()
        k_horiz = int(
            resolved_k_values.get(
                "spectral_horiz_means",
                config.OPTIMAL_K_VALUES.get("spectral_horiz_means", 4),
            )
        )

        simulations = []
        for i in range(k_horiz):
            sim_i = base_simulation.copy()
            sim_i["clusters_spectral_horiz_means"] = i
            pred = np.asarray(pipeline.predict(sim_i)).flatten()[0]
            sim_i["pga_pred"] = np.exp(pred)
            simulations.append(sim_i)

        df_sim = pd.concat(simulations).reset_index(drop=True)

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(
            data=df_sim,
            x="clusters_spectral_horiz_means",
            y="pga_pred",
            ax=ax,
            palette="viridis",
        )
        ax.set_xlabel("Horizontal Spectra Cluster (H1, H2)")
        ax.set_ylabel("Predicted PGA (cm/s²)")
        ax.set_title("PGA Simulation for a Hypothetical Earthquake by Cluster")

        plt.tight_layout()
        plt.savefig(out_dir / "fig_14_simulacao_pga_cluster.png", dpi=300)
        plt.close()
    else:
        print(f"Modelo {model_name} indisponível para gerar a simulação (Fig 14).")


def run_figures_pipeline(
    *,
    pga_path: str | Path | None = None,
    psa_v2_dir: str | Path | None = None,
    prep_config: dict[str, Any] | None = None,
    results_dir: str | Path | None = None,
    figures_dir: str | Path | None = None,
    trained_pipelines_dir: str | Path | None = None,
    random_state: int | None = None,
    world_gdf: Any | None = None,
    load_models: bool = True,
    plot_handlers: dict[str, Callable[..., Any]] | None = None,
) -> dict[str, Any]:
    """Orquestra a geração de figuras sobre ``prepare_data(use_v2=True, cluster_col='all')``.

    Valida o vínculo de modelos salvos com ``ExperimentContext`` quando
    ``load_models=True``, diagnosticando artefatos legados ou incompatíveis sem
    apresentá-los como novos resultados.

    Parâmetros
    ----------
    pga_path, psa_v2_dir, prep_config, random_state:
        Sobrescritas opcionais encaminhadas para ``prepare_data(use_v2=True)``.
    results_dir, figures_dir, trained_pipelines_dir:
        Diretórios de saída das figuras e de leitura dos pipelines vinculados.
    world_gdf:
        GeoDataFrame opcional de mapa base (evita download em testes).
    load_models:
        Quando ``True`` (padrão), carrega pipelines via ``load_pipelines``
        exigindo vínculo compatível (``require_binding=True``).
    plot_handlers:
        Mapeamento opcional por estágio (``"eda"``, ``"psa"``, ``"clustering"``,
        ``"regression"``, ``"regionalization"``) para substituir funções gráficas
        em testes de integração.

    Retorno
    -------
    dict[str, Any]
        Dicionário com chaves ``prepared``, ``experiment_context``, ``df_full``,
        ``pipelines`` e ``figures_dir``.

    Exceções
    --------
    ValueError, FileNotFoundError, RuntimeError
        Levantadas quando a preparação falha ou quando modelos carregados são
        legados ou incompatíveis com o ``ExperimentContext``.
    """
    resolved_random_state = (
        config.RANDOM_STATE if random_state is None else random_state
    )
    resolved_results_dir = Path(results_dir or config.RESULTS_DIR)
    resolved_figures_dir = Path(
        figures_dir or (resolved_results_dir / "figures")
    )
    resolved_pipelines_dir = Path(
        trained_pipelines_dir or config.TRAINED_PIPELINES_DIR
    )
    resolved_figures_dir.mkdir(parents=True, exist_ok=True)

    set_global_seeds(resolved_random_state)

    world = (
        world_gdf
        if world_gdf is not None
        else gpd.read_file(download_shapefiles())
    )

    print("Preparando dados no contrato PSA v2 / v0005...")
    prepared = prepare_data(
        cluster_col="all",
        pga_path=pga_path,
        psa_v2_dir=psa_v2_dir,
        random_state=resolved_random_state,
        use_v2=True,
        prep_config=prep_config,
    )
    if (
        prepared.train_df is None
        or prepared.test_df is None
        or prepared.profiles is None
        or prepared.support_counts is None
        or prepared.cluster_maps is None
    ):
        raise ValueError(
            "prepare_data(use_v2=True, cluster_col='all') não retornou split, perfis e clusters completos."
        )

    print(format_preparation_summary(prepared))

    experiment_context = build_experiment_context(prepared)

    df_full = prepared.eligible_df.copy()
    for cluster_col, rep_key in CLUSTER_COL_TO_REP.items():
        df_full = apply_cluster_map(
            df_full,
            prepared.cluster_maps[rep_key],
            cluster_col,
        )

    pipelines: dict[str, Any] = {}
    if load_models:
        pipelines = load_pipelines(
            str(resolved_pipelines_dir),
            experiment_context=experiment_context,
            require_binding=True,
        )

    k_values = dict(prepared.diagnostics["clustering"]["k_values"])
    handlers = plot_handlers or {}

    eda_fn = handlers.get("eda", plot_eda_figures)
    psa_fn = handlers.get("psa", plot_psa_signals)
    clustering_fn = handlers.get("clustering", plot_clustering_results)
    regression_fn = handlers.get("regression", plot_regression_results)
    regionalization_fn = handlers.get(
        "regionalization", plot_regionalization_and_simulation
    )

    eda_fn(prepared.eligible_df, world, figures_dir=resolved_figures_dir)
    psa_fn(
        prepared.psa_bundle,
        prepared.profiles,
        eligible_df=prepared.eligible_df,
        support_counts=prepared.support_counts,
        figures_dir=resolved_figures_dir,
    )
    clustering_fn(
        prepared.profiles,
        k_values=k_values,
        cluster_maps=prepared.cluster_maps,
        random_state=resolved_random_state,
        figures_dir=resolved_figures_dir,
    )
    regression_fn(prepared.test_df, pipelines, figures_dir=resolved_figures_dir)
    regionalization_fn(
        df_full,
        prepared.test_df,
        pipelines,
        world,
        k_values=k_values,
        figures_dir=resolved_figures_dir,
    )

    print(f"\nConcluído! Todas as figuras foram salvas em: {resolved_figures_dir}")
    return {
        "prepared": prepared,
        "experiment_context": experiment_context,
        "df_full": df_full,
        "pipelines": pipelines,
        "figures_dir": resolved_figures_dir,
    }


def main() -> None:
    """Ponto de entrada CLI da geração de figuras."""
    run_figures_pipeline()


if __name__ == "__main__":
    main()
