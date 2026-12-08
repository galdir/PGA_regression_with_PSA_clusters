"""Testes de integração da análise de agrupamentos e geração de figuras (v0005)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from test_v0005_clustering import _build_custom_v2_fixture
from test_v0005_preparation import _make_pga_row


def _make_cluster_analysis_fixture(
    tmp_path: Path,
    *,
    test_spectra_scale: float = 1.0,
) -> tuple[Path, Path, dict[str, Any]]:
    """Cria publicação v2 controlada com 4 estratos e estações conhecidas."""
    periods = [0.05, 0.1, 0.5, 1.0, 2.0, 3.0]
    pga_rows = [
        # Estrato 1: Mw <= 6.08 (EV2 é forçado ao treino por ser o único com STA3 no estrato)
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", pga=10.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=5.8),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", pga=11.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=5.8),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", pga=13.0, magnitude=5.6, magnitude_type="Ms", gcmt_mw=6.0),
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", pga=14.0, magnitude=5.6, magnitude_type="Ms", gcmt_mw=6.0),
        _make_pga_row("EV2/STA3_01", "EV2", "STA3", "STA3_01", pga=14.5, magnitude=5.6, magnitude_type="Ms", gcmt_mw=6.0),
        # Estrato 2: 6.08 < Mw <= 6.5
        _make_pga_row("EV3/STA1_01", "EV3", "STA1", "STA1_01", pga=15.0, magnitude=5.7, magnitude_type="Ms", gcmt_mw=6.3),
        _make_pga_row("EV3/STA2_01", "EV3", "STA2", "STA2_01", pga=16.0, magnitude=5.7, magnitude_type="Ms", gcmt_mw=6.3),
        _make_pga_row("EV4/STA1_01", "EV4", "STA1", "STA1_01", pga=17.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.5),
        _make_pga_row("EV4/STA2_01", "EV4", "STA2", "STA2_01", pga=18.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.5),
        _make_pga_row("EV4/STA3_01", "EV4", "STA3", "STA3_01", pga=19.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.5),
        # Estrato 3: 6.5 < Mw <= 7.2
        _make_pga_row("EV5/STA1_01", "EV5", "STA1", "STA1_01", pga=20.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.8),
        _make_pga_row("EV5/STA2_01", "EV5", "STA2", "STA2_01", pga=21.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.8),
        _make_pga_row("EV5/STA3_01", "EV5", "STA3", "STA3_01", pga=22.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.8),
        _make_pga_row("EV6/STA1_01", "EV6", "STA1", "STA1_01", pga=23.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.1),
        _make_pga_row("EV6/STA2_01", "EV6", "STA2", "STA2_01", pga=24.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.1),
        # Estrato 4: Mw > 7.2
        _make_pga_row("EV7/STA1_01", "EV7", "STA1", "STA1_01", pga=25.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.5),
        _make_pga_row("EV7/STA2_01", "EV7", "STA2", "STA2_01", pga=26.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.5),
        _make_pga_row("EV7/STA3_01", "EV7", "STA3", "STA3_01", pga=27.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.5),
        _make_pga_row("EV8/STA1_01", "EV8", "STA1", "STA1_01", pga=28.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.8),
        _make_pga_row("EV8/STA2_01", "EV8", "STA2", "STA2_01", pga=29.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.8),
    ]
    spectra: dict[str, list[float]] = {}
    for r in pga_rows:
        rid = r["record_id"]
        scale = test_spectra_scale if r["seismic_id"] in {"EV2", "EV3", "EV6", "EV7"} else 1.0
        if r["station_key"] == "STA1":
            spectra[f"{rid}::V"] = [0.5 * scale, 1.0 * scale, 2.0 * scale, 4.0 * scale, 8.0 * scale, 9.0 * scale]
            spectra[f"{rid}::H1"] = [1.0 * scale, 2.0 * scale, 4.0 * scale, 8.0 * scale, 16.0 * scale, 18.0 * scale]
            spectra[f"{rid}::H2"] = [1.0 * scale, 2.0 * scale, 4.0 * scale, 8.0 * scale, 16.0 * scale, 18.0 * scale]
        elif r["station_key"] == "STA2":
            spectra[f"{rid}::V"] = [9.0 * scale, 8.0 * scale, 4.0 * scale, 2.0 * scale, 1.0 * scale, 0.5 * scale]
            spectra[f"{rid}::H1"] = [18.0 * scale, 16.0 * scale, 8.0 * scale, 4.0 * scale, 2.0 * scale, 1.0 * scale]
            spectra[f"{rid}::H2"] = [18.0 * scale, 16.0 * scale, 8.0 * scale, 4.0 * scale, 2.0 * scale, 1.0 * scale]
        else:
            spectra[f"{rid}::V"] = [0.5 * scale, 1.0 * scale, 5.0 * scale, 5.0 * scale, 1.0 * scale, 0.5 * scale]
            spectra[f"{rid}::H1"] = [0.5 * scale, 1.0 * scale, 10.0 * scale, 10.0 * scale, 1.0 * scale, 0.5 * scale]
            spectra[f"{rid}::H2"] = [0.5 * scale, 1.0 * scale, 10.0 * scale, 10.0 * scale, 1.0 * scale, 0.5 * scale]

    pga_path, psa_dir = _build_custom_v2_fixture(
        tmp_path,
        pga_rows=pga_rows,
        periods=periods,
        spectra_by_series=spectra,
    )
    cfg = {
        "target_test_ratio": 0.2,
        "lof_n_neighbors": 3,
        "k_values": {
            "spectral_coefs": 2,
            "spectral_means": 2,
            "spectral_horiz_means": 2,
            "spectral_vert_means": 2,
        },
    }
    return pga_path, psa_dir, cfg


def test_cluster_analysis_seam1_uses_training_profiles_and_preserves_config(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    """Seam 1: run_cluster_analysis_flow usa prepare_data(use_v2=True), perfis de treino e preserva OPTIMAL_K_VALUES."""
    import config
    from data_preparation import prepare_data
    import run_cluster_analysis as rca

    pga_path_a, psa_dir_a, cfg = _make_cluster_analysis_fixture(
        tmp_path / "pub_a", test_spectra_scale=1.0
    )
    pga_path_b, psa_dir_b, _ = _make_cluster_analysis_fixture(
        tmp_path / "pub_b", test_spectra_scale=1000.0
    )

    configured_before = dict(config.OPTIMAL_K_VALUES)
    observed_a: dict[str, pd.DataFrame] = {}
    observed_b: dict[str, pd.DataFrame] = {}

    def make_metrics_surrogate(bucket: dict[str, pd.DataFrame]):
        def _surrogate(df_train_mean: pd.DataFrame, title: str, output_path: str, **_kwargs):
            bucket[title] = df_train_mean.copy()
            return 2, 2

        return _surrogate

    def noop_silhouette(df_train_mean: pd.DataFrame, title: str, output_path: str, **_kwargs):
        return None

    res_a = rca.run_cluster_analysis_flow(
        pga_path=pga_path_a,
        psa_v2_dir=psa_dir_a,
        prep_config=cfg,
        results_dir=tmp_path / "results_a",
        random_state=42,
        k_range=range(2, 4),
        silhouette_ks=[2, 3],
        metrics_plot_fn=make_metrics_surrogate(observed_a),
        silhouette_plot_fn=noop_silhouette,
    )
    res_b = rca.run_cluster_analysis_flow(
        pga_path=pga_path_b,
        psa_v2_dir=psa_dir_b,
        prep_config=cfg,
        results_dir=tmp_path / "results_b",
        random_state=42,
        k_range=range(2, 4),
        silhouette_ks=[2, 3],
        metrics_plot_fn=make_metrics_surrogate(observed_b),
        silhouette_plot_fn=noop_silhouette,
    )

    expected_prepared = prepare_data(
        cluster_col="all",
        pga_path=pga_path_a,
        psa_v2_dir=psa_dir_a,
        random_state=42,
        use_v2=True,
        prep_config=cfg,
    )
    assert res_a["prepared"].split_info["protocol_id"] == "known_stations_mw_stratified_v3"
    assert (
        res_a["prepared"].train_pre_lof_df["record_id"].tolist()
        == expected_prepared.train_pre_lof_df["record_id"].tolist()
    )
    stdout = capsys.readouterr().out
    assert "known_stations_mw_stratified_v3" in stdout

    assert dict(config.OPTIMAL_K_VALUES) == configured_before
    assert res_a["configured_k_values"] == dict(config.OPTIMAL_K_VALUES)
    assert len(observed_a) == 4
    for title, df_a in observed_a.items():
        # Faixa analítica [0.1, 2.0] s (exclui 0.05 e 3.0)
        assert df_a.index.tolist() == [0.1, 0.5, 1.0, 2.0]
        pd.testing.assert_frame_equal(df_a, observed_b[title])


def _make_figures_fixture(
    tmp_path: Path,
    *,
    test_spectra_scale: float = 1.0,
) -> tuple[Path, Path, dict[str, Any]]:
    """Cria publicação v2 controlada com 4 estratos, CALE/ACAD/STA3, horizontais oblíquas e coordenadas distintas."""
    periods = [0.05, 0.1, 0.5, 1.0, 2.0, 3.0]
    pga_rows = [
        # Estrato 1: Mw <= 6.08
        {**_make_pga_row("EV1/CALE_01", "EV1", "CALE", "CALE_01", pga=10.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=5.8), "latitude": 17.1, "longitude": -101.1, "station_latitude": 18.1, "station_longitude": -99.1},
        {**_make_pga_row("EV1/ACAD_01", "EV1", "ACAD", "ACAD_01", pga=11.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=5.8), "latitude": 17.1, "longitude": -101.1, "station_latitude": 16.8, "station_longitude": -99.9},
        {**_make_pga_row("EV2/CALE_01", "EV2", "CALE", "CALE_01", pga=13.0, magnitude=5.6, magnitude_type="Ms", gcmt_mw=6.0), "latitude": 17.2, "longitude": -101.2, "station_latitude": 18.1, "station_longitude": -99.1},
        {**_make_pga_row("EV2/ACAD_01", "EV2", "ACAD", "ACAD_01", pga=14.0, magnitude=5.6, magnitude_type="Ms", gcmt_mw=6.0), "latitude": 17.2, "longitude": -101.2, "station_latitude": 16.8, "station_longitude": -99.9},
        {**_make_pga_row("EV2/STA3_01", "EV2", "STA3", "STA3_01", pga=14.5, magnitude=5.6, magnitude_type="Ms", gcmt_mw=6.0), "latitude": 17.2, "longitude": -101.2, "station_latitude": 19.0, "station_longitude": -98.2},
        # Estrato 2: 6.08 < Mw <= 6.5
        {**_make_pga_row("EV3/CALE_01", "EV3", "CALE", "CALE_01", pga=15.0, magnitude=5.7, magnitude_type="Ms", gcmt_mw=6.3), "latitude": 17.3, "longitude": -101.3, "station_latitude": 18.1, "station_longitude": -99.1},
        {**_make_pga_row("EV3/ACAD_01", "EV3", "ACAD", "ACAD_01", pga=16.0, magnitude=5.7, magnitude_type="Ms", gcmt_mw=6.3), "latitude": 17.3, "longitude": -101.3, "station_latitude": 16.8, "station_longitude": -99.9},
        {**_make_pga_row("EV4/CALE_01", "EV4", "CALE", "CALE_01", pga=17.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.5), "latitude": 17.4, "longitude": -101.4, "station_latitude": 18.1, "station_longitude": -99.1},
        {**_make_pga_row("EV4/ACAD_01", "EV4", "ACAD", "ACAD_01", pga=18.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.5), "latitude": 17.4, "longitude": -101.4, "station_latitude": 16.8, "station_longitude": -99.9},
        {**_make_pga_row("EV4/STA3_01", "EV4", "STA3", "STA3_01", pga=19.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.5), "latitude": 17.4, "longitude": -101.4, "station_latitude": 19.0, "station_longitude": -98.2},
        # Estrato 3: 6.5 < Mw <= 7.2
        {**_make_pga_row("EV5/CALE_01", "EV5", "CALE", "CALE_01", pga=20.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.8), "latitude": 17.5, "longitude": -101.5, "station_latitude": 18.1, "station_longitude": -99.1},
        {**_make_pga_row("EV5/ACAD_01", "EV5", "ACAD", "ACAD_01", pga=21.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.8), "latitude": 17.5, "longitude": -101.5, "station_latitude": 16.8, "station_longitude": -99.9},
        {**_make_pga_row("EV5/STA3_01", "EV5", "STA3", "STA3_01", pga=22.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.8), "latitude": 17.5, "longitude": -101.5, "station_latitude": 19.0, "station_longitude": -98.2},
        {**_make_pga_row("EV6/CALE_01", "EV6", "CALE", "CALE_01", pga=23.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.1), "latitude": 17.6, "longitude": -101.6, "station_latitude": 18.1, "station_longitude": -99.1},
        {**_make_pga_row("EV6/ACAD_01", "EV6", "ACAD", "ACAD_01", pga=24.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.1), "latitude": 17.6, "longitude": -101.6, "station_latitude": 16.8, "station_longitude": -99.9},
        # Estrato 4: Mw > 7.2
        {**_make_pga_row("EV7/CALE_01", "EV7", "CALE", "CALE_01", pga=25.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.5), "latitude": 17.7, "longitude": -101.7, "station_latitude": 18.1, "station_longitude": -99.1},
        {**_make_pga_row("EV7/ACAD_01", "EV7", "ACAD", "ACAD_01", pga=26.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.5), "latitude": 17.7, "longitude": -101.7, "station_latitude": 16.8, "station_longitude": -99.9},
        {**_make_pga_row("EV7/STA3_01", "EV7", "STA3", "STA3_01", pga=27.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.5), "latitude": 17.7, "longitude": -101.7, "station_latitude": 19.0, "station_longitude": -98.2},
        {**_make_pga_row("EV8/CALE_01", "EV8", "CALE", "CALE_01", pga=28.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.8), "latitude": 17.8, "longitude": -101.8, "station_latitude": 18.1, "station_longitude": -99.1},
        {**_make_pga_row("EV8/ACAD_01", "EV8", "ACAD", "ACAD_01", pga=29.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=7.8), "latitude": 17.8, "longitude": -101.8, "station_latitude": 16.8, "station_longitude": -99.9},
    ]
    # Simula sensores horizontais oblíquos em CALE
    for r in pga_rows:
        if r["station_key"] == "CALE":
            r["angle_to_the_nearest_horizontal_sensor"] = 22.5

    spectra: dict[str, list[float]] = {}
    for r in pga_rows:
        rid = r["record_id"]
        scale = test_spectra_scale if r["seismic_id"] in {"EV2", "EV3", "EV6", "EV7"} else 1.0
        if r["station_key"] == "CALE":
            spectra[f"{rid}::V"] = [0.5 * scale, 1.0 * scale, 2.0 * scale, 4.0 * scale, 8.0 * scale, 9.0 * scale]
            spectra[f"{rid}::H1"] = [1.0 * scale, 2.0 * scale, 4.0 * scale, 8.0 * scale, 16.0 * scale, 18.0 * scale]
            spectra[f"{rid}::H2"] = [1.0 * scale, 2.0 * scale, 4.0 * scale, 8.0 * scale, 16.0 * scale, 18.0 * scale]
        elif r["station_key"] == "ACAD":
            spectra[f"{rid}::V"] = [9.0 * scale, 8.0 * scale, 4.0 * scale, 2.0 * scale, 1.0 * scale, 0.5 * scale]
            spectra[f"{rid}::H1"] = [18.0 * scale, 16.0 * scale, 8.0 * scale, 4.0 * scale, 2.0 * scale, 1.0 * scale]
            spectra[f"{rid}::H2"] = [18.0 * scale, 16.0 * scale, 8.0 * scale, 4.0 * scale, 2.0 * scale, 1.0 * scale]
        else:
            spectra[f"{rid}::V"] = [0.5 * scale, 1.0 * scale, 5.0 * scale, 5.0 * scale, 1.0 * scale, 0.5 * scale]
            spectra[f"{rid}::H1"] = [0.5 * scale, 1.0 * scale, 10.0 * scale, 10.0 * scale, 1.0 * scale, 0.5 * scale]
            spectra[f"{rid}::H2"] = [0.5 * scale, 1.0 * scale, 10.0 * scale, 10.0 * scale, 1.0 * scale, 0.5 * scale]

    pga_path, psa_dir = _build_custom_v2_fixture(
        tmp_path,
        pga_rows=pga_rows,
        periods=periods,
        spectra_by_series=spectra,
    )
    cfg = {
        "target_test_ratio": 0.2,
        "lof_n_neighbors": 3,
        "k_values": {
            "spectral_coefs": 2,
            "spectral_means": 2,
            "spectral_horiz_means": 2,
            "spectral_vert_means": 2,
        },
    }
    return pga_path, psa_dir, cfg


class _StubWorldGDF:
    def plot(self, *args, **kwargs):
        return None


def test_figures_seam2_passes_v2_data_series_coordinates_magnitude_and_profiles(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
):
    """Seam 2: run_figures_pipeline passa dados v2, gcmt_mw, latitude/longitude, séries V/H1/H2 e perfis de treino."""
    from data_preparation import prepare_data
    import generate_figures as gf

    pga_path_a, psa_dir_a, cfg = _make_figures_fixture(
        tmp_path / "pub_a", test_spectra_scale=1.0
    )
    pga_path_b, psa_dir_b, _ = _make_figures_fixture(
        tmp_path / "pub_b", test_spectra_scale=1000.0
    )

    def run_with_capture(pga_path: Path, psa_dir: Path, out_dir: Path) -> dict[str, Any]:
        captured: dict[str, Any] = {}

        def on_eda(df_eda: pd.DataFrame, world: Any, **kwargs) -> None:
            captured["eda_df"] = df_eda.copy()

        def on_psa(psa_bundle: Any, train_means: dict[str, pd.DataFrame], **kwargs) -> None:
            captured["psa_bundle"] = psa_bundle
            captured["psa_train_means"] = {k: v.copy() for k, v in train_means.items()}
            captured["support_counts"] = kwargs.get("support_counts")
            captured["station_series"] = {
                "CALE": gf.extract_station_series_for_plot(
                    psa_bundle, kwargs["eligible_df"], "CALE"
                ),
                "ACAD": gf.extract_station_series_for_plot(
                    psa_bundle, kwargs["eligible_df"], "ACAD"
                ),
            }

        def on_clustering(train_means: dict[str, pd.DataFrame], **kwargs) -> None:
            captured["cluster_train_means"] = {k: v.copy() for k, v in train_means.items()}
            captured["k_values"] = dict(kwargs["k_values"])
            captured["cluster_maps"] = dict(kwargs["cluster_maps"])

        def on_regression(df_test: pd.DataFrame, pipelines: dict, **kwargs) -> None:
            captured["reg_df_test"] = df_test.copy()

        def on_regionalization(df_full: pd.DataFrame, df_test: pd.DataFrame, pipelines: dict, world: Any, **kwargs) -> None:
            captured["reg_df_full"] = df_full.copy()

        pipeline_result = gf.run_figures_pipeline(
            pga_path=pga_path,
            psa_v2_dir=psa_dir,
            prep_config=cfg,
            results_dir=out_dir,
            figures_dir=out_dir / "figures",
            trained_pipelines_dir=out_dir / "pipelines",
            random_state=42,
            world_gdf=_StubWorldGDF(),
            load_models=False,
            plot_handlers={
                "eda": on_eda,
                "psa": on_psa,
                "clustering": on_clustering,
                "regression": on_regression,
                "regionalization": on_regionalization,
            },
        )
        captured["prepared"] = pipeline_result["prepared"]
        return captured

    cap_a = run_with_capture(pga_path_a, psa_dir_a, tmp_path / "out_a")
    stdout = capsys.readouterr().out
    assert "known_stations_mw_stratified_v3" in stdout

    expected_prepared = prepare_data(
        cluster_col="all",
        pga_path=pga_path_a,
        psa_v2_dir=psa_dir_a,
        random_state=42,
        use_v2=True,
        prep_config=cfg,
    )
    assert cap_a["prepared"].split_info["protocol_id"] == "known_stations_mw_stratified_v3"
    assert (
        cap_a["prepared"].train_pre_lof_df["record_id"].tolist()
        == expected_prepared.train_pre_lof_df["record_id"].tolist()
    )

    cap_b = run_with_capture(pga_path_b, psa_dir_b, tmp_path / "out_b")

    df_eda = cap_a["eda_df"]
    assert "gcmt_mw" in df_eda.columns
    assert "latitude" in df_eda.columns and "longitude" in df_eda.columns
    assert "station_latitude" in df_eda.columns and "station_longitude" in df_eda.columns
    assert (df_eda["latitude"] != df_eda["station_latitude"]).all()
    assert (df_eda["gcmt_mw"] != df_eda["magnitude"]).all()

    # Séries extraídas por vínculo explícito e papéis V/H1/H2 (incluindo horizontais oblíquas)
    cale_periods, cale_df = cap_a["station_series"]["CALE"]
    assert cale_periods.tolist() == [0.1, 0.5, 1.0, 2.0]
    assert cale_df.shape[1] > 0
    assert any("::H1" in c or "::H2" in c for c in cale_df.columns)

    # Perfis e mapas de clusters não mudam quando espectros de teste mudam
    for rep in cap_a["psa_train_means"]:
        pd.testing.assert_frame_equal(
            cap_a["psa_train_means"][rep], cap_b["psa_train_means"][rep]
        )
        assert cap_a["psa_train_means"][rep].index.tolist() == [0.1, 0.5, 1.0, 2.0]
    assert cap_a["cluster_maps"] == cap_b["cluster_maps"]
    assert cap_a["k_values"] == cfg["k_values"]

    # df_full usa rótulos apenas de treino sem valores órfãos (-1)
    pd.testing.assert_series_equal(
        cap_a["reg_df_full"]["clusters_spectral_horiz_means"],
        cap_b["reg_df_full"]["clusters_spectral_horiz_means"],
    )
    assert not (cap_a["reg_df_full"]["clusters_spectral_horiz_means"] == -1).any()


def test_figures_seam3_requires_compatible_model_binding_and_rejects_legacy(
    tmp_path: Path,
):
    """Seam 3: carregamento de modelos para figuras exige vínculo compatível e diagnostica artefatos antigos."""
    import joblib
    from sklearn.dummy import DummyRegressor
    from sklearn.pipeline import Pipeline

    import config
    import generate_figures as gf
    from data_preparation import build_experiment_context, prepare_data
    from evaluation import save_pipelines
    from modeling import get_preprocessor

    pga_path_a, psa_dir_a, cfg = _make_figures_fixture(
        tmp_path / "pub_a", test_spectra_scale=1.0
    )
    pga_path_b, psa_dir_b, _ = _make_figures_fixture(
        tmp_path / "pub_b", test_spectra_scale=1000.0
    )

    prepared_a = prepare_data(
        cluster_col="all",
        pga_path=pga_path_a,
        psa_v2_dir=psa_dir_a,
        random_state=42,
        use_v2=True,
        prep_config=cfg,
    )
    ctx_a = build_experiment_context(prepared_a)

    pipe_base = Pipeline(
        [
            ("preprocessor", get_preprocessor(num_attributes=config.V2_MODEL_NUM_FEATURES)),
            ("model", DummyRegressor(strategy="mean")),
        ]
    )
    pipe_base.fit(prepared_a.train_df, prepared_a.train_df["peak_ground_acceleration"])

    pipe_horiz = Pipeline(
        [
            (
                "preprocessor",
                get_preprocessor(
                    num_attributes=config.V2_MODEL_NUM_FEATURES,
                    cat_attributes=["clusters_spectral_horiz_means"],
                ),
            ),
            ("model", DummyRegressor(strategy="mean")),
        ]
    )
    pipe_horiz.fit(prepared_a.train_df, prepared_a.train_df["peak_ground_acceleration"])

    bound_dir = tmp_path / "bound_pipelines"
    save_pipelines(
        {
            "Random Forest": pipe_base,
            "Random Forest with PSA clusters_spectral_horiz_means": pipe_horiz,
        },
        str(bound_dir),
        experiment_context=ctx_a,
    )

    captured_models: dict[str, Any] = {}
    noop = lambda *args, **kwargs: None
    res = gf.run_figures_pipeline(
        pga_path=pga_path_a,
        psa_v2_dir=psa_dir_a,
        prep_config=cfg,
        results_dir=tmp_path / "res_a",
        figures_dir=tmp_path / "res_a" / "figures",
        trained_pipelines_dir=bound_dir,
        random_state=42,
        world_gdf=_StubWorldGDF(),
        load_models=True,
        plot_handlers={
            "eda": noop,
            "psa": noop,
            "clustering": noop,
            "regression": lambda df_test, pipelines, **kw: captured_models.update(pipelines),
            "regionalization": noop,
        },
    )
    assert res["prepared"].diagnostics["config"]["use_lof"] is False
    assert set(res["pipelines"].keys()) == {
        "Random Forest",
        "Random Forest with PSA clusters_spectral_horiz_means",
    }
    assert set(captured_models.keys()) == set(res["pipelines"].keys())

    # Artefato legado sem .meta.json deve ser diagnosticado com ValueError
    legacy_dir = tmp_path / "legacy_pipelines"
    legacy_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe_base, legacy_dir / "Random Forest.joblib")

    with pytest.raises(ValueError, match="Artefato histórico sem vínculo"):
        gf.run_figures_pipeline(
            pga_path=pga_path_a,
            psa_v2_dir=psa_dir_a,
            prep_config=cfg,
            results_dir=tmp_path / "res_legacy",
            figures_dir=tmp_path / "res_legacy" / "figures",
            trained_pipelines_dir=legacy_dir,
            random_state=42,
            world_gdf=_StubWorldGDF(),
            load_models=True,
            plot_handlers={
                "eda": noop,
                "psa": noop,
                "clustering": noop,
                "regression": noop,
                "regionalization": noop,
            },
        )

    # Artefato vinculado a política de LOF oposta deve ser rejeitado por context_hash
    with pytest.raises(ValueError, match="context_hash"):
        gf.run_figures_pipeline(
            pga_path=pga_path_a,
            psa_v2_dir=psa_dir_a,
            prep_config={**cfg, "use_lof": True},
            results_dir=tmp_path / "res_lof_mismatch",
            figures_dir=tmp_path / "res_lof_mismatch" / "figures",
            trained_pipelines_dir=bound_dir,
            random_state=42,
            world_gdf=_StubWorldGDF(),
            load_models=True,
            plot_handlers={
                "eda": noop,
                "psa": noop,
                "clustering": noop,
                "regression": noop,
                "regionalization": noop,
            },
        )

    # Artefato vinculado a outro contexto/publicação deve ser rejeitado
    with pytest.raises(ValueError):
        gf.run_figures_pipeline(
            pga_path=pga_path_b,
            psa_v2_dir=psa_dir_b,
            prep_config=cfg,
            results_dir=tmp_path / "res_b",
            figures_dir=tmp_path / "res_b" / "figures",
            trained_pipelines_dir=bound_dir,
            random_state=42,
            world_gdf=_StubWorldGDF(),
            load_models=True,
            plot_handlers={
                "eda": noop,
                "psa": noop,
                "clustering": noop,
                "regression": noop,
                "regionalization": noop,
            },
        )


def test_plot_eda_figures_uses_log_hypocentral_distance_and_log_depth_without_epicentral_columns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Figura 2 exibe log_hypocentral_distance e log_depth mesmo sem colunas epicentrais/ângulo."""
    import matplotlib.pyplot as plt

    from data_preparation import prepare_data
    import generate_figures as gf

    pga_path, psa_dir, cfg = _make_figures_fixture(tmp_path / "pub")
    df_pga = pd.read_csv(pga_path).drop(
        columns=["calculated_epicentral_distance", "calculated_incidence_angle"],
        errors="ignore",
    )
    df_pga["calculated_azimuth"] = 120.0
    df_pga.to_csv(pga_path, index=False)

    prepared = prepare_data(
        cluster_col="all",
        pga_path=pga_path,
        psa_v2_dir=psa_dir,
        random_state=42,
        prep_config=cfg,
    )
    assert "calculated_epicentral_distance" not in prepared.eligible_df.columns
    assert "calculated_incidence_angle" not in prepared.eligible_df.columns

    captured_xlabels: dict[str, list[str]] = {}
    orig_savefig = plt.savefig

    def spy_savefig(fname, *args, **kwargs):
        name = Path(fname).name
        if name == "fig_02_histogramas_atributos.png":
            fig = plt.gcf()
            captured_xlabels[name] = [ax.get_xlabel() for ax in fig.get_axes()]
        return orig_savefig(fname, *args, **kwargs)

    monkeypatch.setattr(plt, "savefig", spy_savefig)

    figures_dir = tmp_path / "figures"
    gf.plot_eda_figures(
        prepared.eligible_df,
        _StubWorldGDF(),
        figures_dir=figures_dir,
    )

    assert (figures_dir / "fig_01_mapa_conjunto_dados.png").is_file()
    assert (figures_dir / "fig_02_histogramas_atributos.png").is_file()
    labels = captured_xlabels["fig_02_histogramas_atributos.png"]
    assert "Log Hypocentral Distance" in labels
    assert "Log Depth" in labels
    assert "Epicentral Distance (km)" not in labels
    assert "Calculated Incidence Angle (°)" not in labels


def test_cluster_analysis_uses_log_period_weighting_without_minmax_and_n_init_50(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Seam 1: plot_cluster_metrics e plot_silhouette_visualizers usam prepare_clustering_matrix e n_init=50."""
    import numpy as np
    from sklearn.cluster import KMeans as RealKMeans

    from psa_v2 import prepare_clustering_matrix
    import run_cluster_analysis as rca

    periods = [0.1, 0.2, 0.5, 2.0]
    df_profile = pd.DataFrame(
        {
            "STA1": [-0.5, 0.0, 0.4, 0.8],
            "STA2": [0.8, 0.4, 0.0, -0.5],
            "STA3": [-0.2, 0.6, 0.6, -0.2],
            "STA4": [0.1, -0.3, 0.2, 0.5],
        },
        index=periods,
    )
    expected_matrix = prepare_clustering_matrix(df_profile)
    captured_calls: list[dict[str, Any]] = []

    class SpyKMeans(RealKMeans):
        def fit(self, X, y=None, sample_weight=None):
            captured_calls.append(
                {
                    "n_init": self.n_init,
                    "X": np.asarray(X, dtype=float).copy(),
                }
            )
            return super().fit(X, y=y, sample_weight=sample_weight)

        def fit_predict(self, X, y=None, sample_weight=None):
            captured_calls.append(
                {
                    "n_init": self.n_init,
                    "X": np.asarray(X, dtype=float).copy(),
                }
            )
            return super().fit_predict(X, y=y, sample_weight=sample_weight)

    monkeypatch.setattr(rca, "KMeans", SpyKMeans)

    rca.plot_cluster_metrics(
        df_profile,
        "Spectral Coefficients",
        tmp_path / "k_eval.png",
        k_range=range(2, 4),
        random_state=42,
    )
    assert len(captured_calls) >= 2
    for call in captured_calls:
        assert call["n_init"] == 50
        np.testing.assert_allclose(call["X"], expected_matrix.to_numpy())

    captured_calls.clear()
    rca.plot_silhouette_visualizers(
        df_profile,
        "Spectral Coefficients",
        tmp_path / "sil.png",
        ks=(2, 3),
        random_state=42,
    )
    assert len(captured_calls) >= 2
    for call in captured_calls:
        assert call["n_init"] == 50
        np.testing.assert_allclose(call["X"], expected_matrix.to_numpy())


def test_plot_psa_signals_figure5_uses_dimensionless_log_hv_and_s2s_labels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Seam 2: Figura 5 (plot_psa_signals) usa rótulos ln(H/V) e δS2S sem 'cm/s²'."""
    import matplotlib.pyplot as plt

    from data_preparation import prepare_data
    import generate_figures as gf
    from psa_v2 import load_and_validate_psa_v2

    pga_path, psa_dir, cfg = _make_figures_fixture(tmp_path / "pub")
    prepared = prepare_data(
        cluster_col="all",
        pga_path=pga_path,
        psa_v2_dir=psa_dir,
        random_state=42,
        prep_config=cfg,
    )
    psa_bundle = load_and_validate_psa_v2(psa_dir)

    fig5_meta: dict[str, list[str]] = {}
    orig_savefig = plt.savefig

    def spy_savefig(fname, *args, **kwargs):
        if Path(fname).name == "fig_05_vetores_pre_processamento.png":
            fig = plt.gcf()
            fig5_meta["ylabels"] = [ax.get_ylabel() for ax in fig.get_axes()]
            fig5_meta["titles"] = [ax.get_title() for ax in fig.get_axes()]
        return orig_savefig(fname, *args, **kwargs)

    monkeypatch.setattr(plt, "savefig", spy_savefig)

    figures_dir = tmp_path / "figures"
    gf.plot_psa_signals(
        psa_bundle,
        prepared.profiles,
        eligible_df=prepared.eligible_df,
        support_counts=prepared.support_counts,
        figures_dir=figures_dir,
    )

    assert (figures_dir / "fig_05_vetores_pre_processamento.png").is_file()
    ylabels = fig5_meta["ylabels"]
    titles = fig5_meta["titles"]
    assert all("cm/s²" not in y for y in ylabels)
    assert ylabels[0] == "ln(H/V)"
    assert ylabels[1:] == ["ln(PSA) Site Residual (δS2S)"] * 3
    assert titles[0] == "(a) Log Spectral Ratio (H/V)"
    assert "Three Axis" in titles[1] and "δS2S" in titles[1]
    assert "Horizontal" in titles[2] and "δS2S" in titles[2]
    assert "Vertical" in titles[3] and "δS2S" in titles[3]


def test_plot_clustering_results_uses_weighted_kmeans_n_init_50_and_unweighted_physical_plots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Seam 3: Figuras 6-10 ajustam KMeans ponderado com n_init=50 e plotam curvas físicas reais."""
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.cluster import KMeans as RealKMeans

    import generate_figures as gf
    from psa_v2 import prepare_clustering_matrix

    periods = [0.1, 0.2, 0.5, 2.0]
    train_means = {
        rep: pd.DataFrame(
            {
                "STA1": [-0.5, 0.0, 0.4, 0.8],
                "STA2": [0.8, 0.4, 0.0, -0.5],
                "STA3": [-0.2, 0.6, 0.6, -0.2],
                "STA4": [0.1, -0.3, 0.2, 0.5],
                "STA5": [-0.4, -0.1, 0.3, 0.6],
                "STA6": [0.6, 0.2, -0.2, -0.4],
            },
            index=periods,
        )
        for rep in (
            "spectral_means",
            "spectral_coefs",
            "spectral_horiz_means",
            "spectral_vert_means",
        )
    }
    expected_weighted = {
        rep: prepare_clustering_matrix(df).to_numpy()
        for rep, df in train_means.items()
    }
    captured_kmeans: list[dict[str, Any]] = []

    class SpyKMeans(RealKMeans):
        def fit(self, X, y=None, sample_weight=None):
            captured_kmeans.append(
                {"n_init": self.n_init, "X": np.asarray(X, dtype=float).copy()}
            )
            return super().fit(X, y=y, sample_weight=sample_weight)

    monkeypatch.setattr(gf, "KMeans", SpyKMeans)

    fig_axes_data: dict[str, dict[str, Any]] = {}
    orig_savefig = plt.savefig

    def spy_savefig(fname, *args, **kwargs):
        name = Path(fname).name
        if name.startswith("fig_0") or name.startswith("fig_10"):
            fig = plt.gcf()
            axes = fig.get_axes()
            fig_axes_data[name] = {
                "xlabels": [ax.get_xlabel() for ax in axes],
                "ylabels": [ax.get_ylabel() for ax in axes],
                "lines": [
                    (line.get_xdata().copy(), line.get_ydata().copy())
                    for ax in axes
                    for line in ax.get_lines()
                ],
            }
        return orig_savefig(fname, *args, **kwargs)

    monkeypatch.setattr(plt, "savefig", spy_savefig)

    k_values = {rep: 2 for rep in train_means}
    figures_dir = tmp_path / "figures_no_maps"
    gf.plot_clustering_results(
        train_means,
        k_values=k_values,
        cluster_maps=None,
        random_state=42,
        figures_dir=figures_dir,
    )

    # 4 chamadas da Fig 6 + 4 chamadas das Figs 7-10
    assert len(captured_kmeans) == 8
    for call in captured_kmeans:
        assert call["n_init"] == 50
        np.testing.assert_allclose(call["X"], expected_weighted["spectral_means"])

    for fig_name, expected_ylabel in (
        ("fig_07_kmeans_spectral_means.png", "δS2S (ln PSA)"),
        ("fig_08_kmeans_spectral_coefs.png", "ln(H/V)"),
        ("fig_09_kmeans_spectral_horiz_means.png", "δS2S (ln PSA)"),
        ("fig_10_kmeans_spectral_vert_means.png", "δS2S (ln PSA)"),
    ):
        assert (figures_dir / fig_name).is_file()
        meta = fig_axes_data[fig_name]
        assert all(lbl == "Period (s)" for lbl in meta["xlabels"])
        assert meta["ylabels"][0] == expected_ylabel
        for xdata, ydata in meta["lines"]:
            np.testing.assert_allclose(xdata, periods)
            # Curvas físicas não ponderadas preservam valores negativos (sem MinMaxScaler)
            assert np.min(ydata) < 0.0


