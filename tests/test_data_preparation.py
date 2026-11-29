"""Testes públicos para o isolamento da preparação de dados compartilhada."""

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_preparation import prepare_data


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def controlled_legacy_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    """Cria fixtures CSV controladas no formato legado (5 eventos x 5 estações)."""
    events = [
        ("2020-01-01", "10:00:00", "20200101100000"),
        ("2020-02-01", "11:00:00", "20200201110000"),
        ("2020-03-01", "12:00:00", "20200301120000"),
        ("2020-04-01", "13:00:00", "20200401130000"),
        ("2020-05-01", "14:00:00", "20200501140000"),
    ]
    stations = ["STA1", "STA2", "STA3", "STA4", "STA5"]

    pga_rows = []
    psa_data: dict[str, list[float]] = {"period(s)": [0.1, 0.5, 1.0, 2.0]}

    rng = np.random.default_rng(123)
    for eq_idx, (date_str, time_str, eq_id) in enumerate(events):
        for st_idx, station in enumerate(stations):
            pga_val = 5.0 + eq_idx * 2.0 + st_idx * 1.5
            pga_rows.append(
                {
                    "station_key": station,
                    "date": date_str,
                    "time": time_str,
                    "magnitude": 6.2 + 0.1 * eq_idx,
                    "calculated_epicentral_distance": 50.0 + 10.0 * st_idx,
                    "depth": 12.0 + eq_idx,
                    "calculated_incidence_angle": 10.0 + st_idx * 2.0,
                    "calculated_hypocentral_distance": 52.0 + 10.0 * st_idx,
                    "source_off_shore": int(eq_idx % 2 == 0),
                    "peak_ground_acceleration": pga_val,
                }
            )
            base_spectrum = np.array([1.0, 2.0, 1.5, 0.5]) * (
                1.0 + 0.2 * st_idx + 0.05 * eq_idx
            )
            jitter = rng.uniform(0.95, 1.05, size=4)
            psa_data[f"{station}-{eq_id}_001-V"] = (
                base_spectrum * 0.6 * jitter
            ).tolist()
            psa_data[f"{station}-{eq_id}_001-EW"] = (
                base_spectrum * 1.1 * jitter
            ).tolist()
            psa_data[f"{station}-{eq_id}_001-NS"] = (
                base_spectrum * 1.2 * jitter
            ).tolist()

    pga_path = tmp_path / "pga_fixture.csv"
    psa_path = tmp_path / "psa_fixture.csv"
    pd.DataFrame(pga_rows).to_csv(pga_path, index=False)
    pd.DataFrame(psa_data).to_csv(psa_path, index=False)
    return pga_path, psa_path


def test_prepare_data_runs_without_modeling_and_preserves_inputs(
    controlled_legacy_fixtures: tuple[Path, Path],
):
    """prepare_data executa sem módulos de modelagem/CLI e preserva os arquivos de entrada."""
    pga_path, psa_path = controlled_legacy_fixtures
    pga_hash_before = _sha256(pga_path)
    psa_hash_before = _sha256(psa_path)

    df_train, df_test = prepare_data(
        cluster_col=None,
        pga_path=str(pga_path),
        psa_path=str(psa_path),
    )

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "from data_preparation import prepare_data; "
                f"prepare_data(cluster_col=None, pga_path={str(pga_path)!r}, psa_path={str(psa_path)!r}); "
                "assert 'modeling' not in sys.modules; "
                "assert 'tensorflow' not in sys.modules; "
                "assert 'run_tuning' not in sys.modules"
            ),
        ],
        check=True,
    )

    assert len(df_train) == 19
    assert len(df_test) == 5
    assert df_train["earthquake_id"].nunique() == 4
    assert df_test["earthquake_id"].nunique() == 1
    assert set(df_train["earthquake_id"]).isdisjoint(set(df_test["earthquake_id"]))
    np.testing.assert_allclose(
        df_train["log_incidence_angle"].to_numpy(),
        np.log(df_train["calculated_incidence_angle"].to_numpy()),
    )
    assert "magnitude_cat" in df_train.columns
    assert _sha256(pga_path) == pga_hash_before
    assert _sha256(psa_path) == psa_hash_before


def test_prepare_data_applies_requested_cluster_deterministically(
    controlled_legacy_fixtures: tuple[Path, Path],
):
    """Seleção de cluster solicitada é aplicada de forma determinística em treino e teste."""
    pga_path, psa_path = controlled_legacy_fixtures

    df_train_1, df_test_1 = prepare_data(
        cluster_col="clusters_spectral_means",
        pga_path=str(pga_path),
        psa_path=str(psa_path),
        random_state=42,
    )
    df_train_2, df_test_2 = prepare_data(
        cluster_col="clusters_spectral_means",
        pga_path=str(pga_path),
        psa_path=str(psa_path),
        random_state=42,
    )

    pd.testing.assert_frame_equal(df_train_1, df_train_2)
    pd.testing.assert_frame_equal(df_test_1, df_test_2)
    assert "clusters_spectral_means" in df_train_1.columns
    assert "clusters_spectral_means" in df_test_1.columns
    assert df_train_1["clusters_spectral_means"].notna().all()
    assert df_test_1["clusters_spectral_means"].notna().all()
    assert set(df_train_1["clusters_spectral_means"]).issubset({0, 1, 2, 3})
    assert set(df_test_1["clusters_spectral_means"]).issubset({0, 1, 2, 3})


def test_prepare_data_rejects_unknown_cluster_column(
    controlled_legacy_fixtures: tuple[Path, Path],
):
    """Coluna de cluster inválida falha explicitamente sem fallback silencioso."""
    pga_path, psa_path = controlled_legacy_fixtures

    with pytest.raises(KeyError):
        prepare_data(
            cluster_col="clusters_inexistente",
            pga_path=str(pga_path),
            psa_path=str(psa_path),
        )
