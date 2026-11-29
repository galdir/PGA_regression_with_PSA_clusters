"""Testes de integração do notebook e da verificação de determinismo (v0005)."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

from test_v0005_clustering import _build_custom_v2_fixture
from test_v0005_preparation import _make_pga_row


def _make_determinism_fixture(tmp_path: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Cria publicação v2 controlada pequena para verificar determinismo."""
    periods = [0.1, 0.5, 1.0, 2.0]
    pga_rows = [
        _make_pga_row("EV1/STA1_01", "EV1", "STA1", "STA1_01", pga=10.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=6.6),
        _make_pga_row("EV1/STA2_01", "EV1", "STA2", "STA2_01", pga=11.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=6.6),
        _make_pga_row("EV1/STA3_01", "EV1", "STA3", "STA3_01", pga=12.0, magnitude=5.5, magnitude_type="Ms", gcmt_mw=6.6),
        _make_pga_row("EV2/STA1_01", "EV2", "STA1", "STA1_01", pga=13.0, magnitude=5.6, magnitude_type="Ms", gcmt_mw=6.7),
        _make_pga_row("EV2/STA2_01", "EV2", "STA2", "STA2_01", pga=14.0, magnitude=5.6, magnitude_type="Ms", gcmt_mw=6.7),
        _make_pga_row("EV2/STA3_01", "EV2", "STA3", "STA3_01", pga=14.5, magnitude=5.6, magnitude_type="Ms", gcmt_mw=6.7),
        _make_pga_row("EV4/STA1_01", "EV4", "STA1", "STA1_01", pga=15.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.8),
        _make_pga_row("EV4/STA2_01", "EV4", "STA2", "STA2_01", pga=16.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.8),
        _make_pga_row("EV4/STA3_01", "EV4", "STA3", "STA3_01", pga=17.0, magnitude=5.8, magnitude_type="Ms", gcmt_mw=6.8),
        _make_pga_row("EV3/STA1_01", "EV3", "STA1", "STA1_01", pga=18.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=6.9),
        _make_pga_row("EV3/STA2_01", "EV3", "STA2", "STA2_01", pga=19.0, magnitude=5.9, magnitude_type="Ms", gcmt_mw=6.9),
    ]
    spectra: dict[str, list[float]] = {}
    for row in pga_rows:
        record_id = row["record_id"]
        if row["station_key"] == "STA1":
            spectra[f"{record_id}::V"] = [1.0, 2.0, 4.0, 8.0]
            spectra[f"{record_id}::H1"] = [2.0, 4.0, 8.0, 16.0]
            spectra[f"{record_id}::H2"] = [2.0, 4.0, 8.0, 16.0]
        elif row["station_key"] == "STA2":
            spectra[f"{record_id}::V"] = [8.0, 4.0, 2.0, 1.0]
            spectra[f"{record_id}::H1"] = [16.0, 8.0, 4.0, 2.0]
            spectra[f"{record_id}::H2"] = [16.0, 8.0, 4.0, 2.0]
        else:
            spectra[f"{record_id}::V"] = [1.0, 5.0, 5.0, 1.0]
            spectra[f"{record_id}::H1"] = [1.0, 10.0, 10.0, 1.0]
            spectra[f"{record_id}::H2"] = [1.0, 10.0, 10.0, 1.0]

    pga_path, psa_dir = _build_custom_v2_fixture(
        tmp_path / "pub",
        pga_rows=pga_rows,
        periods=periods,
        spectra_by_series=spectra,
    )
    cfg = {
        "test_event_count": 1,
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


def test_determinism_seam1_passes_for_equivalent_v2_runs(tmp_path: Path):
    """Seam 1: run_determinism_tests valida preparação v2 equivalente com mesma entrada, config e semente."""
    import test_determinism

    pga_path, psa_dir, cfg = _make_determinism_fixture(tmp_path)
    result = test_determinism.run_determinism_tests(
        pga_path=str(pga_path),
        psa_v2_dir=str(psa_dir),
        prep_config=cfg,
        random_state=42,
    )
    assert result["status"] == "passed"
    assert result["publication_version"] == "v0005"


def test_determinism_seam1_propagates_failure_on_divergence_and_nonzero_exit(
    tmp_path: Path,
):
    """Seam 1: divergência entre execuções propaga AssertionError e falha o processo CLI."""
    from data_preparation import prepare_data
    import test_determinism

    pga_path, psa_dir, cfg = _make_determinism_fixture(tmp_path)
    call_count = {"n": 0}

    def divergent_prepare(**kwargs: Any):
        call_count["n"] += 1
        prepared = prepare_data(**kwargs)
        if call_count["n"] == 2:
            first_rep = next(iter(prepared.cluster_maps))
            mutated_maps = {k: dict(v) for k, v in prepared.cluster_maps.items()}
            first_station = next(iter(mutated_maps[first_rep]))
            mutated_maps[first_rep][first_station] = mutated_maps[first_rep][first_station] + 1
            return replace(prepared, cluster_maps=mutated_maps)
        return prepared

    with pytest.raises(AssertionError, match="cluster_maps|Determinismo"):
        test_determinism.run_determinism_tests(
            pga_path=str(pga_path),
            psa_v2_dir=str(psa_dir),
            prep_config=cfg,
            random_state=42,
            prepare_fn=divergent_prepare,
        )

    # Verifica que o processo CLI também termina com código diferente de zero em divergência
    repo_root = Path(__file__).resolve().parent.parent
    probe = (
        "from dataclasses import replace; "
        "import test_determinism; "
        "from data_preparation import prepare_data; "
        "calls = {'n': 0}; "
        "def divergent_prepare(**kwargs): "
        "  calls['n'] += 1; res = prepare_data(**kwargs); "
        "  if calls['n'] == 2: "
        "    df = res.test_df.copy(); df.iloc[0, df.columns.get_loc('peak_ground_acceleration')] += 1.0; "
        "    return replace(res, test_df=df); "
        "  return res; "
        "test_determinism.run_determinism_tests("
        f"pga_path={str(pga_path)!r}, psa_v2_dir={str(psa_dir)!r}, "
        f"prep_config={cfg!r}, random_state=42, prepare_fn=divergent_prepare)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0


def test_notebook_seam2_has_no_legacy_preparation_or_stale_outputs():
    """Seam 2: main.ipynb usa contrato v0005, limpa saídas antigas e marca histórico."""
    nb_path = Path(__file__).resolve().parent.parent / "main.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    markdown_cells = [c for c in nb["cells"] if c.get("cell_type") == "markdown"]

    # Saídas antigas removidas
    assert all(len(c.get("outputs", [])) == 0 for c in code_cells)
    assert all(c.get("execution_count") is None for c in code_cells)

    all_code = "\n".join("".join(c.get("source", [])) for c in code_cells)
    all_markdown = "\n".join("".join(c.get("source", [])) for c in markdown_cells)

    # Identificação clara de saídas históricas e limites metodológicos
    assert "históric" in all_markdown.lower()
    assert "v0005" in all_markdown

    # Sem preparação legada duplicada ou referências antigas
    forbidden = [
        "load_pga_data",
        "load_psa_data",
        "get_common_records",
        "split_train_test_by_earthquake",
        "split_psa_columns",
        "calculate_psa_means",
        "generate_clusters",
        "add_clusters",
        "earthquakes_psa",
        "NUM_ATTRIBUTES",
        "earthquake_id",
        "station_earthquakeid",
    ]
    for token in forbidden:
        assert token not in all_code, f"Token legado encontrado em main.ipynb: {token}"

    # Contrato v0005 compartilhado e contexto persistido
    required = [
        "prepare_data",
        "use_v2=True",
        "V2_MODEL_NUM_FEATURES",
        "ANALYSIS_MAGNITUDE_COLUMN",
        "seismic_id",
        "build_experiment_context",
        "save_experiment_context",
        "load_experiment_context",
        "assign_clusters_from_context",
        "save_pipelines",
        "experiment_context=",
        "GroupShuffleSplit",
    ]
    for token in required:
        assert token in all_code, f"Token v0005 ausente em main.ipynb: {token}"


def test_notebook_seam2_executes_preparation_and_context_with_surrogate_training(
    tmp_path: Path,
):
    """Seam 2: executa células de preparação e contexto do notebook com treino substituto."""
    from evaluation import load_pipelines, save_pipelines

    nb_path = Path(__file__).resolve().parent.parent / "main.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = ["".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4

    pga_path, psa_dir, cfg = _make_determinism_fixture(tmp_path)
    results_dir = tmp_path / "results"
    pipelines_dir = tmp_path / "pipelines"
    context_dir = tmp_path / "context"

    namespace: dict[str, Any] = {
        "display": lambda *args, **kwargs: None,
        "PGA_PATH": str(pga_path),
        "PSA_V2_DIR": str(psa_dir),
        "PREP_CONFIG": cfg,
        "RESULTS_DIR": results_dir,
        "TRAINED_PIPELINES_DIR": pipelines_dir,
        "CONTEXT_DIR": context_dir,
    }

    # Executa apenas células de imports, preparação compartilhada e persistência/reuso de contexto
    # (as células de treinamento completo são substituídas por DummyRegressor abaixo).
    prep_cells = [
        src
        for src in code_cells
        if "model_experiment(" not in src
        and "train_evaluate_dnn(" not in src
        and "plot_regression_scatter(" not in src
        and "save_experiments_results(" not in src
    ]
    for src in prep_cells:
        if "def train_evaluate_dnn(" in src:
            continue
        exec(compile(src, "main.ipynb", "exec"), namespace)

    prepared = namespace["prepared"]
    loaded_context = namespace["loaded_context"]
    df_train_clean = namespace["df_train_clean"]
    df_test = namespace["df_test"]

    assert prepared.diagnostics["publication_version"] == "v0005"
    assert set(df_train_clean["seismic_id"]).isdisjoint(set(df_test["seismic_id"]))
    assert loaded_context.context_hash == namespace["experiment_context"].context_hash
    assert "V2_MODEL_NUM_FEATURES" in dir(namespace["config"])

    # Substituição da etapa de treinamento por treinador substituto leve vinculado ao contexto
    preprocessor = namespace["get_preprocessor"](
        num_attributes=namespace["config"].V2_MODEL_NUM_FEATURES,
        cat_attributes=["clusters_spectral_coefs"],
    )
    surrogate_pipe = Pipeline([("preprocessor", preprocessor), ("model", DummyRegressor(strategy="mean"))])
    surrogate_pipe.fit(df_train_clean, df_train_clean["peak_ground_acceleration"])
    save_pipelines(
        {"Surrogate with PSA clusters_spectral_coefs": surrogate_pipe},
        str(pipelines_dir),
        experiment_context=loaded_context,
    )
    reloaded = load_pipelines(
        str(pipelines_dir),
        experiment_context=loaded_context,
        require_binding=True,
    )
    assert "Surrogate with PSA clusters_spectral_coefs" in reloaded
