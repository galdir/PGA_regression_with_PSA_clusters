"""Verificação de determinismo da preparação compartilhada (contrato PSA v2 / v0005).

Objetivo
--------
Executar ``data_preparation.prepare_data(use_v2=True, cluster_col="all", ...)``
duas vezes com a mesma entrada, configuração e semente experimental, comparando
todos os resultados públicos relevantes para garantir reprodutibilidade rigorosa.

Pré-requisitos e entradas
-------------------------
- Dependências instaladas (``pandas``, ``numpy``, ``scikit-learn``, ``scipy``
  com solver MILP HiGHS em ``scipy.optimize.milp`` e ``tensorflow`` para
  ``set_global_seeds``).
- Catálogo PGA (padrão: ``config.RAW_EARTHQUAKES_PGA_PATH``) e publicação PSA v2
  explicitamente selecionada (padrão: ``config.DEFAULT_PSA_V2_DIR`` =
  ``publicacoes_psa/v0005``). Os insumos permanecem intactos (somente leitura).

Como executar (primeiro uso)
----------------------------
Linha de comando (usa configuração e caminhos padrão de ``config.py``):

.. code-block:: bash

    python test_determinism.py

Uso programático em testes controlados (sem alterar os insumos copiados):

.. code-block:: python

    from test_determinism import run_determinism_tests

    summary = run_determinism_tests(
        pga_path="path/to/earthquakes_pga.csv",
        psa_v2_dir="path/to/pub_v2",
        prep_config={"target_test_ratio": 0.2, "lof_n_neighbors": 3, "k_values": {...}},
        random_state=42,
    )

Saída esperada e tratamento de falhas
-------------------------------------
- Em caso de equivalência total, imprime o resumo das comparações e retorna
  ``{"status": "passed", ...}`` (código de saída ``0`` na CLI).
- Compara ``eligible_df``, ``train_pre_lof_df``, ``train_df``, ``test_df``,
  ``exclusions_df``, ``split_info``, ``profiles``, ``support_counts``,
  ``cluster_maps`` e ``diagnostics``.
- **Falha efetiva**: qualquer divergência propaga ``AssertionError`` sem captura
  silenciosa, encerrando o processo CLI com código diferente de zero.

Interpretação e limites metodológicos
-------------------------------------
- A aprovação confirma que a preparação v0005 (amostra elegível com
  ``gcmt_mw``, split estratificado por ``gcmt_mw`` e ``seismic_id`` em estações
  conhecidas ``known_stations_mw_stratified_v3`` com cobertura dos extremos
  globais de ``gcmt_mw`` no treino pré-LOF em escopo de interpolação em
  magnitude, histórico pré-LOF, perfis espectrais ``ln(H/V)`` e ``δS2S`` na
  faixa nominal ``[0.1, 2.0]`` s, clusterização ``KMeans`` ponderada em
  ``sqrt(Delta ln T)`` sem ``MinMaxScaler`` com ``n_init=50`` e mapas
  ``station_key -> cluster_id`` compatíveis com os contratos ``v5``) é
  determinística para a mesma entrada, configuração e semente. Consulte o guia
  canônico em ``data_preparation.py``.
- **Revisões metodológicas ainda separadas**: este teste não avalia
  extrapolação fora da faixa de ``gcmt_mw`` observada no treino, não demonstra
  estabilidade entre múltiplos splits, não valida a reprodutibilidade ou
  correção da validação interna por fold de tuning, não altera o
  pré-processamento interno da DNN e não demonstra generalização para estações
  nunca observadas.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

import config
from data_preparation import format_preparation_summary, prepare_data
from main import set_global_seeds
from psa_v2 import PreparedData


def _assert_optional_frame_equal(
    field_name: str,
    left: pd.DataFrame | None,
    right: pd.DataFrame | None,
) -> None:
    """Compara dois DataFrames opcionais e propaga AssertionError contextualizado."""
    if (left is None) != (right is None):
        raise AssertionError(
            f"Determinismo falhou em '{field_name}': presença divergente entre execuções."
        )
    if left is not None and right is not None:
        try:
            pd.testing.assert_frame_equal(left, right)
        except AssertionError as exc:
            raise AssertionError(
                f"Determinismo falhou em '{field_name}': {exc}"
            ) from exc


def _assert_frame_dict_equal(
    field_name: str,
    left: dict[str, pd.DataFrame] | None,
    right: dict[str, pd.DataFrame] | None,
) -> None:
    """Compara dicionários de DataFrames opcionais por chave e conteúdo exato."""
    if (left is None) != (right is None):
        raise AssertionError(
            f"Determinismo falhou em '{field_name}': presença divergente entre execuções."
        )
    if left is None or right is None:
        return
    if set(left.keys()) != set(right.keys()):
        raise AssertionError(
            f"Determinismo falhou em '{field_name}': chaves divergentes "
            f"{sorted(left.keys())} != {sorted(right.keys())}."
        )
    for key in sorted(left.keys()):
        try:
            pd.testing.assert_frame_equal(left[key], right[key])
        except AssertionError as exc:
            raise AssertionError(
                f"Determinismo falhou em '{field_name}[{key!r}]': {exc}"
            ) from exc


def _assert_float64_vector_equal(context_label: str, left: Any, right: Any) -> None:
    """Compara dois vetores numéricos com igualdade exata em float64."""
    l_arr = np.asarray(left, dtype=np.float64)
    r_arr = np.asarray(right, dtype=np.float64)
    if not np.array_equal(l_arr, r_arr):
        raise AssertionError(
            f"Determinismo falhou em '{context_label}': "
            f"valores float64 divergiram ({l_arr.tolist()} != {r_arr.tolist()})."
        )


def _assert_site_encoding_maps_equal(
    left: dict[str, dict[str, int | list[float] | str]] | None,
    right: dict[str, dict[str, int | list[float] | str]] | None,
) -> None:
    """Compara site_encoding_maps com igualdade exata em float64 para vetores contínuos."""
    if (left is None) != (right is None):
        raise AssertionError(
            "Determinismo falhou em 'site_encoding_maps': presença divergente entre execuções."
        )
    if left is None or right is None:
        return
    if set(left.keys()) != set(right.keys()):
        raise AssertionError(
            "Determinismo falhou em 'site_encoding_maps': variantes divergentes "
            f"{sorted(left.keys())} != {sorted(right.keys())}."
        )
    for variant_id in sorted(left.keys()):
        l_map = left[variant_id]
        r_map = right[variant_id]
        if set(l_map.keys()) != set(r_map.keys()):
            raise AssertionError(
                f"Determinismo falhou em 'site_encoding_maps[{variant_id!r}]': estações divergentes."
            )
        for station in sorted(l_map.keys()):
            l_val = l_map[station]
            r_val = r_map[station]
            if isinstance(l_val, (list, tuple, np.ndarray)) or isinstance(
                r_val, (list, tuple, np.ndarray)
            ):
                if not (
                    isinstance(l_val, (list, tuple, np.ndarray))
                    and isinstance(r_val, (list, tuple, np.ndarray))
                ):
                    raise AssertionError(
                        f"Determinismo falhou em 'site_encoding_maps[{variant_id!r}][{station!r}]': "
                        "tipo divergente."
                    )
                _assert_float64_vector_equal(
                    f"site_encoding_maps[{variant_id!r}][{station!r}]",
                    l_val,
                    r_val,
                )
            elif l_val != r_val:
                raise AssertionError(
                    f"Determinismo falhou em 'site_encoding_maps[{variant_id!r}][{station!r}]': "
                    f"{l_val!r} != {r_val!r}."
                )


def _assert_wpca_explained_variance_equal(
    left: dict[str, list[float]] | None,
    right: dict[str, list[float]] | None,
) -> None:
    """Compara wpca_explained_variance com igualdade exata em float64."""
    if (left is None) != (right is None):
        raise AssertionError(
            "Determinismo falhou em 'wpca_explained_variance': presença divergente entre execuções."
        )
    if left is None or right is None:
        return
    if set(left.keys()) != set(right.keys()):
        raise AssertionError(
            "Determinismo falhou em 'wpca_explained_variance': perfis divergentes "
            f"{sorted(left.keys())} != {sorted(right.keys())}."
        )
    for rep in sorted(left.keys()):
        _assert_float64_vector_equal(
            f"wpca_explained_variance[{rep!r}]",
            left[rep],
            right[rep],
        )


def _assert_prepared_equal(first: PreparedData, second: PreparedData) -> None:
    """Verifica equivalência completa dos resultados públicos de PreparedData."""
    _assert_optional_frame_equal("eligible_df", first.eligible_df, second.eligible_df)
    _assert_optional_frame_equal(
        "train_pre_lof_df", first.train_pre_lof_df, second.train_pre_lof_df
    )
    _assert_optional_frame_equal("train_df", first.train_df, second.train_df)
    _assert_optional_frame_equal("test_df", first.test_df, second.test_df)
    _assert_optional_frame_equal(
        "exclusions_df", first.exclusions_df, second.exclusions_df
    )

    if first.split_info != second.split_info:
        raise AssertionError(
            "Determinismo falhou em 'split_info': partição ou métricas do split divergiram."
        )

    _assert_frame_dict_equal("profiles", first.profiles, second.profiles)
    _assert_optional_frame_equal(
        "support_counts", first.support_counts, second.support_counts
    )

    if first.cluster_maps != second.cluster_maps:
        raise AssertionError(
            "Determinismo falhou em 'cluster_maps': mapas station_key -> cluster_id divergiram."
        )

    if first.site_encoding_specs != second.site_encoding_specs:
        raise AssertionError(
            "Determinismo falhou em 'site_encoding_specs': especificações das variantes divergiram."
        )

    _assert_site_encoding_maps_equal(first.site_encoding_maps, second.site_encoding_maps)
    _assert_wpca_explained_variance_equal(
        first.wpca_explained_variance, second.wpca_explained_variance
    )
    _assert_optional_frame_equal(
        "soil_class_audit_df", first.soil_class_audit_df, second.soil_class_audit_df
    )

    if first.diagnostics != second.diagnostics:
        raise AssertionError(
            "Determinismo falhou em 'diagnostics': metadados, hashes ou contagens divergiram."
        )


def run_determinism_tests(
    *,
    pga_path: str | Path | None = None,
    psa_v2_dir: str | Path | None = None,
    prep_config: dict[str, Any] | None = None,
    random_state: int | None = None,
    cluster_col: str | None = "all",
    prepare_fn: Callable[..., PreparedData] = prepare_data,
) -> dict[str, Any]:
    """Executa ``prepare_data(use_v2=True, ...)`` duas vezes e exige equivalência exata.

    Retorna ``{"status": "passed", "publication_version": ..., "protocol_id": ...,
    "random_state": ..., "counts": ...}`` em caso de sucesso. Propaga
    ``AssertionError`` em qualquer divergência; não captura erros para imprimir
    e continuar com sucesso.
    """
    resolved_seed = config.RANDOM_STATE if random_state is None else random_state
    print("Iniciando verificação de determinismo da preparação v0005...")

    prepare_kwargs: dict[str, Any] = {
        "cluster_col": cluster_col,
        "pga_path": str(pga_path) if pga_path is not None else None,
        "psa_v2_dir": str(psa_v2_dir) if psa_v2_dir is not None else None,
        "random_state": resolved_seed,
        "use_v2": True,
        "prep_config": prep_config,
    }

    print(f"-> Execução 1 (random_state={resolved_seed})...")
    set_global_seeds(resolved_seed)
    first = prepare_fn(**prepare_kwargs)

    print(f"-> Execução 2 (random_state={resolved_seed})...")
    set_global_seeds(resolved_seed)
    second = prepare_fn(**prepare_kwargs)

    print("-> Comparando resultados públicos (amostra, split, perfis, mapas e diagnósticos)...")
    _assert_prepared_equal(first, second)
    print(format_preparation_summary(first))

    counts = first.diagnostics.get("counts", {})
    pub_version = first.diagnostics.get("publication_version")
    protocol_id = first.split_info.get("protocol_id") if first.split_info else None
    print(
        f"SUCESSO: preparação v2 ({pub_version}, protocolo={protocol_id}) 100% determinística "
        f"para cluster_col={cluster_col!r} e random_state={resolved_seed}."
    )
    return {
        "status": "passed",
        "publication_version": pub_version,
        "protocol_id": protocol_id,
        "random_state": resolved_seed,
        "counts": counts,
    }


if __name__ == "__main__":
    run_determinism_tests()
