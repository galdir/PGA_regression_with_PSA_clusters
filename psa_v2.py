"""Carregamento, validação local e preparação pré-split do contrato PSA v2 (v0005).

Este módulo implementa a leitura autossuficiente da publicação PSA v2 e do
Catálogo PGA sem depender do repositório de origem nem de módulos de modelagem.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import config
from known_station_split import (
    MAGNITUDE_ENVELOPE_POLICY,
    MAGNITUDE_STRATA,
    SPLIT_PROTOCOL_ID,
    SPLIT_PROTOCOL_VERSION,
    assign_magnitude_stratum,
    split_events_known_stations,
)
from preprocessing import remove_outliers

REQUIRED_PSA_ARTIFACTS: dict[str, str] = {
    "manifest": "psa_manifest.json",
    "execution_report": "execution_report.json",
    "records": "psa_records.csv",
    "series": "psa_series.csv",
    "invalid_periods": "psa_invalid_periods.csv",
    "matrix": "psa_spectra.csv",
}

EXPECTED_COMPONENT_ROLES = ("V", "H1", "H2")
SUPPORTED_INVALID_REASON_CODES = frozenset({"temporal_resolution", "tail_sensitive"})
V2_PERIOD_RANGE: tuple[float, float] = (0.1, 2.0)
V2_KMEANS_N_INIT = 50
V2_PROFILE_METHOD = "log_hv_and_gmpe_ols_s2s_v1"
V2_PERIOD_WEIGHTING = "sqrt_delta_log_period"
V2_SCALING_POLICY = "none"
WPCA_N_COMPONENTS_POLICY = "match_optimal_k"
WPCA_SIGN_POLICY = "max_abs_loading_positive"
EXPERIMENT_CONTEXT_SCHEMA_VERSION = "psa_v2_experiment_context_v7"
EXPERIMENT_CONTEXT_FILENAME = "experiment_context.json"

REP_PROFILE_METHODS: dict[str, str] = {
    "spectral_coefs": "log_hv_geometric_mean",
    "spectral_means": "gmpe_ols_s2s_residual",
    "spectral_horiz_means": "gmpe_ols_s2s_residual",
}
S2S_REPRESENTATIONS: frozenset[str] = frozenset(
    {
        "spectral_means",
        "spectral_horiz_means",
    }
)

CLUSTER_COL_TO_REP: dict[str, str] = {
    "clusters_spectral_coefs": "spectral_coefs",
    "clusters_spectral_means": "spectral_means",
    "clusters_spectral_horiz_means": "spectral_horiz_means",
}
REP_TO_CLUSTER_COL: dict[str, str] = {
    rep: col for col, rep in CLUSTER_COL_TO_REP.items()
}
ALL_REPRESENTATIONS: tuple[str, ...] = tuple(CLUSTER_COL_TO_REP.values())
SITE_ENCODING_MODES: tuple[str, ...] = ("hard_kmeans", "kmeans_dist", "wpca")
VARIANT_ID_TO_REP_MODE: dict[str, tuple[str, str]] = {
    **{f"clusters_{rep}": (rep, "hard_kmeans") for rep in ALL_REPRESENTATIONS},
    **{f"kmeans_dist_{rep}": (rep, "kmeans_dist") for rep in ALL_REPRESENTATIONS},
    **{f"wpca_{rep}": (rep, "wpca") for rep in ALL_REPRESENTATIONS},
}

SOIL_CLASS_VARIANT_ID = "soil_class"
SOIL_CLASS_REPRESENTATION = "reported_soil"
REPORTED_SOIL_TAXONOMY_VERSION = "reported_soil_4class_v1"
REPORTED_SOIL_CONSOLIDATION_POLICY = "pre_split_station_monotonic_v1"
REPORTED_SOIL_MISSING_VALUE_POLICY = (
    "tolerate_as_header_omission_map_to_unclassified_or_generic"
)
REPORTED_SOIL_MACROCLASSES: tuple[str, ...] = (
    "rock",
    "stiff_transition",
    "soft_alluvial",
    "unclassified_or_generic",
)
REPORTED_SOIL_EXPLICIT_UNKNOWN_LABELS: frozenset[str] = frozenset(
    {"?", "NO CLASIFICADO"}
)
REPORTED_SOIL_TYPE_TO_CLASS: dict[str, str] = {
    # rock (13 rótulos)
    "ROCA": "rock",
    "ROCA BASALTICA": "rock",
    "BASALTO": "rock",
    "GRANITO": "rock",
    "GRANITE": "rock",
    "ROCA GRANITICA": "rock",
    "ROCA SEDIMENTARIA": "rock",
    "ROCA METAMORFICA": "rock",
    "ROCA (CONO VOLCANICO)": "rock",
    "ROCA, CANTERA": "rock",
    "TRAVERTINO": "rock",
    "ROCA FRACTURADA": "rock",
    "GRANITO ALTERADO": "rock",
    # stiff_transition (10 rótulos)
    "SUELO DURO": "stiff_transition",
    "ZONA DE TRANSICION": "stiff_transition",
    "ARCILLA COMPACTA": "stiff_transition",
    "RELLENO SEMICOMPACTADO": "stiff_transition",
    "MEDIANA COMPRESIBILIDAD": "stiff_transition",
    "DEPOSITO BARRA": "stiff_transition",
    "LIMO ARENOSO": "stiff_transition",
    "ARENA LIMOSA": "stiff_transition",
    "ARENA - LIMO - ARCILLA": "stiff_transition",
    "ARENA-LIMO-ARCILLA": "stiff_transition",
    # soft_alluvial (8 rótulos)
    "ARCILLA": "soft_alluvial",
    "ALUVIAL": "soft_alluvial",
    "SUELO ALUVIAL": "soft_alluvial",
    "SUELO BLANDO": "soft_alluvial",
    "BLANDO": "soft_alluvial",
    "TERRENO BLANDO": "soft_alluvial",
    "ZONA DE LAGO": "soft_alluvial",
    "COMPRESIBLE": "soft_alluvial",
    # unclassified_or_generic (6 rótulos explícitos + string vazia; NaN mapeado na função)
    "SUELO": "unclassified_or_generic",
    "TERRENO LIBRE": "unclassified_or_generic",
    "ESTRUCTURA": "unclassified_or_generic",
    "MONUMENTO ARQUEOLOGICO": "unclassified_or_generic",
    "?": "unclassified_or_generic",
    "NO CLASIFICADO": "unclassified_or_generic",
    "": "unclassified_or_generic",
}
CANONICAL_SITE_VARIANT_IDS: tuple[str, ...] = tuple(VARIANT_ID_TO_REP_MODE.keys()) + (
    SOIL_CLASS_VARIANT_ID,
)

# O snapshot v0005 publicado possui campos de tamanho autorreferentes em
# execution_report.json (artifact_sizes/storage_budget) gravados após o cálculo
# de artifact_hashes['execution_report']; registramos o par exato observado
# para não aceitar adulterações nem rejeitar o snapshot copiado intacto.
_KNOWN_V0005_REPORT_CANONICAL_SHA256 = (
    "32bcd634e29d429a889837c478cfe32b5d68261e7ef1cc2237659c0c6563f14a"
)
_KNOWN_V0005_REPORT_RECORDED_SHA256 = (
    "be7b522099cde436177b9b3b58f4ad7fb953d3c02aec8441a73acad0bfb79460"
)


@dataclass(frozen=True)
class PsaV2Bundle:
    """Artefatos validados de uma publicação PSA v2."""

    psa_dir: Path
    version: str
    manifest: dict[str, Any]
    execution_report: dict[str, Any]
    records_df: pd.DataFrame
    series_df: pd.DataFrame
    invalid_periods_df: pd.DataFrame
    spectra_df: pd.DataFrame
    artifact_hashes: dict[str, str]


@dataclass(frozen=True)
class SiteEncodingSpec:
    """Especificação imutável de uma variante de Codificação espectral de estação."""

    variant_id: str
    encoding_mode: str
    representation: str
    feature_cols: tuple[str, ...]
    is_categorical: bool


SOIL_CLASS_SPEC = SiteEncodingSpec(
    variant_id=SOIL_CLASS_VARIANT_ID,
    encoding_mode=SOIL_CLASS_VARIANT_ID,
    representation=SOIL_CLASS_REPRESENTATION,
    feature_cols=(SOIL_CLASS_VARIANT_ID,),
    is_categorical=True,
)


def build_site_encoding_spec(
    representation: str,
    encoding_mode: str,
    k: int,
) -> SiteEncodingSpec:
    """Constrói a especificação imutável canônica para uma combinação perfil × modo.

    Parâmetros
    ----------
    representation:
        Nome de um dos perfis espectrais ativos (``spectral_coefs``,
        ``spectral_means`` ou ``spectral_horiz_means``).
    encoding_mode:
        Modo de codificação em ``SITE_ENCODING_MODES`` (``hard_kmeans``,
        ``kmeans_dist`` ou ``wpca``).
    k:
        Quantidade de clusters (para K-Means) ou componentes principais (para wPCA).

    Retorno
    -------
    SiteEncodingSpec
        Especificação com ``variant_id``, ``feature_cols`` ordenadas
        (``clusters_<rep>``, ``kmdist_<rep>_c0..c{K-1}`` ou ``wpca_<rep>_pc0..pc{K-1}``)
        e ``is_categorical``.

    Exceções
    --------
    ValueError
        Se ``representation``, ``encoding_mode`` ou ``k < 1`` forem inválidos.
    """
    if representation not in REP_TO_CLUSTER_COL:
        raise ValueError(f"Representação espectral desconhecida: {representation!r}.")
    if encoding_mode not in SITE_ENCODING_MODES:
        raise ValueError(f"Modo de codificação espectral desconhecido: {encoding_mode!r}.")
    if int(k) < 1:
        raise ValueError(f"K deve ser >= 1; recebido {k}.")
    k_int = int(k)
    if encoding_mode == "hard_kmeans":
        variant_id = f"clusters_{representation}"
        return SiteEncodingSpec(
            variant_id=variant_id,
            encoding_mode=encoding_mode,
            representation=representation,
            feature_cols=(variant_id,),
            is_categorical=True,
        )
    if encoding_mode == "kmeans_dist":
        variant_id = f"kmeans_dist_{representation}"
        feature_cols = tuple(f"kmdist_{representation}_c{i}" for i in range(k_int))
        return SiteEncodingSpec(
            variant_id=variant_id,
            encoding_mode=encoding_mode,
            representation=representation,
            feature_cols=feature_cols,
            is_categorical=False,
        )
    variant_id = f"wpca_{representation}"
    feature_cols = tuple(f"wpca_{representation}_pc{i}" for i in range(k_int))
    return SiteEncodingSpec(
        variant_id=variant_id,
        encoding_mode=encoding_mode,
        representation=representation,
        feature_cols=feature_cols,
        is_categorical=False,
    )


@dataclass(frozen=True)
class PreparedData:
    """Resultado estruturado e inspecionável da preparação v2/v0005."""

    eligible_df: pd.DataFrame
    catalog_df: pd.DataFrame
    psa_bundle: PsaV2Bundle
    exclusions_df: pd.DataFrame
    diagnostics: dict[str, Any]
    train_pre_lof_df: pd.DataFrame | None = None
    train_df: pd.DataFrame | None = None
    test_df: pd.DataFrame | None = None
    split_info: dict[str, Any] | None = None
    profiles: dict[str, pd.DataFrame] | None = None
    support_counts: pd.DataFrame | None = None
    cluster_maps: dict[str, dict[str, int]] | None = None
    site_encoding_specs: dict[str, SiteEncodingSpec] | None = None
    site_encoding_maps: dict[str, dict[str, int | list[float] | str]] | None = None
    wpca_explained_variance: dict[str, list[float]] | None = None
    soil_class_audit_df: pd.DataFrame | None = None


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_json_sha256(payload: dict[str, Any]) -> str:
    without_hashes = {k: v for k, v in payload.items() if k != "artifact_hashes"}
    encoded = json.dumps(
        without_hashes,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _find_duplicates(values: list[str]) -> list[str]:
    seen: set[str] = set()
    dups: list[str] = []
    for item in values:
        if item in seen and item not in dups:
            dups.append(item)
        seen.add(item)
    return dups


def _validate_non_empty_strings(
    df: pd.DataFrame, columns: list[str], table_name: str
) -> None:
    for col in columns:
        if col not in df.columns:
            raise ValueError(f"Coluna obrigatória ausente em {table_name}: '{col}'.")
        series = df[col]
        invalid_mask = series.isna() | (series.astype(str).str.strip() == "")
        if invalid_mask.any():
            bad_rows = df.index[invalid_mask].tolist()[:5]
            raise ValueError(
                f"Identidade ou campo obrigatório vazio em {table_name}.{col} "
                f"(linhas: {bad_rows})."
            )


def _validate_unique_column(df: pd.DataFrame, col: str, table_name: str) -> None:
    dups = _find_duplicates(df[col].astype(str).tolist())
    if dups:
        raise ValueError(
            f"Identidades duplicadas em {table_name}.{col}: {dups[:5]}."
        )


def _read_csv_header(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            return next(reader)
        except StopIteration as exc:
            raise ValueError(f"Arquivo CSV vazio: {path}.") from exc


def _validate_json_artifacts(
    psa_dir: Path, manifest: dict[str, Any], report: dict[str, Any]
) -> dict[str, str]:
    if manifest.get("psa_schema") != "psa-v2":
        raise ValueError(
            f"Esquema inválido em psa_manifest.json: {manifest.get('psa_schema')!r}."
        )
    if report.get("schema") != "psa-execution-report-v2":
        raise ValueError(
            f"Esquema inválido em execution_report.json: {report.get('schema')!r}."
        )
    if report.get("psa_schema") != "psa-v2":
        raise ValueError(
            f"psa_schema inválido em execution_report.json: {report.get('psa_schema')!r}."
        )
    if report.get("status") != "published":
        raise ValueError(
            f"Publicação PSA não está publicada (status={report.get('status')!r})."
        )

    serialization_policy = report.get("serialization_policy") or {}
    if (
        serialization_policy.get("finite_format") != ".12g"
        or serialization_policy.get("nan") != "NaN"
    ):
        raise ValueError(
            f"Política de serialização incompatível: {serialization_policy!r}."
        )

    manifest_hashes = manifest.get("artifact_hashes")
    report_hashes = report.get("artifact_hashes")
    if not isinstance(manifest_hashes, dict) or manifest_hashes != report_hashes:
        raise ValueError(
            "artifact_hashes diverge entre psa_manifest.json e execution_report.json."
        )

    expected_keys = set(REQUIRED_PSA_ARTIFACTS.keys())
    if set(manifest_hashes.keys()) != expected_keys:
        raise ValueError(
            f"Conjunto de chaves em artifact_hashes inválido: {sorted(manifest_hashes)}."
        )

    if manifest.get("artifact_hash_basis") != report.get("artifact_hash_basis"):
        raise ValueError(
            "artifact_hash_basis diverge entre psa_manifest.json e execution_report.json."
        )
    if manifest.get("publication_counts") != report.get("publication_counts"):
        raise ValueError(
            "publication_counts diverge entre psa_manifest.json e execution_report.json."
        )
    if manifest.get("configuration") != report.get("configuration"):
        raise ValueError(
            "configuration diverge entre psa_manifest.json e execution_report.json."
        )

    # Verifica hashes canônicos dos JSONs e hashes de bytes dos 4 CSVs.
    actual_manifest_hash = _canonical_json_sha256(manifest)
    if actual_manifest_hash != manifest_hashes["manifest"]:
        raise ValueError(
            "Hash canônico de psa_manifest.json não confere com artifact_hashes['manifest']."
        )

    actual_report_hash = _canonical_json_sha256(report)
    recorded_report_hash = manifest_hashes["execution_report"]
    if actual_report_hash != recorded_report_hash:
        is_known_v0005_report = (
            report.get("version") == "v0005"
            and actual_report_hash == _KNOWN_V0005_REPORT_CANONICAL_SHA256
            and recorded_report_hash == _KNOWN_V0005_REPORT_RECORDED_SHA256
        )
        if not is_known_v0005_report:
            raise ValueError(
                "Hash canônico de execution_report.json não confere com "
                "artifact_hashes['execution_report']."
            )

    for key in ("records", "series", "invalid_periods", "matrix"):
        file_path = psa_dir / REQUIRED_PSA_ARTIFACTS[key]
        actual_csv_hash = _sha256_file(file_path)
        if actual_csv_hash != manifest_hashes[key]:
            raise ValueError(
                f"Hash de {REQUIRED_PSA_ARTIFACTS[key]} não confere com "
                f"artifact_hashes[{key!r}]."
            )

    return dict(manifest_hashes)


def _validate_records_and_series_relations(
    manifest: dict[str, Any],
    records_df: pd.DataFrame,
    series_df: pd.DataFrame,
    matrix_header: list[str],
) -> None:
    _validate_non_empty_strings(
        records_df, ["record_id", "seismic_id", "station_key", "file"], "psa_records.csv"
    )
    _validate_unique_column(records_df, "record_id", "psa_records.csv")

    _validate_non_empty_strings(
        series_df, ["series_id", "record_id", "component"], "psa_series.csv"
    )
    _validate_unique_column(series_df, "series_id", "psa_series.csv")

    if not matrix_header or matrix_header[0] != "period_s":
        raise ValueError("Cabeçalho de psa_spectra.csv deve iniciar com 'period_s'.")
    header_dups = _find_duplicates(matrix_header)
    if header_dups:
        raise ValueError(
            f"Colunas duplicadas no cabeçalho de psa_spectra.csv: {header_dups[:5]}."
        )

    # Confere correspondência exata dos registros aceitos entre Manifesto e psa_records.csv.
    manifest_records = manifest.get("records")
    if not isinstance(manifest_records, list):
        raise ValueError("Campo 'records' ausente ou inválido em psa_manifest.json.")

    accepted_entries = [
        entry
        for entry in manifest_records
        if entry.get("status") == "accepted"
    ]
    accepted_ids_list = [str(entry["record_id"]) for entry in accepted_entries]
    accepted_dups = _find_duplicates(accepted_ids_list)
    if accepted_dups:
        raise ValueError(
            f"record_id aceito duplicado em psa_manifest.json: {accepted_dups[:5]}."
        )

    table_ids_list = records_df["record_id"].astype(str).tolist()
    if len(accepted_ids_list) != len(table_ids_list) or set(accepted_ids_list) != set(
        table_ids_list
    ):
        raise ValueError(
            "Conjunto de registros accepted de psa_manifest.json difere de psa_records.csv."
        )

    manifest_by_id = {str(entry["record_id"]): entry for entry in accepted_entries}
    for row in records_df.itertuples(index=False):
        entry = manifest_by_id[str(row.record_id)]
        for field in ("seismic_id", "station_key", "file"):
            if str(getattr(row, field)) != str(entry.get(field)):
                raise ValueError(
                    f"Metadado '{field}' diverge entre psa_manifest.json e psa_records.csv "
                    f"para o registro '{row.record_id}'."
                )

    if len(table_ids_list) != manifest.get("accepted_records"):
        raise ValueError(
            "Contagem de registros em psa_records.csv difere de accepted_records."
        )

    # Confere que cada registro tem exatamente V, H1 e H2 em psa_series.csv.
    if len(series_df) != 3 * len(records_df):
        raise ValueError(
            f"Quantidade de séries ({len(series_df)}) não corresponde a "
            f"3 * registros ({3 * len(records_df)})."
        )

    record_id_set = set(table_ids_list)
    series_record_ids = set(series_df["record_id"].astype(str).tolist())
    if series_record_ids != record_id_set:
        raise ValueError(
            "record_id de psa_series.csv não corresponde exatamente a psa_records.csv."
        )

    for rec_id, group in series_df.groupby("record_id", sort=False):
        comps = group["component"].astype(str).tolist()
        if len(comps) != 3 or sorted(comps) != sorted(EXPECTED_COMPONENT_ROLES):
            raise ValueError(
                f"Registro '{rec_id}' não possui tríade exata V, H1, H2: {comps}."
            )

    # Confere vínculo exato entre psa_series.csv e colunas de psa_spectra.csv.
    series_ids_list = series_df["series_id"].astype(str).tolist()
    matrix_series_cols = matrix_header[1:]
    if len(matrix_series_cols) != len(series_ids_list) or set(
        matrix_series_cols
    ) != set(series_ids_list):
        raise ValueError(
            "Colunas de psa_spectra.csv não correspondem exatamente a psa_series.csv."
        )


def _validate_grid_and_sparse_mask(
    manifest: dict[str, Any],
    invalid_df: pd.DataFrame,
    spectra_df: pd.DataFrame,
) -> None:
    grid = manifest.get("period_grid") or {}
    expected_count = int(grid.get("count", -1))
    if len(spectra_df) != expected_count or expected_count <= 0:
        raise ValueError(
            f"Quantidade de períodos em psa_spectra.csv ({len(spectra_df)}) "
            f"difere de period_grid.count ({expected_count})."
        )
    if int(grid.get("period_index_base", -1)) != 0:
        raise ValueError(
            f"period_index_base não suportado: {grid.get('period_index_base')!r}."
        )

    periods = spectra_df["period_s"].to_numpy(dtype=float)
    if not np.all(np.isfinite(periods)) or np.any(np.diff(periods) <= 0):
        raise ValueError("Grade period_s de psa_spectra.csv não é finita e estritamente crescente.")
    if not np.isclose(periods[0], float(grid["first_period_s"]), rtol=0.0, atol=1e-12):
        raise ValueError("Primeiro período de psa_spectra.csv difere de period_grid.first_period_s.")
    if not np.isclose(periods[-1], float(grid["last_period_s"]), rtol=0.0, atol=1e-12):
        raise ValueError("Último período de psa_spectra.csv difere de period_grid.last_period_s.")

    # Valida psa_invalid_periods.csv
    required_inv_cols = ["series_id", "period_index", "reason_code"]
    if list(invalid_df.columns) != required_inv_cols:
        raise ValueError(
            f"Colunas inválidas em psa_invalid_periods.csv: {list(invalid_df.columns)}."
        )

    series_cols = list(spectra_df.columns[1:])
    series_to_col_idx = {s_id: idx for idx, s_id in enumerate(series_cols)}
    values = spectra_df.iloc[:, 1:].to_numpy(dtype=float)
    nan_rows, nan_cols = np.where(np.isnan(values))

    # Qualquer valor não-NaN precisa ser finito (sem +/-inf).
    non_nan = values[~np.isnan(values)]
    if not np.all(np.isfinite(non_nan)):
        raise ValueError("psa_spectra.csv contém valores infinitos (+/-inf).")

    if len(invalid_df) != len(nan_rows):
        raise ValueError(
            f"Quantidade de entradas em psa_invalid_periods.csv ({len(invalid_df)}) "
            f"difere de células NaN em psa_spectra.csv ({len(nan_rows)})."
        )

    if len(invalid_df) > 0:
        _validate_non_empty_strings(
            invalid_df, ["series_id", "reason_code"], "psa_invalid_periods.csv"
        )
        bad_reasons = set(invalid_df["reason_code"].astype(str)) - SUPPORTED_INVALID_REASON_CODES
        if bad_reasons:
            raise ValueError(
                f"reason_code não suportado em psa_invalid_periods.csv: {sorted(bad_reasons)}."
            )

        invalid_series = invalid_df["series_id"].astype(str).tolist()
        unknown_series = [s for s in invalid_series if s not in series_to_col_idx]
        if unknown_series:
            raise ValueError(
                f"series_id desconhecido em psa_invalid_periods.csv: {unknown_series[:5]}."
            )

        period_idx_series = pd.to_numeric(invalid_df["period_index"], errors="coerce")
        if period_idx_series.isna().any() or (period_idx_series % 1 != 0).any():
            raise ValueError("period_index inválido em psa_invalid_periods.csv.")
        invalid_period_indices = period_idx_series.astype(int).to_numpy()
        if np.any(
            (invalid_period_indices < 0) | (invalid_period_indices >= expected_count)
        ):
            raise ValueError(
                "period_index fora dos limites da grade em psa_invalid_periods.csv."
            )

        invalid_col_indices = np.array(
            [series_to_col_idx[s] for s in invalid_series], dtype=int
        )
        invalid_pairs = list(
            zip(invalid_period_indices.tolist(), invalid_col_indices.tolist())
        )
        if len(set(invalid_pairs)) != len(invalid_pairs):
            raise ValueError(
                "Entradas duplicadas (series_id, period_index) em psa_invalid_periods.csv."
            )

        nan_pairs = set(zip(nan_rows.tolist(), nan_cols.tolist()))
        if set(invalid_pairs) != nan_pairs:
            raise ValueError(
                "Máscara psa_invalid_periods.csv não corresponde exatamente às células NaN "
                "de psa_spectra.csv."
            )

    publication_counts = manifest.get("publication_counts") or {}
    if publication_counts.get("nan_cells") != len(nan_rows):
        raise ValueError("publication_counts.nan_cells diverge das células NaN reais.")
    if publication_counts.get("invalid_period_entries") != len(invalid_df):
        raise ValueError("publication_counts.invalid_period_entries diverge da máscara.")


def load_and_validate_psa_v2(psa_dir: Path) -> PsaV2Bundle:
    """Carrega e valida os seis artefatos obrigatórios de uma publicação PSA v2.

    Parâmetros
    ----------
    psa_dir:
        Diretório contendo ``psa_manifest.json``, ``execution_report.json``,
        ``psa_records.csv``, ``psa_series.csv``, ``psa_invalid_periods.csv`` e
        ``psa_spectra.csv``.

    Retorno
    -------
    PsaV2Bundle
        Estrutura imutável com os artefatos validados e seus hashes SHA-256.

    Exceções
    --------
    FileNotFoundError
        Se o diretório ou qualquer artefato obrigatório não existir.
    ValueError
        Se houver falha de esquema, serialização, hash, identidade, tríade
        ``V``/``H1``/``H2`` ou consistência matriz–máscara.
    """
    if not psa_dir.exists() or not psa_dir.is_dir():
        raise FileNotFoundError(f"Diretório PSA v2 não encontrado: {psa_dir}.")

    missing = [
        fname for fname in REQUIRED_PSA_ARTIFACTS.values() if not (psa_dir / fname).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Artefatos obrigatórios ausentes em {psa_dir}: {missing}."
        )

    manifest = json.loads(
        (psa_dir / REQUIRED_PSA_ARTIFACTS["manifest"]).read_text(encoding="utf-8")
    )
    report = json.loads(
        (psa_dir / REQUIRED_PSA_ARTIFACTS["execution_report"]).read_text(encoding="utf-8")
    )

    artifact_hashes = _validate_json_artifacts(psa_dir, manifest, report)

    str_dtype = str
    records_df = pd.read_csv(
        psa_dir / REQUIRED_PSA_ARTIFACTS["records"],
        dtype={
            "record_id": str_dtype,
            "seismic_id": str_dtype,
            "event_package": str_dtype,
            "station_key": str_dtype,
            "file": str_dtype,
        },
        keep_default_na=True,
    )
    series_df = pd.read_csv(
        psa_dir / REQUIRED_PSA_ARTIFACTS["series"],
        dtype={"series_id": str_dtype, "record_id": str_dtype, "component": str_dtype},
        keep_default_na=True,
    )
    invalid_df = pd.read_csv(
        psa_dir / REQUIRED_PSA_ARTIFACTS["invalid_periods"],
        dtype={"series_id": str_dtype, "reason_code": str_dtype},
        keep_default_na=True,
    )

    matrix_path = psa_dir / REQUIRED_PSA_ARTIFACTS["matrix"]
    matrix_header = _read_csv_header(matrix_path)
    _validate_records_and_series_relations(manifest, records_df, series_df, matrix_header)

    spectra_df = pd.read_csv(matrix_path, dtype=float)
    _validate_grid_and_sparse_mask(manifest, invalid_df, spectra_df)

    return PsaV2Bundle(
        psa_dir=psa_dir,
        version=str(report.get("version") or psa_dir.name),
        manifest=manifest,
        execution_report=report,
        records_df=records_df,
        series_df=series_df,
        invalid_periods_df=invalid_df,
        spectra_df=spectra_df,
        artifact_hashes=artifact_hashes,
    )


def load_and_validate_pga_catalog(pga_path: Path) -> tuple[pd.DataFrame, str]:
    """Carrega o Catálogo PGA e valida suas colunas de identidade.

    Parâmetros
    ----------
    pga_path:
        Caminho do arquivo CSV do Catálogo PGA.

    Retorno
    -------
    tuple[pd.DataFrame, str]
        DataFrame carregado sem alterações e hash SHA-256 dos bytes do arquivo.

    Exceções
    --------
    FileNotFoundError
        Se ``pga_path`` não existir.
    ValueError
        Se ``record_id``, ``seismic_id``, ``station_key`` ou ``file`` estiverem
        ausentes, vazios ou se ``record_id`` estiver duplicado.
    """
    if not pga_path.is_file():
        raise FileNotFoundError(f"Catálogo PGA não encontrado: {pga_path}.")

    pga_hash = _sha256_file(pga_path)
    df = pd.read_csv(
        pga_path,
        dtype={
            "record_id": str,
            "seismic_id": str,
            "station_key": str,
            "file": str,
            "magnitude_type": str,
        },
    )
    _validate_non_empty_strings(
        df, ["record_id", "seismic_id", "station_key", "file"], pga_path.name
    )
    _validate_unique_column(df, "record_id", pga_path.name)
    return df, pga_hash


def link_pga_and_psa(pga_df: pd.DataFrame, psa_bundle: PsaV2Bundle) -> None:
    """Confere o vínculo PGA–PSA por ``record_id`` e os metadados de identidade.

    Verifica que todo ``record_id`` do Catálogo PGA existe em ``psa_records.csv``
    e possui ``seismic_id``, ``station_key`` e ``file`` compatíveis.

    Exceções
    --------
    ValueError
        Se houver ``record_id`` ausente no PSA ou conflito de identidade.
    """
    psa_idx = psa_bundle.records_df.set_index("record_id")
    missing_ids = [
        rid for rid in pga_df["record_id"].astype(str) if rid not in psa_idx.index
    ]
    if missing_ids:
        raise ValueError(
            f"Registros do Catálogo PGA ausentes em psa_records.csv: {missing_ids[:5]}."
        )

    matched = psa_idx.loc[pga_df["record_id"].astype(str)]
    for col in ("seismic_id", "station_key", "file"):
        left = pga_df[col].astype(str).str.strip()
        right = matched[col].astype(str).str.strip()
        if col == "station_key":
            left = left.str.upper()
            right = right.str.upper()
        mismatch_mask = left.to_numpy() != right.to_numpy()
        if np.any(mismatch_mask):
            bad_ids = pga_df.loc[mismatch_mask, "record_id"].tolist()[:5]
            raise ValueError(
                f"Conflito de identidade no vínculo PGA–PSA para '{col}' "
                f"nos registros {bad_ids}."
            )


def validate_mw_coherence_by_event(pga_df: pd.DataFrame) -> None:
    """Valida que ``gcmt_mw`` é coerente dentro de cada Evento (``seismic_id``).

    Eventos inteiramente sem ``gcmt_mw`` finita são permitidos aqui para serem
    excluídos com diagnóstico na etapa de elegibilidade. Mistura de ``gcmt_mw``
    finita e ausente ou valores finitos conflitantes no mesmo ``seismic_id``
    levantam ``ValueError`` identificando o Evento e os registros envolvidos.
    """
    if config.ANALYSIS_MAGNITUDE_COLUMN not in pga_df.columns:
        raise ValueError(
            f"Coluna obrigatória '{config.ANALYSIS_MAGNITUDE_COLUMN}' ausente no Catálogo PGA."
        )

    mw_vals = pd.to_numeric(pga_df[config.ANALYSIS_MAGNITUDE_COLUMN], errors="coerce")
    is_finite_mw = np.isfinite(mw_vals.to_numpy(dtype=float))

    mw_check_df = pd.DataFrame(
        {
            "record_id": pga_df["record_id"].astype(str),
            "seismic_id": pga_df["seismic_id"].astype(str),
            "mw": mw_vals.to_numpy(dtype=float),
            "is_finite": is_finite_mw,
        }
    )

    for seismic_id, group in mw_check_df.groupby("seismic_id", sort=False):
        finite_count = int(group["is_finite"].sum())
        if finite_count == 0:
            continue
        if finite_count < len(group):
            bad_records = group["record_id"].tolist()
            raise ValueError(
                f"Evento '{seismic_id}' mistura gcmt_mw finita e ausente/não finita "
                f"(registros: {bad_records})."
            )
        unique_mws = np.unique(group["mw"].to_numpy(dtype=float))
        if len(unique_mws) > 1:
            bad_records = group["record_id"].tolist()
            raise ValueError(
                f"Evento '{seismic_id}' possui valores conflitantes de gcmt_mw "
                f"{unique_mws.tolist()} (registros: {bad_records})."
            )


def _is_finite_numeric(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.notna().to_numpy()
    numeric = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return np.isfinite(numeric)


def _cut_category(
    series: pd.Series, bins: list[float], labels: list[int]
) -> pd.Series:
    return pd.cut(
        pd.to_numeric(series, errors="raise"),
        bins=bins,
        labels=labels,
    )


def select_eligible_sample(
    pga_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Separa exclusões auditáveis pré-split e constrói a amostra elegível.

    Exige ``gcmt_mw`` finita, atributos finitos em
    ``config.V2_REQUIRED_RAW_FEATURES``, ``depth > 0``,
    ``calculated_hypocentral_distance > 0`` e ``peak_ground_acceleration`` finita
    e positiva. Múltiplos motivos no mesmo ``record_id`` geram uma única linha em
    ``exclusions_df``. Preserva ``magnitude`` e ``magnitude_type`` originais
    intactos.

    Retorno
    -------
    tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]
        ``(eligible_df, exclusions_df, reason_counts)``.

    Exceções
    --------
    ValueError
        Se alguma coluna exigida estiver ausente ou se a amostra elegível ficar vazia.
    """
    required_cols = [
        config.ANALYSIS_MAGNITUDE_COLUMN,
        *config.V2_REQUIRED_RAW_FEATURES,
        "peak_ground_acceleration",
    ]
    missing_cols = [c for c in required_cols if c not in pga_df.columns]
    if missing_cols:
        raise ValueError(
            f"Colunas de atributos exigidas ausentes no Catálogo PGA: {missing_cols}."
        )

    mw_finite = _is_finite_numeric(pga_df[config.ANALYSIS_MAGNITUDE_COLUMN])
    feature_finite_masks = {
        col: _is_finite_numeric(pga_df[col]) for col in config.V2_REQUIRED_RAW_FEATURES
    }
    depth_vals = pd.to_numeric(pga_df["depth"], errors="coerce").to_numpy(dtype=float)
    depth_positive = np.isfinite(depth_vals) & (depth_vals > 0.0)
    hypo_vals = pd.to_numeric(
        pga_df["calculated_hypocentral_distance"], errors="coerce"
    ).to_numpy(dtype=float)
    hypo_positive = np.isfinite(hypo_vals) & (hypo_vals > 0.0)

    pga_vals = pd.to_numeric(
        pga_df["peak_ground_acceleration"], errors="coerce"
    ).to_numpy(dtype=float)
    pga_valid = np.isfinite(pga_vals) & (pga_vals > 0.0)

    exclusion_rows: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}
    eligible_mask = np.ones(len(pga_df), dtype=bool)

    for idx in range(len(pga_df)):
        reasons: list[str] = []
        fields: list[str] = []

        if not mw_finite[idx]:
            reasons.append("missing_or_nonfinite_gcmt_mw")
            fields.append(config.ANALYSIS_MAGNITUDE_COLUMN)

        missing_req = [
            col for col, ok in feature_finite_masks.items() if not ok[idx]
        ]
        if missing_req:
            reasons.append("nonfinite_required_feature")
            fields.extend(missing_req)

        if feature_finite_masks["depth"][idx] and not depth_positive[idx]:
            reasons.append("nonpositive_depth")
            fields.append("depth")

        if (
            feature_finite_masks["calculated_hypocentral_distance"][idx]
            and not hypo_positive[idx]
        ):
            reasons.append("nonpositive_hypocentral_distance")
            fields.append("calculated_hypocentral_distance")

        if not pga_valid[idx]:
            reasons.append("nonfinite_or_nonpositive_pga")
            fields.append("peak_ground_acceleration")

        if reasons:
            eligible_mask[idx] = False
            for r in reasons:
                reason_counts[r] = reason_counts.get(r, 0) + 1
            row = pga_df.iloc[idx]
            exclusion_rows.append(
                {
                    "record_id": str(row["record_id"]),
                    "seismic_id": str(row["seismic_id"]),
                    "station_key": str(row["station_key"]),
                    "file": str(row["file"]),
                    "reasons": tuple(reasons),
                    "fields": tuple(dict.fromkeys(fields)),
                }
            )

    exclusions_df = pd.DataFrame(
        exclusion_rows,
        columns=["record_id", "seismic_id", "station_key", "file", "reasons", "fields"],
    )

    eligible_df = pga_df.loc[eligible_mask].copy().reset_index(drop=True)
    if eligible_df.empty:
        raise ValueError(
            "Nenhum registro permaneceu elegível após as validações e exclusões pré-split."
        )

    # Engenharia de atributos usando gcmt_mw como magnitude da análise e preservando
    # magnitude / magnitude_type originais intactos.
    eligible_df["log_hypocentral_distance"] = np.log(
        pd.to_numeric(
            eligible_df["calculated_hypocentral_distance"], errors="raise"
        ).to_numpy(dtype=float)
    )
    eligible_df["log_depth"] = np.log(
        pd.to_numeric(eligible_df["depth"], errors="raise").to_numpy(dtype=float)
    )
    eligible_df["magnitude_cat"] = _cut_category(
        eligible_df[config.ANALYSIS_MAGNITUDE_COLUMN],
        bins=[0.0, 6.08, 6.5, 7.2, np.inf],
        labels=[1, 2, 3, 4],
    )
    eligible_df["peak_ground_acceleration_cat"] = _cut_category(
        eligible_df["peak_ground_acceleration"],
        bins=[0.0, 2, 4, 6, 10, 18, 30, 80, np.inf],
        labels=[1, 2, 3, 4, 5, 6, 7, 8],
    )
    eligible_df["depth_cat"] = _cut_category(
        eligible_df["depth"],
        bins=[0.0, 10, 16, 30, 46, np.inf],
        labels=[1, 2, 3, 4, 5],
    )

    return eligible_df, exclusions_df, reason_counts


_REMOVED_REPRESENTATION_INPUTS: frozenset[str] = frozenset(
    {
        "spectral_vert_means",
        "clusters_spectral_vert_means",
        "kmeans_dist_spectral_vert_means",
        "wpca_spectral_vert_means",
    }
)


def _reject_removed_representation(value: str) -> None:
    """Levanta ValueError explícito se o identificador referenciar spectral_vert_means."""
    if value in _REMOVED_REPRESENTATION_INPUTS:
        raise ValueError(
            f"Representação espectral removida ({value!r}): "
            "spectral_vert_means não faz parte dos perfis ativos."
        )


def normalize_soil_type_label(raw: Any) -> str | None:
    """Normaliza um rótulo textual bruto de ``soil_type`` para consulta na tabela canônica.

    Aplica normalização Unicode ``NFKC``, colapso de múltiplos espaços e
    conversão para maiúsculas. Valores ausentes (``NaN``/``None``) retornam
    ``None``.
    """
    if pd.isna(raw):
        return None
    normalized = unicodedata.normalize("NFKC", str(raw))
    return " ".join(normalized.split()).upper()


def consolidate_reported_soil_class(
    df: pd.DataFrame,
) -> tuple[dict[str, str], pd.DataFrame]:
    """Consolida e audita a Classe de solo reportada por Chave da estação.

    Ordena os registros deterministicamente por ``(date, time, record_id)``
    (usando o índice original como desempate caso ``record_id`` não esteja
    presente), mapeia cada ``soil_type`` pela tabela exaustiva
    ``REPORTED_SOIL_TYPE_TO_CLASS`` e valida:

    1. cobertura exaustiva (qualquer rótulo fora da tabela levanta ``ValueError``);
    2. unicidade geotécnica (no máximo uma macroclasse válida distinta por
       estação, excluindo ``unclassified_or_generic``);
    3. monotonicidade cronológica para rótulos explícitos ``?`` e
       ``NO CLASIFICADO`` (nenhum pode ocorrer em timestamp ``>=`` ao primeiro
       registro com macroclasse válida). ``NaN`` pontual é tolerado como
       omissão de cabeçalho.

    Retorna ``(station_map, audit_df)``, com ``audit_df`` ordenado por
    ``station_key``.
    """
    required_cols = ("station_key", "soil_type", "date", "time")
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            "Colunas estruturais ausentes para consolidação de 'soil_class': "
            f"{missing_cols}."
        )

    for col in ("station_key", "date", "time"):
        if df[col].isna().any():
            raise ValueError(
                f"Valores nulos não permitidos na coluna estrutural '{col}' "
                "para consolidação de 'soil_class'."
            )
        empty_mask = df[col].astype(str).str.strip() == ""
        if empty_mask.any():
            raise ValueError(
                f"Valores vazios não permitidos na coluna estrutural '{col}' "
                "para consolidação de 'soil_class'."
            )

    work = df.copy()
    work["_station_key"] = work["station_key"].astype(str)
    work["_raw_soil_norm"] = work["soil_type"].map(normalize_soil_type_label)
    work["_is_missing_soil"] = work["_raw_soil_norm"].isna()
    work["_tie_breaker"] = (
        work["record_id"].astype(str)
        if "record_id" in work.columns
        else work.index.astype(str)
    )

    dt_strings = work["date"].astype(str).str.strip() + " " + work["time"].astype(str).str.strip()
    try:
        work["_timestamp"] = pd.to_datetime(dt_strings, format="mixed", errors="raise")
    except Exception as exc:
        raise ValueError(
            f"Falha ao interpretar timestamps ('date' + 'time') para validação de 'soil_class': {exc}"
        ) from exc

    # Validação fail-fast de cobertura exaustiva
    unmapped_stations: dict[str, set[str]] = {}
    mapped_classes: list[str] = []
    for norm_label, st_key in zip(work["_raw_soil_norm"], work["_station_key"]):
        if norm_label is None:
            mapped_classes.append("unclassified_or_generic")
            continue
        macro = REPORTED_SOIL_TYPE_TO_CLASS.get(norm_label)
        if macro is None:
            unmapped_stations.setdefault(norm_label, set()).add(st_key)
            mapped_classes.append("")
        else:
            mapped_classes.append(macro)

    if unmapped_stations:
        details = "; ".join(
            f"{label!r} (estações: {sorted(stations)[:5]})"
            for label, stations in sorted(unmapped_stations.items())
        )
        raise ValueError(
            "Rótulo(s) de 'soil_type' não mapeado(s) na tabela canônica de "
            f"Classe de solo reportada: {details}."
        )

    work["_macroclass"] = mapped_classes
    work = work.sort_values(
        by=["_station_key", "_timestamp", "_tie_breaker"],
        kind="mergesort",
    ).reset_index(drop=True)

    station_map: dict[str, str] = {}
    audit_rows: list[dict[str, Any]] = []

    for st_key, group in work.groupby("_station_key", sort=True):
        valid_classes = sorted(
            {
                cls
                for cls in group["_macroclass"]
                if cls != "unclassified_or_generic"
            }
        )
        if len(valid_classes) > 1:
            raw_seen = sorted(
                {lbl for lbl in group["_raw_soil_norm"] if lbl is not None}
            )
            raise ValueError(
                f"Conflito geotécnico na estação {st_key!r}: múltiplas macroclasses "
                f"válidas distintas encontradas {valid_classes} (rótulos: {raw_seen})."
            )

        explicit_unknown_rows = group[
            group["_raw_soil_norm"].isin(REPORTED_SOIL_EXPLICIT_UNKNOWN_LABELS)
        ]
        had_explicit_unknown_transition = False
        monotonic_transition_verified = True

        if valid_classes:
            consolidated = valid_classes[0]
            valid_rows = group[group["_macroclass"] == consolidated]
            first_valid_ts = valid_rows["_timestamp"].iloc[0]
            first_valid_label = valid_rows["_raw_soil_norm"].iloc[0]

            if not explicit_unknown_rows.empty:
                had_explicit_unknown_transition = True
                violations = explicit_unknown_rows[
                    explicit_unknown_rows["_timestamp"] >= first_valid_ts
                ]
                if not violations.empty:
                    bad_row = violations.iloc[0]
                    raise ValueError(
                        f"Violação de monotonicidade cronológica na estação {st_key!r}: "
                        f"rótulo explícito {bad_row['_raw_soil_norm']!r} em "
                        f"{bad_row['_timestamp']} ocorre em timestamp >= ao primeiro "
                        f"registro válido ({first_valid_label!r} -> {consolidated!r} em "
                        f"{first_valid_ts})."
                    )
        else:
            consolidated = "unclassified_or_generic"

        raw_non_null = sorted(
            {str(lbl) for lbl in group["_raw_soil_norm"] if lbl is not None}
        )
        station_map[str(st_key)] = consolidated
        audit_rows.append(
            {
                "station_key": str(st_key),
                "soil_class": consolidated,
                "n_records": int(len(group)),
                "n_missing_soil_type": int(group["_is_missing_soil"].sum()),
                "raw_soil_types": " | ".join(raw_non_null),
                "valid_macroclasses": " | ".join(valid_classes),
                "had_explicit_unknown_transition": bool(had_explicit_unknown_transition),
                "monotonic_transition_verified": bool(monotonic_transition_verified),
            }
        )

    audit_columns = [
        "station_key",
        "soil_class",
        "n_records",
        "n_missing_soil_type",
        "raw_soil_types",
        "valid_macroclasses",
        "had_explicit_unknown_transition",
        "monotonic_transition_verified",
    ]
    audit_df = pd.DataFrame(audit_rows, columns=audit_columns)
    return station_map, audit_df


def _resolve_include_soil_class(
    cluster_col: str | None,
    cfg: dict[str, Any],
) -> bool:
    """Resolve se a variante baseline ``soil_class`` deve ser preparada."""
    if cluster_col == SOIL_CLASS_VARIANT_ID:
        return True
    if "include_soil_class" in cfg:
        return _require_strict_bool(
            cfg["include_soil_class"], field_name="include_soil_class"
        )
    if (
        cluster_col == "all"
        and cfg.get("representations") is None
        and cfg.get("encoding_modes") is None
    ):
        return True
    return False


def _resolve_requested_representations(
    cluster_col: str | None,
    cfg: dict[str, Any],
) -> list[str]:
    """Resolve quais representações espectrais devem ser construídas na preparação."""
    explicit_reps = cfg.get("representations")
    if explicit_reps is not None:
        if isinstance(explicit_reps, str) or not isinstance(explicit_reps, (list, tuple)):
            raise ValueError("'representations' em prep_config deve ser uma sequência.")
        resolved: list[str] = []
        for item in explicit_reps:
            item_str = str(item)
            _reject_removed_representation(item_str)
            rep = CLUSTER_COL_TO_REP.get(item_str, item_str)
            if rep not in REP_TO_CLUSTER_COL:
                raise ValueError(f"Representação espectral desconhecida: {item!r}.")
            if rep not in resolved:
                resolved.append(rep)
        return resolved

    if cluster_col is None or cluster_col == "none":
        if bool(cfg.get("run_clusters", False)):
            return list(ALL_REPRESENTATIONS)
        return []

    if cluster_col == SOIL_CLASS_VARIANT_ID:
        return []

    if cluster_col == "all":
        return list(ALL_REPRESENTATIONS)

    _reject_removed_representation(cluster_col)

    if cluster_col in VARIANT_ID_TO_REP_MODE:
        return [VARIANT_ID_TO_REP_MODE[cluster_col][0]]

    raise ValueError(f"Coluna de cluster desconhecida: {cluster_col!r}.")


def _resolve_requested_encoding_modes(
    cluster_col: str | None,
    cfg: dict[str, Any],
    requested_reps: list[str],
) -> list[str]:
    """Resolve quais modos de Codificação espectral devem ser gerados."""
    if not requested_reps:
        return []

    explicit_modes = cfg.get("encoding_modes")
    if explicit_modes is not None:
        if (
            isinstance(explicit_modes, str)
            or not isinstance(explicit_modes, (list, tuple))
            or len(explicit_modes) == 0
        ):
            raise ValueError(
                "'encoding_modes' em prep_config deve ser uma sequência não vazia."
            )
        resolved: list[str] = []
        for item in explicit_modes:
            mode = str(item)
            if mode not in SITE_ENCODING_MODES:
                raise ValueError(f"Modo de codificação espectral desconhecido: {item!r}.")
            if mode not in resolved:
                resolved.append(mode)
        if cluster_col in VARIANT_ID_TO_REP_MODE:
            variant_mode = VARIANT_ID_TO_REP_MODE[cluster_col][1]
            if variant_mode not in resolved:
                raise ValueError(
                    f"Variante {cluster_col!r} incompatível com encoding_modes={resolved!r}."
                )
        return resolved

    if cluster_col in VARIANT_ID_TO_REP_MODE:
        return [VARIANT_ID_TO_REP_MODE[cluster_col][1]]

    return list(SITE_ENCODING_MODES)


def _select_analytical_periods(
    spectra_df: pd.DataFrame,
    period_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Seleciona os pontos publicados na faixa nominal inclusiva sem interpolação."""
    if len(period_range) != 2:
        raise ValueError(f"period_range inválido: {period_range!r}.")
    min_p, max_p = float(period_range[0]), float(period_range[1])
    if not np.isfinite(min_p) or not np.isfinite(max_p) or min_p > max_p:
        raise ValueError(f"period_range inválido: {period_range!r}.")

    all_periods = pd.to_numeric(spectra_df["period_s"], errors="raise").to_numpy(dtype=float)
    if len(all_periods) == 0 or not np.all(np.diff(all_periods) > 0):
        raise ValueError("Grade de períodos em psa_spectra.csv deve ser estritamente crescente.")

    mask = (all_periods >= min_p) & (all_periods <= max_p)
    selected_idx = np.flatnonzero(mask)
    if len(selected_idx) == 0:
        raise ValueError(
            f"Nenhum período publicado na faixa nominal [{min_p}, {max_p}] s."
        )
    return selected_idx, all_periods[selected_idx]


def _prepare_masked_series_arrays(
    train_record_ids: set[str],
    psa_bundle: PsaV2Bundle,
    selected_idx: list[int],
) -> tuple[dict[tuple[str, str], str], dict[str, np.ndarray]]:
    """Prepara arrays de PSA na grade selecionada com a máscara esparsa aplicada."""
    series_subset = psa_bundle.series_df[
        psa_bundle.series_df["record_id"].astype(str).isin(train_record_ids)
    ]
    series_lookup: dict[tuple[str, str], str] = {
        (str(row.record_id), str(row.component)): str(row.series_id)
        for row in series_subset.itertuples(index=False)
    }
    train_series_ids = set(series_lookup.values())

    inv_subset = psa_bundle.invalid_periods_df[
        psa_bundle.invalid_periods_df["series_id"].astype(str).isin(train_series_ids)
    ]
    invalid_mask_by_series: dict[str, set[int]] = {}
    for row in inv_subset.itertuples(index=False):
        invalid_mask_by_series.setdefault(str(row.series_id), set()).add(
            int(row.period_index)
        )

    spectra_values_by_series: dict[str, np.ndarray] = {}
    spectra_sub = psa_bundle.spectra_df.iloc[selected_idx]
    for s_id in sorted(train_series_ids):
        raw_vals = pd.to_numeric(spectra_sub[s_id], errors="coerce").to_numpy(
            dtype=float
        )
        masked_positions = invalid_mask_by_series.get(s_id, set())
        if masked_positions:
            is_masked = np.array(
                [int(idx) in masked_positions for idx in selected_idx], dtype=bool
            )
            raw_vals = np.where(is_masked, np.nan, raw_vals)
        spectra_values_by_series[s_id] = raw_vals
    return series_lookup, spectra_values_by_series


def _fit_s2s_residuals_by_period(
    x_cov: np.ndarray,
    valid_trios: np.ndarray,
    y_targets: tuple[np.ndarray, np.ndarray],
    selected_periods: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ajusta OLS com intercepto por período sobre trios válidos e retorna resíduos δS2S.

    Parâmetros
    ----------
    x_cov:
        Matriz ``(n_records, p)`` em ``float64`` das covariáveis GMPE.
    valid_trios:
        Máscara booleana ``(n_records, n_periods)`` indicando trios V/H1/H2 válidos.
    y_targets:
        Tupla posicional ``(y_means, y_horiz)`` de matrizes log-PSA.
    selected_periods:
        Grade de períodos selecionados em segundos.

    Retorno
    -------
    tuple[np.ndarray, np.ndarray]
        Matrizes de resíduos ``(resid_means, resid_horiz)`` com ``0.0``
        nas células fora de ``valid_trios``.

    Exceções
    --------
    ValueError
        Se algum período tiver menos que ``p + 1`` trios válidos ou entradas/resultados
        não finitos na OLS.
    """
    min_valid = len(config.V2_MODEL_NUM_FEATURES) + 1
    y_means, y_horiz = y_targets
    resid_means = np.zeros_like(y_means, dtype=np.float64)
    resid_horiz = np.zeros_like(y_horiz, dtype=np.float64)

    for j, period_s in enumerate(selected_periods):
        valid_rows = valid_trios[:, j]
        n_valid = int(np.sum(valid_rows))
        if n_valid < min_valid:
            raise ValueError(
                f"Suporte insuficiente para ajuste OLS no período {float(period_s)} s: "
                f"{n_valid} registros válidos (mínimo {min_valid})."
            )
        x_j = np.column_stack([np.ones(n_valid, dtype=np.float64), x_cov[valid_rows]])
        if not np.all(np.isfinite(x_j)):
            raise ValueError(
                f"Covariáveis GMPE não finitas no período {float(period_s)} s para ajuste OLS."
            )
        y_j = np.column_stack(
            [y_means[valid_rows, j], y_horiz[valid_rows, j]]
        )
        if not np.all(np.isfinite(y_j)):
            raise ValueError(
                f"Valores log-PSA não finitos no período {float(period_s)} s para ajuste OLS."
            )
        # Solução de norma mínima aceita posto reduzido preservando projeção e resíduos únicos.
        beta, _, _, _ = np.linalg.lstsq(x_j, y_j, rcond=None)
        res_j = y_j - x_j @ beta
        if not (np.all(np.isfinite(beta)) and np.all(np.isfinite(res_j))):
            raise ValueError(
                f"Resultado não finito no ajuste OLS do período {float(period_s)} s."
            )
        resid_means[valid_rows, j] = res_j[:, 0]
        resid_horiz[valid_rows, j] = res_j[:, 1]

    return resid_means, resid_horiz


def build_training_spectral_profiles(
    train_pre_lof_df: pd.DataFrame,
    psa_bundle: PsaV2Bundle,
    *,
    period_range: tuple[float, float] = V2_PERIOD_RANGE,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Constrói os três perfis espectrais de estação usando apenas o treino pré-LOF.

    Em cada período da faixa nominal ``period_range`` (sem interpolação), apenas
    Registros de ``train_pre_lof_df`` (ordenados deterministicamente por ``record_id``)
    com os três componentes (V, H1, H2) simultaneamente válidos pela máscara esparsa
    e finitos contribuem para ``spectral_coefs`` (média de ln(sqrt(H1*H2)/V)) e para
    os resíduos δS2S via OLS contra ``V2_MODEL_NUM_FEATURES`` (``spectral_means`` e
    ``spectral_horiz_means``).

    Validações em precedência estrita: (1) falta completa de suporte por estação e
    período (``support == 0``), (2) positividade estrita (> 0) em trios válidos,
    e (3) suficiência e finitude da OLS por período (>= p + 1 registros válidos).
    """
    if train_pre_lof_df.empty:
        raise ValueError("Histórico de treino pré-LOF vazio para construir perfis.")

    ordered_df = (
        train_pre_lof_df.assign(_sort_rid=train_pre_lof_df["record_id"].astype(str))
        .sort_values("_sort_rid", kind="mergesort")
        .drop(columns=["_sort_rid"])
        .reset_index(drop=True)
    )

    selected_idx, selected_periods = _select_analytical_periods(
        psa_bundle.spectra_df, period_range
    )
    record_ids = ordered_df["record_id"].astype(str).tolist()
    station_keys = ordered_df["station_key"].astype(str).to_numpy()
    train_record_ids = set(record_ids)
    series_lookup, spectra_values_by_series = _prepare_masked_series_arrays(
        train_record_ids, psa_bundle, selected_idx
    )

    v_mat = np.vstack(
        [spectra_values_by_series[series_lookup[(rid, "V")]] for rid in record_ids]
    )
    h1_mat = np.vstack(
        [spectra_values_by_series[series_lookup[(rid, "H1")]] for rid in record_ids]
    )
    h2_mat = np.vstack(
        [spectra_values_by_series[series_lookup[(rid, "H2")]] for rid in record_ids]
    )
    valid_trios = np.isfinite(v_mat) & np.isfinite(h1_mat) & np.isfinite(h2_mat)

    stations = sorted(ordered_df["station_key"].astype(str).unique())
    n_periods = len(selected_periods)
    period_index = pd.Index(selected_periods, name="period_s")

    # 1. Precedência: verificar falta completa de suporte antes de positividade e OLS.
    support_data: dict[str, np.ndarray] = {}
    for station in stations:
        station_mask = station_keys == station
        support = valid_trios[station_mask].sum(axis=0).astype(np.int64)
        if np.any(support == 0):
            first_zero = int(np.flatnonzero(support == 0)[0])
            missing_period = float(selected_periods[first_zero])
            raise ValueError(
                f"Falta completa de suporte espectral para a estação '{station}' "
                f"no período {missing_period} s."
            )
        support_data[station] = support

    # 2. Positividade estrita apenas em trios simultaneamente válidos.
    non_pos_mask = valid_trios & ((v_mat <= 0.0) | (h1_mat <= 0.0) | (h2_mat <= 0.0))
    if np.any(non_pos_mask):
        row_idx, col_idx = map(int, np.argwhere(non_pos_mask)[0])
        raise ValueError(
            f"Valor PSA não positivo em trio válido para o registro "
            f"'{record_ids[row_idx]}' (estação '{station_keys[row_idx]}', "
            f"período {float(selected_periods[col_idx])} s)."
        )

    safe_v = np.where(valid_trios, v_mat, 1.0)
    safe_h1 = np.where(valid_trios, h1_mat, 1.0)
    safe_h2 = np.where(valid_trios, h2_mat, 1.0)
    log_v = np.log(safe_v)
    log_h1 = np.log(safe_h1)
    log_h2 = np.log(safe_h2)

    log_hv = 0.5 * (log_h1 + log_h2) - log_v
    y_means = (log_v + log_h1 + log_h2) / 3.0
    y_horiz = 0.5 * (log_h1 + log_h2)

    # 3. OLS por período sobre as covariáveis de V2_MODEL_NUM_FEATURES em float64.
    x_cov = ordered_df[list(config.V2_MODEL_NUM_FEATURES)].astype(np.float64).to_numpy(
        dtype=np.float64
    )
    resid_means, resid_horiz = _fit_s2s_residuals_by_period(
        x_cov, valid_trios, (y_means, y_horiz), selected_periods
    )

    rep_data: dict[str, dict[str, np.ndarray]] = {rep: {} for rep in ALL_REPRESENTATIONS}
    for station in stations:
        station_mask = station_keys == station
        st_valid = valid_trios[station_mask]
        st_support = support_data[station]
        rep_data["spectral_coefs"][station] = (
            np.where(st_valid, log_hv[station_mask], 0.0).sum(axis=0) / st_support
        )
        rep_data["spectral_means"][station] = (
            np.where(st_valid, resid_means[station_mask], 0.0).sum(axis=0) / st_support
        )
        rep_data["spectral_horiz_means"][station] = (
            np.where(st_valid, resid_horiz[station_mask], 0.0).sum(axis=0) / st_support
        )

    support_df = pd.DataFrame(support_data, index=period_index, columns=stations)
    profiles = {
        rep: pd.DataFrame(rep_data[rep], index=period_index, columns=stations)
        for rep in ALL_REPRESENTATIONS
    }
    if any(len(df) != n_periods for df in profiles.values()):
        raise RuntimeError("Inconsistência interna no comprimento da grade analítica.")
    return profiles, support_df


def build_clustering_policy() -> dict[str, Any]:
    """Retorna a política canônica de perfis espectrais e clusterização."""
    return {
        "profile_method": V2_PROFILE_METHOD,
        "period_weighting": V2_PERIOD_WEIGHTING,
        "scaling_policy": V2_SCALING_POLICY,
        "n_init": int(V2_KMEANS_N_INIT),
        "s2s_covariates": list(config.V2_MODEL_NUM_FEATURES),
    }


def build_site_encoding_policy(
    *,
    active_representations: Sequence[str] | None = None,
    encoding_modes: Sequence[str] | None = None,
    k_values: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Retorna a política canônica ``site_encoding_policy`` das Codificações espectrais."""
    reps = (
        list(ALL_REPRESENTATIONS)
        if active_representations is None
        else [str(r) for r in active_representations]
    )
    modes = (
        list(SITE_ENCODING_MODES)
        if encoding_modes is None
        else [str(m) for m in encoding_modes]
    )
    k_src = config.OPTIMAL_K_VALUES if k_values is None else k_values
    resolved_k = {rep: int(k_src[rep]) for rep in reps}
    return {
        "active_representations": reps,
        "encoding_modes": modes,
        "k_values": resolved_k,
        "profile_method": V2_PROFILE_METHOD,
        "period_weighting": V2_PERIOD_WEIGHTING,
        "scaling_policy": V2_SCALING_POLICY,
        "n_init": int(V2_KMEANS_N_INIT),
        "s2s_covariates": list(config.V2_MODEL_NUM_FEATURES),
        "wpca_n_components_policy": WPCA_N_COMPONENTS_POLICY,
        "wpca_sign_policy": WPCA_SIGN_POLICY,
    }


def compute_log_period_weights(periods: Any) -> np.ndarray:
    """Calcula pesos sqrt(w_j) proporcionais à largura em ln(T) normalizados para média quadrática 1.

    Parâmetros
    ----------
    periods:
        Sequência unidimensional de períodos em segundos.

    Retorno
    -------
    np.ndarray
        Vetor ``float64`` com ``sqrt(w_j)`` (``[1.0]`` para ``N = 1``).

    Exceções
    --------
    ValueError
        Se a grade for vazia, não unidimensional, não finita, não positiva ou não
        estritamente crescente.
    """
    arr = np.asarray(periods, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("A grade de períodos deve ser não vazia e unidimensional.")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("Todos os períodos devem ser finitos e estritamente positivos.")
    if arr.size > 1 and np.any(np.diff(arr) <= 0.0):
        raise ValueError("A grade de períodos deve ser estritamente crescente.")

    if arr.size == 1:
        return np.array([1.0], dtype=np.float64)

    log_t = np.log(arr)
    # Pontos médios em ln(T) com extrapolação simétrica de meio passo nas extremidades.
    midpoints = 0.5 * (log_t[:-1] + log_t[1:])
    left_edge = log_t[0] - 0.5 * (log_t[1] - log_t[0])
    right_edge = log_t[-1] + 0.5 * (log_t[-1] - log_t[-2])
    edges = np.concatenate(([left_edge], midpoints, [right_edge]))
    delta_log_t = np.diff(edges)
    total_span = float(np.sum(delta_log_t))
    weights_sq = (delta_log_t / total_span) * float(arr.size)
    return np.sqrt(weights_sq)


def prepare_clustering_matrix(profile_df: pd.DataFrame) -> pd.DataFrame:
    """Transpõe perfil (período × estação) para (estação × período) ponderado em sqrt(Delta ln T).

    Não aplica MinMaxScaler nem qualquer reescalonamento individual por estação,
    preservando a amplitude física de ln(H/V) e dos resíduos δS2S.

    Exceções
    --------
    ValueError
        Propagado de ``compute_log_period_weights`` se o índice de períodos for inválido.
    """
    weights = compute_log_period_weights(profile_df.index.to_numpy(dtype=np.float64))
    weighted = profile_df.astype(np.float64).mul(weights, axis=0)
    return weighted.T


def fit_training_kmeans_encodings(
    profiles: dict[str, pd.DataFrame],
    *,
    representations: list[str],
    k_values: dict[str, int],
    random_state: int,
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, list[float]]]]:
    """Ajusta um único KMeans por perfil, produzindo rótulos discretos e distâncias contínuas.

    Parâmetros
    ----------
    profiles:
        Dicionário ``{representation: profile_df}`` construído exclusivamente sobre
        ``train_pre_lof_df``.
    representations:
        Lista de perfis espectrais ativos a ajustar.
    k_values:
        Mapeamento ``{representation: K}`` com o número de clusters por perfil.
    random_state:
        Semente explícita passada a ``KMeans(n_init=50)``.

    Retorno
    -------
    tuple[dict[str, dict[str, int]], dict[str, dict[str, list[float]]]]
        Par ``(cluster_maps, dist_maps)`` onde ``cluster_maps`` mapeia
        ``station_key -> label`` (``int``) e ``dist_maps`` mapeia
        ``station_key -> list[float]`` com as ``K`` distâncias euclidianas aos
        centróides (``kmeans.transform``) no mesmo espaço ponderado em
        ``sqrt(Delta ln T)``.

    Exceções
    --------
    ValueError
        Se ``k < 1`` ou ``k`` exceder a quantidade de estações de treino.
    """
    cluster_maps: dict[str, dict[str, int]] = {}
    dist_maps: dict[str, dict[str, list[float]]] = {}
    for rep in representations:
        df_prof = profiles[rep]
        k = int(k_values[rep])
        n_stations = len(df_prof.columns)
        if k < 1 or k > n_stations:
            raise ValueError(
                f"K inválido ({k}) para '{rep}' com {n_stations} estações de treino."
            )
        df_weighted_t = prepare_clustering_matrix(df_prof)
        kmeans = KMeans(
            n_clusters=k,
            random_state=int(random_state),
            n_init=V2_KMEANS_N_INIT,
        )
        labels = kmeans.fit_predict(df_weighted_t)
        distances = np.asarray(kmeans.transform(df_weighted_t), dtype=np.float64)
        cluster_maps[rep] = {
            str(station): int(label)
            for station, label in zip(df_weighted_t.index, labels)
        }
        dist_maps[rep] = {
            str(station): [float(val) for val in row]
            for station, row in zip(df_weighted_t.index, distances)
        }
    return cluster_maps, dist_maps


def fit_training_wpca_encodings(
    profiles: dict[str, pd.DataFrame],
    *,
    representations: list[str],
    k_values: dict[str, int],
) -> tuple[dict[str, dict[str, list[float]]], dict[str, list[float]]]:
    """Ajusta PCA(svd_solver='full') sobre a matriz ponderada em sqrt(Delta ln T).

    Aplica a convenção determinística de sinal ``max_abs_loading_positive``
    (desempatando pelo menor índice de período).

    Parâmetros
    ----------
    profiles:
        Dicionário ``{representation: profile_df}`` construído exclusivamente sobre
        ``train_pre_lof_df``.
    representations:
        Lista de perfis espectrais ativos a projetar.
    k_values:
        Mapeamento ``{representation: n_components}`` com o número de componentes
        principais por perfil.

    Retorno
    -------
    tuple[dict[str, dict[str, list[float]]], dict[str, list[float]]]
        Par ``(wpca_maps, explained_variance)`` com os escores ``float64`` por
        ``station_key`` e os vetores ``explained_variance_ratio`` por perfil.

    Exceções
    --------
    ValueError
        Se ``n_components < 1`` ou ``n_components > min(n_stations, n_periods)``.
    """
    wpca_maps: dict[str, dict[str, list[float]]] = {}
    explained_variance: dict[str, list[float]] = {}
    for rep in representations:
        df_prof = profiles[rep]
        n_components = int(k_values[rep])
        df_weighted_t = prepare_clustering_matrix(df_prof)
        n_stations, n_periods = df_weighted_t.shape
        max_components = min(n_stations, n_periods)
        if n_components < 1 or n_components > max_components:
            raise ValueError(
                f"n_components inválido ({n_components}) para wPCA de '{rep}': "
                f"esperado 1 <= n_components <= min({n_stations}, {n_periods}) = {max_components}."
            )
        pca = PCA(n_components=n_components, svd_solver="full")
        scores = np.asarray(
            pca.fit_transform(df_weighted_t.to_numpy(dtype=np.float64)),
            dtype=np.float64,
        )
        components = np.asarray(pca.components_, dtype=np.float64)
        for j in range(n_components):
            # np.argmax retorna o menor índice em caso de empate.
            max_idx = int(np.argmax(np.abs(components[j])))
            if components[j, max_idx] < 0.0:
                components[j] *= -1.0
                scores[:, j] *= -1.0
        wpca_maps[rep] = {
            str(station): [float(val) for val in row]
            for station, row in zip(df_weighted_t.index, scores)
        }
        explained_variance[rep] = [
            float(val)
            for val in np.asarray(pca.explained_variance_ratio_, dtype=np.float64)
        ]
    return wpca_maps, explained_variance


def fit_training_cluster_maps(
    profiles: dict[str, pd.DataFrame],
    *,
    representations: list[str],
    k_values: dict[str, int],
    random_state: int,
) -> dict[str, dict[str, int]]:
    """Ajusta KMeans ponderado em sqrt(Delta ln T) somente sobre perfis de treino."""
    cluster_maps, _ = fit_training_kmeans_encodings(
        profiles,
        representations=representations,
        k_values=k_values,
        random_state=random_state,
    )
    return cluster_maps


def apply_site_encoding_map(
    df: pd.DataFrame,
    encoding_map: dict[str, int | list[float] | str],
    spec: SiteEncodingSpec,
) -> pd.DataFrame:
    """Aplica mapa único station_key -> codificação sem descartar linhas nem consultar PSA.

    Parâmetros
    ----------
    df:
        DataFrame contendo a coluna ``station_key``.
    encoding_map:
        Mapa ``station_key -> int`` (para ``hard_kmeans``),
        ``station_key -> str`` (para ``soil_class``) ou
        ``station_key -> list[float]`` (para codificações contínuas).
    spec:
        Especificação da variante com ``feature_cols`` e ``is_categorical``.

    Retorno
    -------
    pd.DataFrame
        Cópia de ``df`` com as colunas de ``spec.feature_cols`` preenchidas
        (``str`` para ``soil_class``, ``int`` para ``hard_kmeans``,
        ``float64`` para codificações contínuas).

    Exceções
    --------
    ValueError
        Se alguma ``station_key`` presente em ``df`` não possuir entrada no mapa
        de treino, ou se o vetor contínuo tiver dimensionalidade incompatível com
        ``spec.feature_cols``.
    """
    stations = df["station_key"].astype(str)
    missing = sorted(set(stations) - set(encoding_map.keys()))
    if missing:
        raise ValueError(
            f"Estação sem codificação de treino em '{spec.variant_id}': {missing[:5]}."
        )
    out = df.copy()
    if spec.is_categorical:
        col = spec.feature_cols[0]
        if spec.encoding_mode == SOIL_CLASS_VARIANT_ID:
            out[col] = stations.map(encoding_map).astype(str)
        else:
            out[col] = stations.map(encoding_map).astype(int)
        return out

    values = np.asarray([encoding_map[st] for st in stations], dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(spec.feature_cols):
        raise ValueError(
            f"Dimensão incompatível para '{spec.variant_id}': esperado "
            f"{len(spec.feature_cols)}, obtido {values.shape}."
        )
    for idx, col in enumerate(spec.feature_cols):
        out[col] = values[:, idx].astype(np.float64)
    return out


def apply_cluster_map(
    df: pd.DataFrame,
    cluster_map: dict[str, int],
    cluster_col: str,
) -> pd.DataFrame:
    """Aplica mapa único station_key -> cluster_id sem descartar linhas nem consultar PSA.

    Levanta ``ValueError`` se alguma ``station_key`` presente em ``df`` não possuir
    rótulo no mapa de treino.
    """
    stations = df["station_key"].astype(str)
    missing = sorted(set(stations) - set(cluster_map.keys()))
    if missing:
        raise ValueError(
            f"Estação sem rótulo de treino em '{cluster_col}': {missing[:5]}."
        )
    out = df.copy()
    out[cluster_col] = stations.map(cluster_map).astype(int)
    return out


def _require_strict_bool(
    value: Any,
    *,
    field_name: str,
    source_name: str | None = None,
) -> bool:
    """Valida que ``value`` é estritamente ``bool`` (rejeita inteiros, strings e ``None``)."""
    if not isinstance(value, bool):
        location = f" em '{source_name}'" if source_name else ""
        raise ValueError(
            f"O campo '{field_name}'{location} deve ser um booleano estrito "
            f"(True ou False); recebido {value!r} ({type(value).__name__})."
        )
    return value


def prepare_v2_population(
    *,
    pga_path: str | Path | None = None,
    psa_v2_dir: str | Path | None = None,
    random_state: int | None = None,
    prep_config: dict[str, Any] | None = None,
    cluster_col: str | None = None,
) -> PreparedData:
    """Executa carregamento, validação, vínculo, elegibilidade e split no contrato v2.

    Parâmetros
    ----------
    pga_path:
        Caminho do Catálogo PGA em CSV. Quando omitido, usa
        ``prep_config['pga_path']`` ou ``config.RAW_EARTHQUAKES_PGA_PATH``.
    psa_v2_dir:
        Diretório da publicação PSA v2. Quando omitido, usa
        ``prep_config['psa_v2_dir']`` ou ``config.DEFAULT_PSA_V2_DIR`` (``v0005``).
    random_state:
        Semente experimental para o desempate determinístico do split
        (padrão: ``prep_config['random_state']`` ou ``config.RANDOM_STATE``).
    prep_config:
        Dicionário opcional de configuração com chaves ``'pga_path'``,
        ``'psa_v2_dir'``, ``'random_state'``, ``'run_split'`` (padrão ``True``),
        ``'target_test_ratio'`` (padrão ``0.2``), ``'use_lof'`` (booleano
        estrito; padrão herdado de ``config.USE_LOF_OUTLIER_REMOVAL = False``,
        ADR 0007),
        ``'lof_n_neighbors'`` (padrão ``200``), ``'run_clusters'``,
        ``'representations'``, ``'k_values'``, ``'period_range'`` (padrão
        ``(0.1, 2.0)``) e ``'excluded_test_event_sets'`` (sequência opcional de
        ``frozenset[str]`` com conjuntos de ``seismic_id`` de teste excluídos
        via *no-good cuts* no MILP).
        A chave legada ``'test_event_count'`` não é aceita neste protocolo e
        produz ``ValueError`` mesmo quando ``run_split=False`` ou seu valor
        é ``None``.
    cluster_col:
        Coluna de cluster solicitada (``None`` ou ``'none'`` para não gerar
        perfis/clusters, uma coluna de ``config.CLUSTER_COLUMNS``, ou ``'all'``
        para gerar todas as quatro representações).

    Retorno
    -------
    PreparedData
        Objeto estruturado com ``eligible_df``, ``catalog_df``, ``psa_bundle``,
        ``exclusions_df``, ``diagnostics`` e, quando ``run_split=True``,
        ``train_pre_lof_df``, ``train_df``, ``test_df`` e ``split_info``. Quando
        perfis e clusters são solicitados, inclui também ``profiles``,
        ``support_counts``, ``cluster_maps`` e ``diagnostics['clustering']``.

    Exceções
    --------
    FileNotFoundError, ValueError, RuntimeError
        Propagadas das etapas de validação dos insumos, vínculo,
        elegibilidade, configuração (incluindo rejeição explícita de
        ``test_event_count``), inviabilidade de estratos ou cobertura de
        estações (``ValueError``), certificação/execução do solver MILP
        (``RuntimeError``) ou construção de perfis e clusters (falta completa de
        suporte espectral, ``K`` inválido, solicitação de clusters com
        ``run_split=False`` ou estação sem mapa).
    """
    cfg = dict(prep_config or {})
    if "test_event_count" in cfg:
        raise ValueError(
            "O parâmetro legado 'test_event_count' foi removido do protocolo "
            f"estratificado '{SPLIT_PROTOCOL_ID}'; a quantidade de Eventos de "
            "teste decorre da otimização lexicográfica por Estrato de magnitude."
        )
    raw_use_lof = cfg["use_lof"] if "use_lof" in cfg else config.USE_LOF_OUTLIER_REMOVAL
    use_lof = _require_strict_bool(raw_use_lof, field_name="use_lof")
    resolved_pga_path = Path(
        pga_path or cfg.get("pga_path") or config.RAW_EARTHQUAKES_PGA_PATH
    )
    resolved_psa_dir = Path(
        psa_v2_dir or cfg.get("psa_v2_dir") or config.DEFAULT_PSA_V2_DIR
    )
    resolved_random_state = (
        cfg.get("random_state", config.RANDOM_STATE)
        if random_state is None
        else random_state
    )
    run_split = bool(cfg.get("run_split", True))
    requested_reps = _resolve_requested_representations(cluster_col, cfg)
    requested_modes = _resolve_requested_encoding_modes(cluster_col, cfg, requested_reps)
    include_soil_class = _resolve_include_soil_class(cluster_col, cfg)
    if requested_reps and not run_split:
        raise ValueError(
            "Construção de perfis espectrais e clusters de treino exige run_split=True."
        )

    psa_bundle = load_and_validate_psa_v2(resolved_psa_dir)
    catalog_df, pga_hash = load_and_validate_pga_catalog(resolved_pga_path)

    link_pga_and_psa(catalog_df, psa_bundle)
    validate_mw_coherence_by_event(catalog_df)

    eligible_df, exclusions_df, reason_counts = select_eligible_sample(catalog_df)

    soil_class_map: dict[str, str] | None = None
    soil_class_audit_df: pd.DataFrame | None = None
    if include_soil_class:
        soil_class_map, soil_class_audit_df = consolidate_reported_soil_class(
            eligible_df
        )

    mw_finite_count = int(
        _is_finite_numeric(catalog_df[config.ANALYSIS_MAGNITUDE_COLUMN]).sum()
    )
    counts: dict[str, Any] = {
        "catalog_records": int(len(catalog_df)),
        "records_with_mw": mw_finite_count,
        "eligible_records": int(len(eligible_df)),
        "eligible_events": int(eligible_df["seismic_id"].nunique()),
        "eligible_stations": int(eligible_df["station_key"].nunique()),
        "excluded_records": int(len(exclusions_df)),
        "excluded_by_reason": reason_counts,
        "psa_accepted_records": int(len(psa_bundle.records_df)),
        "psa_series": int(len(psa_bundle.series_df)),
        "psa_periods": int(len(psa_bundle.spectra_df)),
        "psa_nan_cells": int(len(psa_bundle.invalid_periods_df)),
    }

    train_pre_lof_df: pd.DataFrame | None = None
    train_df: pd.DataFrame | None = None
    test_df: pd.DataFrame | None = None
    split_info: dict[str, Any] | None = None
    profiles: dict[str, pd.DataFrame] | None = None
    support_counts: pd.DataFrame | None = None
    cluster_maps: dict[str, dict[str, int]] | None = None
    site_encoding_specs: dict[str, SiteEncodingSpec] | None = None
    site_encoding_maps: dict[str, dict[str, int | list[float] | str]] | None = None
    wpca_explained_variance: dict[str, list[float]] | None = None
    clustering_diag: dict[str, Any] | None = None

    if run_split:
        target_test_ratio = cfg.get("target_test_ratio", config.V2_TARGET_TEST_RATIO)
        excluded_test_event_sets = cfg.get("excluded_test_event_sets")
        train_pre_lof_df, test_df, split_info = split_events_known_stations(
            eligible_df,
            target_test_ratio=target_test_ratio,
            random_state=resolved_random_state,
            excluded_test_event_sets=excluded_test_event_sets,
        )
        if use_lof and len(train_pre_lof_df) > 1:
            # Limita n_neighbors ao máximo disponível em amostras sintéticas pequenas;
            # na população v0005 (1.317 registros de treino pré-LOF) preserva o padrão de 200.
            configured_neighbors = int(
                cfg.get("lof_n_neighbors", config.V2_LOF_N_NEIGHBORS)
            )
            n_neighbors = min(configured_neighbors, len(train_pre_lof_df) - 1)
            train_df = remove_outliers(
                train_pre_lof_df,
                features=config.V2_OUTLIER_FEATURES,
                n_neighbors=n_neighbors,
            )
        else:
            train_df = train_pre_lof_df.copy().reset_index(drop=True)

        if requested_reps:
            period_range = tuple(cfg.get("period_range", V2_PERIOD_RANGE))
            resolved_k_values = {
                **config.OPTIMAL_K_VALUES,
                **(cfg.get("k_values") or {}),
            }
            all_profiles, support_counts = build_training_spectral_profiles(
                train_pre_lof_df,
                psa_bundle,
                period_range=period_range,
            )
            profiles = {rep: all_profiles[rep] for rep in requested_reps}
            need_kmeans = any(m in requested_modes for m in ("hard_kmeans", "kmeans_dist"))
            need_wpca = "wpca" in requested_modes

            kmeans_labels: dict[str, dict[str, int]] = {}
            dist_maps: dict[str, dict[str, list[float]]] = {}
            if need_kmeans:
                kmeans_labels, dist_maps = fit_training_kmeans_encodings(
                    profiles,
                    representations=requested_reps,
                    k_values=resolved_k_values,
                    random_state=resolved_random_state,
                )
                if "hard_kmeans" in requested_modes:
                    cluster_maps = kmeans_labels

            wpca_maps: dict[str, dict[str, list[float]]] = {}
            if need_wpca:
                wpca_maps, wpca_explained_variance = fit_training_wpca_encodings(
                    profiles,
                    representations=requested_reps,
                    k_values=resolved_k_values,
                )

            site_encoding_specs = {}
            site_encoding_maps = {}
            for rep in requested_reps:
                k_val = int(resolved_k_values[rep])
                for mode in requested_modes:
                    spec = build_site_encoding_spec(rep, mode, k_val)
                    if mode == "hard_kmeans":
                        enc_map: dict[str, int | list[float]] = kmeans_labels[rep]
                    elif mode == "kmeans_dist":
                        enc_map = dist_maps[rep]
                    else:
                        enc_map = wpca_maps[rep]
                    site_encoding_specs[spec.variant_id] = spec
                    site_encoding_maps[spec.variant_id] = enc_map
                    train_df = apply_site_encoding_map(train_df, enc_map, spec)
                    test_df = apply_site_encoding_map(test_df, enc_map, spec)

            clustering_diag = {
                "representations": list(requested_reps),
                "encoding_modes": list(requested_modes),
                "variant_ids": list(site_encoding_specs.keys()),
                "cluster_columns": [
                    REP_TO_CLUSTER_COL[r]
                    for r in requested_reps
                    if "hard_kmeans" in requested_modes
                ],
                "period_range": [float(period_range[0]), float(period_range[1])],
                "period_count": int(len(support_counts)),
                "k_values": {rep: int(resolved_k_values[rep]) for rep in requested_reps},
                "random_state": int(resolved_random_state),
                "n_init": V2_KMEANS_N_INIT,
                "clustering_policy": build_clustering_policy(),
                "history_scope": "train_pre_lof",
                "history_records_count": int(len(train_pre_lof_df)),
                "history_stations_count": int(len(support_counts.columns)),
                "min_trio_support": int(support_counts.to_numpy().min()),
                "max_trio_support": int(support_counts.to_numpy().max()),
            }
            if wpca_explained_variance is not None:
                clustering_diag["wpca_explained_variance"] = wpca_explained_variance

        if include_soil_class and soil_class_map is not None:
            if site_encoding_specs is None:
                site_encoding_specs = {}
            if site_encoding_maps is None:
                site_encoding_maps = {}
            site_encoding_specs[SOIL_CLASS_VARIANT_ID] = SOIL_CLASS_SPEC
            site_encoding_maps[SOIL_CLASS_VARIANT_ID] = soil_class_map
            train_df = apply_site_encoding_map(train_df, soil_class_map, SOIL_CLASS_SPEC)
            test_df = apply_site_encoding_map(test_df, soil_class_map, SOIL_CLASS_SPEC)

        post_lof_strata_series = train_df[config.ANALYSIS_MAGNITUDE_COLUMN].map(
            assign_magnitude_stratum
        )
        post_lof_events_by_stratum = (
            train_df.assign(_stratum=post_lof_strata_series)
            .groupby("_stratum", sort=False)["seismic_id"]
            .nunique()
            .to_dict()
        )
        post_lof_records_by_stratum = post_lof_strata_series.value_counts().to_dict()
        train_post_lof_by_stratum = {
            spec["stratum_id"]: {
                "records": int(post_lof_records_by_stratum.get(spec["stratum_id"], 0)),
                "events": int(post_lof_events_by_stratum.get(spec["stratum_id"], 0)),
            }
            for spec in MAGNITUDE_STRATA
        }

        counts.update(
            {
                "train_pre_lof_records": int(len(train_pre_lof_df)),
                "train_post_lof_records": int(len(train_df)),
                "lof_removed_records": int(len(train_pre_lof_df) - len(train_df)),
                "test_records": int(len(test_df)),
                "train_events": split_info["counts"]["train_events"],
                "test_events": split_info["counts"]["test_events"],
                "train_stations": split_info["counts"]["train_stations"],
                "test_stations": split_info["counts"]["test_stations"],
                "train_post_lof_by_stratum": train_post_lof_by_stratum,
            }
        )

    diagnostics: dict[str, Any] = {
        "publication_version": psa_bundle.version,
        "pga_path": str(resolved_pga_path),
        "psa_dir": str(resolved_psa_dir),
        "analysis_magnitude_column": config.ANALYSIS_MAGNITUDE_COLUMN,
        "input_hashes": {
            "pga_catalog": pga_hash,
            **psa_bundle.artifact_hashes,
        },
        "config": {
            "random_state": int(resolved_random_state),
            "run_split": run_split,
            "target_test_ratio": float(
                cfg.get("target_test_ratio", config.V2_TARGET_TEST_RATIO)
            ),
            "use_lof": use_lof,
            "lof_n_neighbors": int(
                cfg.get("lof_n_neighbors", config.V2_LOF_N_NEIGHBORS)
            ),
            "period_range": [
                float(cfg.get("period_range", V2_PERIOD_RANGE)[0]),
                float(cfg.get("period_range", V2_PERIOD_RANGE)[1]),
            ],
            "representations": list(requested_reps),
            "k_values": {
                rep: int(
                    {**config.OPTIMAL_K_VALUES, **(cfg.get("k_values") or {})}[rep]
                )
                for rep in requested_reps
            },
            "n_init": V2_KMEANS_N_INIT,
            "clustering_policy": build_clustering_policy(),
        },
        "counts": counts,
    }
    if split_info is not None:
        diagnostics["split"] = split_info
    if clustering_diag is not None:
        diagnostics["clustering"] = clustering_diag
    if include_soil_class and soil_class_audit_df is not None:
        diagnostics["reported_soil"] = {
            "taxonomy_version": REPORTED_SOIL_TAXONOMY_VERSION,
            "macroclasses": list(REPORTED_SOIL_MACROCLASSES),
            "station_count": int(len(soil_class_audit_df)),
            "class_counts": {
                str(k): int(v)
                for k, v in soil_class_audit_df["soil_class"]
                .value_counts()
                .sort_index()
                .to_dict()
                .items()
            },
        }

    return PreparedData(
        eligible_df=eligible_df,
        catalog_df=catalog_df,
        psa_bundle=psa_bundle,
        exclusions_df=exclusions_df,
        diagnostics=diagnostics,
        train_pre_lof_df=train_pre_lof_df,
        train_df=train_df,
        test_df=test_df,
        split_info=split_info,
        profiles=profiles,
        support_counts=support_counts,
        cluster_maps=cluster_maps,
        site_encoding_specs=site_encoding_specs,
        site_encoding_maps=site_encoding_maps,
        wpca_explained_variance=wpca_explained_variance,
        soil_class_audit_df=soil_class_audit_df,
    )


@dataclass(frozen=True)
class ExperimentContext:
    """Contexto persistível e reutilizável dos atributos espectrais do experimento."""

    schema_version: str
    context_hash: str
    publication_version: str
    analysis_magnitude_column: str
    model_num_features: list[str]
    outlier_features: list[str]
    site_encoding_policy: dict[str, Any]
    input_hashes: dict[str, str]
    config: dict[str, Any]
    period_grid: list[float]
    history_policy: dict[str, Any]
    split: dict[str, Any]
    representations: dict[str, dict[str, Any]]
    profiles: dict[str, pd.DataFrame]
    support_counts: pd.DataFrame
    cluster_maps: dict[str, dict[str, int]]
    site_encoding_specs: dict[str, SiteEncodingSpec]
    site_encoding_maps: dict[str, dict[str, int | list[float] | str]]
    wpca_explained_variance: dict[str, list[float]] | None = None
    reported_soil_policy: dict[str, Any] | None = None


def build_reported_soil_policy() -> dict[str, Any]:
    """Constrói a política canônica ``reported_soil_policy`` persistida no contrato ``v7``."""
    return {
        "taxonomy_version": REPORTED_SOIL_TAXONOMY_VERSION,
        "macroclasses": list(REPORTED_SOIL_MACROCLASSES),
        "explicit_unknown_labels": sorted(REPORTED_SOIL_EXPLICIT_UNKNOWN_LABELS),
        "mapping": {
            key: REPORTED_SOIL_TYPE_TO_CLASS[key]
            for key in sorted(REPORTED_SOIL_TYPE_TO_CLASS.keys())
        },
        "consolidation_policy": REPORTED_SOIL_CONSOLIDATION_POLICY,
        "missing_value_policy": REPORTED_SOIL_MISSING_VALUE_POLICY,
        "sort_keys": ["date", "time", "record_id"],
        "monotonic_transition_required": True,
        "unique_valid_macroclass_required": True,
    }


def _validate_reported_soil_policy(
    policy: Any,
    *,
    source_name: str = "contexto de experimento",
) -> dict[str, Any]:
    """Valida a integridade canônica de ``reported_soil_policy`` no contrato ``v7``."""
    if not isinstance(policy, dict):
        raise ValueError(
            f"Campo 'reported_soil_policy' inválido em '{source_name}': esperado objeto JSON."
        )
    expected = build_reported_soil_policy()
    missing_keys = sorted(set(expected.keys()) - set(policy.keys()))
    if missing_keys:
        raise ValueError(
            f"Campo 'reported_soil_policy' incompleto em '{source_name}'; "
            f"campos ausentes: {missing_keys}."
        )
    extra_keys = sorted(set(policy.keys()) - set(expected.keys()))
    if extra_keys:
        raise ValueError(
            f"Campo 'reported_soil_policy' contém chaves inesperadas em '{source_name}': "
            f"{extra_keys}."
        )
    for field_name in (
        "taxonomy_version",
        "macroclasses",
        "explicit_unknown_labels",
        "mapping",
        "consolidation_policy",
        "missing_value_policy",
        "sort_keys",
    ):
        if policy.get(field_name) != expected[field_name]:
            raise ValueError(
                f"Campo 'reported_soil_policy.{field_name}' incompatível em '{source_name}': "
                f"{policy.get(field_name)!r} (esperado {expected[field_name]!r})."
            )
    for bool_field in (
        "monotonic_transition_required",
        "unique_valid_macroclass_required",
    ):
        val = _require_strict_bool(
            policy.get(bool_field),
            field_name=f"reported_soil_policy.{bool_field}",
            source_name=source_name,
        )
        if val is not True:
            raise ValueError(
                f"Campo 'reported_soil_policy.{bool_field}' deve ser estritamente True "
                f"em '{source_name}' (recebido {val!r})."
            )
    return expected


def _validate_feature_list(
    value: Any,
    *,
    field_name: str,
    expected: list[str] | None = None,
    source_name: str = "contexto de experimento",
) -> list[str]:
    """Valida lista de atributos não vazia, sem duplicatas e opcionalmente na ordem canônica."""
    if not isinstance(value, list) or not value:
        raise ValueError(
            f"Campo '{field_name}' inválido em '{source_name}': "
            "esperado lista não vazia de strings não vazias."
        )
    normalized: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"Campo '{field_name}' inválido em '{source_name}': "
                f"elemento inválido {item!r}; esperado string não vazia."
            )
        if item in seen:
            raise ValueError(
                f"Campo '{field_name}' inválido em '{source_name}': "
                f"atributo duplicado {item!r}."
            )
        seen.add(item)
        normalized.append(item)

    if expected is not None and normalized != list(expected):
        raise ValueError(
            f"Conjunto/ordem posicional de '{field_name}' incompatível em '{source_name}': "
            f"recebido {normalized!r}, esperado {list(expected)!r}."
        )
    return normalized


def _build_site_encodings_payload(
    *,
    site_encoding_policy: dict[str, Any],
    site_encoding_specs: dict[str, SiteEncodingSpec],
    site_encoding_maps: dict[str, dict[str, int | list[float] | str]],
    wpca_explained_variance: dict[str, list[float]] | None,
) -> dict[str, Any]:
    """Serializa ``site_encoding_specs``, mapas e ``wpca_explained_variance`` para JSON/hash."""
    k_values = site_encoding_policy["k_values"]
    variants_payload: dict[str, dict[str, Any]] = {}
    for vid in sorted(site_encoding_specs.keys()):
        spec = site_encoding_specs[vid]
        raw_map = site_encoding_maps[vid]
        if spec.encoding_mode == SOIL_CLASS_VARIANT_ID:
            clean_map: dict[str, int | list[float] | str] = {
                str(st): str(lbl) for st, lbl in sorted(raw_map.items())
            }
            k_entry: int | None = None
        elif spec.is_categorical:
            clean_map = {
                str(st): int(lbl) for st, lbl in sorted(raw_map.items())
            }
            k_entry = int(k_values[spec.representation])
        else:
            clean_map = {
                str(st): [float(x) for x in vec]
                for st, vec in sorted(raw_map.items())
            }
            k_entry = int(k_values[spec.representation])
        variants_payload[vid] = {
            "variant_id": spec.variant_id,
            "encoding_mode": spec.encoding_mode,
            "representation": spec.representation,
            "feature_cols": list(spec.feature_cols),
            "is_categorical": bool(spec.is_categorical),
            "k": k_entry,
            "map": clean_map,
        }
    wpca_payload = (
        {
            str(rep): [float(v) for v in wpca_explained_variance[rep]]
            for rep in site_encoding_policy["active_representations"]
        }
        if "wpca" in site_encoding_policy["encoding_modes"]
        and wpca_explained_variance is not None
        else None
    )
    return {
        "variants": variants_payload,
        "wpca_explained_variance": wpca_payload,
    }


def _compute_context_hash(
    *,
    schema_version: str,
    publication_version: str,
    analysis_magnitude_column: str,
    model_num_features: list[str],
    outlier_features: list[str],
    site_encoding_policy: dict[str, Any],
    reported_soil_policy: dict[str, Any],
    input_hashes: dict[str, str],
    config_payload: dict[str, Any],
    period_grid: list[float],
    history_policy: dict[str, Any],
    split_payload: dict[str, Any],
    representations_payload: dict[str, dict[str, Any]],
    site_encodings_payload: dict[str, Any],
    support_counts: pd.DataFrame,
    profiles: dict[str, pd.DataFrame],
) -> str:
    payload = {
        "schema_version": schema_version,
        "publication_version": publication_version,
        "analysis_magnitude_column": analysis_magnitude_column,
        "model_num_features": list(model_num_features),
        "outlier_features": list(outlier_features),
        "site_encoding_policy": site_encoding_policy,
        "reported_soil_policy": reported_soil_policy,
        "input_hashes": dict(sorted(input_hashes.items())),
        "config": config_payload,
        "period_grid": [float(p) for p in period_grid],
        "history_policy": history_policy,
        "split": split_payload,
        "representations": {
            rep: {
                k: v
                for k, v in meta.items()
                if k not in {"profile_file", "support_file"}
            }
            for rep, meta in sorted(representations_payload.items())
        },
        "site_encodings": site_encodings_payload,
        "support_counts": {
            "columns": [str(c) for c in support_counts.columns],
            "values": [
                [int(v) for v in row] for row in support_counts.to_numpy()
            ],
        },
        "profiles": {
            rep: {
                "columns": [str(c) for c in profiles[rep].columns],
                "values": [
                    [float(v) for v in row] for row in profiles[rep].to_numpy()
                ],
            }
            for rep in sorted(profiles.keys())
        },
    }
    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _reject_removed_test_event_count(
    config_payload: dict[str, Any] | None,
    split_payload: dict[str, Any] | None,
) -> None:
    """Rejeita a chave legada ``test_event_count`` antes ou depois do hash."""
    if isinstance(config_payload, dict) and "test_event_count" in config_payload:
        raise ValueError(
            "Configuração incompatível: 'test_event_count' foi removido do protocolo "
            f"estratificado '{SPLIT_PROTOCOL_ID}' e não é permitido no contexto."
        )
    if isinstance(split_payload, dict) and (
        "test_event_count" in split_payload
        or (
            isinstance(split_payload.get("split_info"), dict)
            and "test_event_count" in split_payload["split_info"]
        )
    ):
        raise ValueError(
            "Metadados de split incompatíveis: 'test_event_count' foi removido do "
            f"protocolo estratificado '{SPLIT_PROTOCOL_ID}'."
        )


def _is_finite_non_bool_number(value: Any) -> bool:
    """Retorna True apenas para ``int``/``float`` finito e não-booleano."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _validate_event_id_list(
    raw_ids: Any,
    *,
    field_name: str,
    allow_empty: bool = False,
) -> list[str]:
    """Valida lista de ``seismic_id`` sem vazios nem duplicatas."""
    if not isinstance(raw_ids, list):
        raise ValueError(
            f"Campo '{field_name}' inválido: esperado lista de identificadores sísmicos."
        )
    if not allow_empty and not raw_ids:
        raise ValueError(f"Campo '{field_name}' não pode ser vazio.")
    seen: set[str] = set()
    for item in raw_ids:
        if not isinstance(item, str) or item == "":
            raise ValueError(
                f"Campo '{field_name}' contém identificador inválido: {item!r}."
            )
        if item in seen:
            raise ValueError(
                f"Campo '{field_name}' contém identificador duplicado: {item!r}."
            )
        seen.add(item)
    return list(raw_ids)


def _validate_magnitude_envelope(
    envelope: Any,
    *,
    analysis_magnitude_column: str,
    train_events: set[str],
    test_events: set[str],
) -> None:
    """Valida política, faixas finitas e coerência de extremos em ``magnitude_envelope``."""
    if not isinstance(envelope, dict):
        raise ValueError(
            "Campo 'split.split_info.magnitude_envelope' deve ser um objeto JSON."
        )
    if envelope.get("policy") != MAGNITUDE_ENVELOPE_POLICY:
        raise ValueError(
            "Política de envelope de magnitude incompatível: "
            f"{envelope.get('policy')!r} (esperado {MAGNITUDE_ENVELOPE_POLICY!r})."
        )
    if envelope.get("magnitude_column") != analysis_magnitude_column:
        raise ValueError(
            "Coluna de magnitude em 'magnitude_envelope' divergente do contexto: "
            f"{envelope.get('magnitude_column')!r} (esperado {analysis_magnitude_column!r})."
        )

    numeric_keys = (
        "eligible_min_mw",
        "train_pre_lof_min_mw",
        "test_min_mw",
        "test_max_mw",
        "train_pre_lof_max_mw",
        "eligible_max_mw",
    )
    values: dict[str, float] = {}
    for key in numeric_keys:
        raw_val = envelope.get(key)
        if not _is_finite_non_bool_number(raw_val):
            raise ValueError(
                f"Campo 'magnitude_envelope.{key}' deve ser número finito não-booleano; "
                f"recebido {raw_val!r}."
            )
        values[key] = float(raw_val)

    elig_min = values["eligible_min_mw"]
    train_min = values["train_pre_lof_min_mw"]
    test_min = values["test_min_mw"]
    test_max = values["test_max_mw"]
    train_max = values["train_pre_lof_max_mw"]
    elig_max = values["eligible_max_mw"]

    if not (elig_min == train_min <= test_min <= test_max <= train_max == elig_max):
        raise ValueError(
            "Faixas inválidas em 'magnitude_envelope': esperado "
            "eligible_min_mw == train_pre_lof_min_mw <= test_min_mw <= "
            "test_max_mw <= train_pre_lof_max_mw == eligible_max_mw; "
            f"recebido ({elig_min}, {train_min}, {test_min}, {test_max}, {train_max}, {elig_max})."
        )

    min_ids = _validate_event_id_list(
        envelope.get("min_event_ids"),
        field_name="magnitude_envelope.min_event_ids",
        allow_empty=False,
    )
    max_ids = _validate_event_id_list(
        envelope.get("max_event_ids"),
        field_name="magnitude_envelope.max_event_ids",
        allow_empty=False,
    )

    all_events = train_events | test_events
    min_set = set(min_ids)
    max_set = set(max_ids)
    if not min_set.issubset(all_events) or not max_set.issubset(all_events):
        raise ValueError(
            "Identificadores em 'magnitude_envelope' devem pertencer aos Eventos "
            "de treino ou teste."
        )
    if not (min_set & train_events) or not (max_set & train_events):
        raise ValueError(
            "Cobertura de extremos violada: 'min_event_ids' e 'max_event_ids' "
            "devem intersectar 'train_event_ids'."
        )

    min_in_test = bool(min_set & test_events)
    if (test_min == elig_min) != min_in_test:
        raise ValueError(
            "Inconsistência em 'magnitude_envelope': 'test_min_mw == eligible_min_mw' "
            "deve ocorrer se e somente se 'min_event_ids' intersectar 'test_event_ids'."
        )
    max_in_test = bool(max_set & test_events)
    if (test_max == elig_max) != max_in_test:
        raise ValueError(
            "Inconsistência em 'magnitude_envelope': 'test_max_mw == eligible_max_mw' "
            "deve ocorrer se e somente se 'max_event_ids' intersectar 'test_event_ids'."
        )


def _validate_split_protocol_payload(
    split_payload: dict[str, Any],
    config_payload: dict[str, Any],
    *,
    analysis_magnitude_column: str,
) -> None:
    """Valida que configuração e metadados do split pertencem ao protocolo estratificado v3."""
    _reject_removed_test_event_count(config_payload, split_payload)
    if not isinstance(split_payload, dict):
        raise ValueError("Campo 'split' do contexto de experimento deve ser um objeto.")

    required_split_keys = {
        "train_pre_lof_record_ids",
        "train_post_lof_record_ids",
        "lof_removed_record_ids",
        "test_record_ids",
        "train_event_ids",
        "test_event_ids",
        "train_stations",
        "test_stations",
        "counts",
        "split_info",
    }
    missing_split = sorted(required_split_keys - set(split_payload.keys()))
    if missing_split:
        raise ValueError(
            f"Contexto de experimento incompatível; campos ausentes em 'split': {missing_split}."
        )

    counts = split_payload.get("counts")
    if not isinstance(counts, dict) or "train_post_lof_by_stratum" not in counts:
        raise ValueError(
            "Contexto de experimento incompatível; 'split.counts' deve preservar "
            "'train_post_lof_by_stratum' separadamente dos denominadores pré-LOF."
        )

    split_info = split_payload.get("split_info")
    if not isinstance(split_info, dict):
        raise ValueError("Campo 'split.split_info' do contexto deve ser um objeto.")
    if "test_event_count" in split_info:
        raise ValueError(
            "Metadados de split incompatíveis: 'test_event_count' foi removido do "
            f"protocolo estratificado '{SPLIT_PROTOCOL_ID}'."
        )
    if (
        split_info.get("protocol_id") != SPLIT_PROTOCOL_ID
        or split_info.get("protocol_version") != SPLIT_PROTOCOL_VERSION
    ):
        raise ValueError(
            "Protocolo de split incompatível no contexto: "
            f"protocol_id={split_info.get('protocol_id')!r}, "
            f"protocol_version={split_info.get('protocol_version')!r} "
            f"(esperado {SPLIT_PROTOCOL_ID!r} v{SPLIT_PROTOCOL_VERSION})."
        )

    required_info_keys = {
        "protocol_id",
        "protocol_version",
        "train_event_ids",
        "test_event_ids",
        "strata_definitions",
        "criteria_hierarchy",
        "tie_breaker_policy",
        "numerical_controls",
        "target_test_ratio",
        "target_test_ratio_rational",
        "random_state",
        "objective_vector",
        "objective_vector_rational",
        "optimization_evidence",
        "strata",
        "magnitude_envelope",
        "invariants",
    }
    missing_info = sorted(required_info_keys - set(split_info.keys()))
    if missing_info:
        raise ValueError(
            "Contexto de experimento incompleto para o protocolo estratificado; "
            f"campos ausentes em 'split.split_info': {missing_info}."
        )

    top_train_events = set(
        _validate_event_id_list(
            split_payload.get("train_event_ids"),
            field_name="split.train_event_ids",
            allow_empty=False,
        )
    )
    top_test_events = set(
        _validate_event_id_list(
            split_payload.get("test_event_ids"),
            field_name="split.test_event_ids",
            allow_empty=False,
        )
    )
    if not top_train_events.isdisjoint(top_test_events):
        raise ValueError(
            "Conjuntos 'split.train_event_ids' e 'split.test_event_ids' devem ser disjuntos."
        )

    info_train_events = set(
        _validate_event_id_list(
            split_info.get("train_event_ids"),
            field_name="split.split_info.train_event_ids",
            allow_empty=False,
        )
    )
    info_test_events = set(
        _validate_event_id_list(
            split_info.get("test_event_ids"),
            field_name="split.split_info.test_event_ids",
            allow_empty=False,
        )
    )
    if info_train_events != top_train_events or info_test_events != top_test_events:
        raise ValueError(
            "Divergência entre 'split.split_info.(train|test)_event_ids' e os "
            "conjuntos de topo em 'split'."
        )

    _validate_magnitude_envelope(
        split_info.get("magnitude_envelope"),
        analysis_magnitude_column=analysis_magnitude_column,
        train_events=top_train_events,
        test_events=top_test_events,
    )

    invariants = split_info.get("invariants")
    if not isinstance(invariants, dict):
        raise ValueError("Campo 'split.split_info.invariants' deve ser um objeto JSON.")
    if invariants.get("test_mw_within_train_envelope") is not True:
        raise ValueError(
            "Invariante 'test_mw_within_train_envelope' deve ser estritamente True "
            f"(recebido {invariants.get('test_mw_within_train_envelope')!r})."
        )
    if invariants.get("all_passed") is not True:
        raise ValueError(
            "Invariante 'all_passed' deve ser estritamente True "
            f"(recebido {invariants.get('all_passed')!r})."
        )


def _reject_removed_hv_epsilon(
    config_payload: Any,
    history_policy: Any,
    clustering_policy: Any = None,
) -> None:
    """Rejeita a chave removida ``hv_epsilon`` em config, history_policy ou clustering_policy."""
    for section_name, payload in (
        ("config", config_payload),
        ("history_policy", history_policy),
        ("clustering_policy", clustering_policy),
    ):
        if isinstance(payload, dict) and "hv_epsilon" in payload:
            raise ValueError(
                f"Seção '{section_name}' incompatível: 'hv_epsilon' foi removido "
                "da preparação espectral v5 e não é permitido no contexto."
            )


def _validate_shared_clustering_fields(
    mapping: dict[str, Any],
    *,
    field_prefix: str,
    source_name: str,
) -> tuple[str, str, int]:
    """Valida ``period_weighting``, ``scaling_policy`` e ``n_init`` comuns às políticas."""
    if mapping.get("period_weighting") != V2_PERIOD_WEIGHTING:
        raise ValueError(
            f"Campo '{field_prefix}.period_weighting' incompatível em '{source_name}': "
            f"{mapping.get('period_weighting')!r} (esperado {V2_PERIOD_WEIGHTING!r})."
        )
    if mapping.get("scaling_policy") != V2_SCALING_POLICY:
        raise ValueError(
            f"Campo '{field_prefix}.scaling_policy' incompatível em '{source_name}': "
            f"{mapping.get('scaling_policy')!r} (esperado {V2_SCALING_POLICY!r})."
        )
    raw_n_init = mapping.get("n_init")
    if (
        isinstance(raw_n_init, bool)
        or not isinstance(raw_n_init, int)
        or raw_n_init != V2_KMEANS_N_INIT
    ):
        raise ValueError(
            f"Campo '{field_prefix}.n_init' incompatível em '{source_name}': "
            f"{raw_n_init!r} (esperado {V2_KMEANS_N_INIT!r})."
        )
    return str(mapping["period_weighting"]), str(mapping["scaling_policy"]), int(raw_n_init)


def _validate_site_encoding_policy(
    policy: Any,
    *,
    source_name: str = "contexto de experimento",
) -> dict[str, Any]:
    """Valida a política canônica ``site_encoding_policy`` no contrato ``v6``."""
    if not isinstance(policy, dict):
        raise ValueError(
            f"Campo 'site_encoding_policy' inválido em '{source_name}': esperado objeto JSON."
        )
    _reject_removed_hv_epsilon(None, None, policy)

    expected_template = build_site_encoding_policy()
    missing_keys = sorted(set(expected_template.keys()) - set(policy.keys()))
    if missing_keys:
        raise ValueError(
            f"Campo 'site_encoding_policy' incompleto em '{source_name}'; "
            f"campos ausentes: {missing_keys}."
        )
    extra_keys = sorted(set(policy.keys()) - set(expected_template.keys()))
    if extra_keys:
        raise ValueError(
            f"Campo 'site_encoding_policy' contém chaves inesperadas em '{source_name}': "
            f"{extra_keys}."
        )

    raw_reps = policy.get("active_representations")
    if not isinstance(raw_reps, list) or not raw_reps:
        raise ValueError(
            f"Campo 'site_encoding_policy.active_representations' inválido em '{source_name}': "
            "esperado lista não vazia."
        )
    active_reps: list[str] = []
    seen_reps: set[str] = set()
    for rep in raw_reps:
        if not isinstance(rep, str) or not rep.strip():
            raise ValueError(
                f"Representação inválida em 'site_encoding_policy.active_representations' de '{source_name}': {rep!r}."
            )
        _reject_removed_representation(rep)
        if rep not in ALL_REPRESENTATIONS:
            raise ValueError(
                f"Representação desconhecida em 'site_encoding_policy.active_representations' de '{source_name}': {rep!r}."
            )
        if rep in seen_reps:
            raise ValueError(
                f"Representação duplicada em 'site_encoding_policy.active_representations' de '{source_name}': {rep!r}."
            )
        seen_reps.add(rep)
        active_reps.append(rep)

    raw_modes = policy.get("encoding_modes")
    if not isinstance(raw_modes, list) or not raw_modes:
        raise ValueError(
            f"Campo 'site_encoding_policy.encoding_modes' inválido em '{source_name}': "
            "esperado lista não vazia."
        )
    encoding_modes: list[str] = []
    seen_modes: set[str] = set()
    for mode in raw_modes:
        if not isinstance(mode, str) or mode not in SITE_ENCODING_MODES:
            raise ValueError(
                f"Modo inválido em 'site_encoding_policy.encoding_modes' de '{source_name}': {mode!r}."
            )
        if mode in seen_modes:
            raise ValueError(
                f"Modo duplicado em 'site_encoding_policy.encoding_modes' de '{source_name}': {mode!r}."
            )
        seen_modes.add(mode)
        encoding_modes.append(mode)

    raw_k_values = policy.get("k_values")
    if not isinstance(raw_k_values, dict):
        raise ValueError(
            f"Campo 'site_encoding_policy.k_values' inválido em '{source_name}': esperado objeto JSON."
        )
    for k_rep in raw_k_values:
        _reject_removed_representation(str(k_rep))
    if set(raw_k_values.keys()) != set(active_reps):
        raise ValueError(
            f"Chaves de 'site_encoding_policy.k_values' ({sorted(raw_k_values.keys())}) "
            f"divergem de 'active_representations' ({sorted(active_reps)}) em '{source_name}'."
        )
    k_values: dict[str, int] = {}
    for rep in active_reps:
        k_val = raw_k_values[rep]
        if isinstance(k_val, bool) or not isinstance(k_val, int) or k_val < 1:
            raise ValueError(
                f"Valor inválido em 'site_encoding_policy.k_values[{rep!r}]' de '{source_name}': "
                f"{k_val!r} (esperado inteiro >= 1)."
            )
        k_values[rep] = int(k_val)

    if policy.get("profile_method") != V2_PROFILE_METHOD:
        raise ValueError(
            f"Política 'site_encoding_policy.profile_method' incompatível em '{source_name}': "
            f"{policy.get('profile_method')!r} (esperado {V2_PROFILE_METHOD!r})."
        )
    period_weighting, scaling_policy, n_init = _validate_shared_clustering_fields(
        policy,
        field_prefix="site_encoding_policy",
        source_name=source_name,
    )
    s2s_covariates = _validate_feature_list(
        policy.get("s2s_covariates"),
        field_name="site_encoding_policy.s2s_covariates",
        expected=config.V2_MODEL_NUM_FEATURES,
        source_name=source_name,
    )
    if policy.get("wpca_n_components_policy") != WPCA_N_COMPONENTS_POLICY:
        raise ValueError(
            f"Campo 'site_encoding_policy.wpca_n_components_policy' incompatível em '{source_name}': "
            f"{policy.get('wpca_n_components_policy')!r} (esperado {WPCA_N_COMPONENTS_POLICY!r})."
        )
    if policy.get("wpca_sign_policy") != WPCA_SIGN_POLICY:
        raise ValueError(
            f"Campo 'site_encoding_policy.wpca_sign_policy' incompatível em '{source_name}': "
            f"{policy.get('wpca_sign_policy')!r} (esperado {WPCA_SIGN_POLICY!r})."
        )

    return {
        "active_representations": active_reps,
        "encoding_modes": encoding_modes,
        "k_values": k_values,
        "profile_method": V2_PROFILE_METHOD,
        "period_weighting": period_weighting,
        "scaling_policy": scaling_policy,
        "n_init": n_init,
        "s2s_covariates": s2s_covariates,
        "wpca_n_components_policy": WPCA_N_COMPONENTS_POLICY,
        "wpca_sign_policy": WPCA_SIGN_POLICY,
    }


def _validate_site_encodings_coherence(
    *,
    policy: dict[str, Any],
    representations: dict[str, dict[str, Any]],
    profiles: dict[str, pd.DataFrame],
    support_counts: pd.DataFrame,
    site_encoding_specs: dict[str, SiteEncodingSpec],
    site_encoding_maps: dict[str, dict[str, int | list[float] | str]],
    wpca_explained_variance: dict[str, list[float]] | None,
    raw_site_encodings_variants: dict[str, Any] | None = None,
    source_name: str = "contexto de experimento",
) -> None:
    """Valida coerência interna entre ``site_encoding_policy``, perfis, variantes, mapas, solo e wPCA."""
    active_reps = policy["active_representations"]
    encoding_modes = policy["encoding_modes"]
    k_values = policy["k_values"]
    expected_stations = {str(st) for st in support_counts.columns}

    if set(representations.keys()) != set(active_reps):
        raise ValueError(
            f"Inconsistência entre 'representations' ({sorted(representations.keys())}) "
            f"e 'site_encoding_policy.active_representations' ({sorted(active_reps)}) em '{source_name}'."
        )
    if set(profiles.keys()) != set(active_reps):
        raise ValueError(
            f"Inconsistência entre perfis carregados ({sorted(profiles.keys())}) "
            f"e 'site_encoding_policy.active_representations' ({sorted(active_reps)}) em '{source_name}'."
        )

    for rep in active_reps:
        rep_k = representations[rep].get("k")
        if isinstance(rep_k, bool) or not isinstance(rep_k, int) or int(rep_k) != k_values[rep]:
            raise ValueError(
                f"Inconsistência de K para '{rep}' em '{source_name}': "
                f"representations.{rep}.k={rep_k!r} vs site_encoding_policy.k_values={k_values[rep]!r}."
            )
        prof_stations = {str(st) for st in profiles[rep].columns}
        if prof_stations != expected_stations:
            raise ValueError(
                f"Estações do perfil '{rep}' divergem de 'support_counts' em '{source_name}'."
            )

    expected_specs: dict[str, SiteEncodingSpec] = {}
    for rep in active_reps:
        for mode in encoding_modes:
            spec = build_site_encoding_spec(rep, mode, k_values[rep])
            expected_specs[spec.variant_id] = spec

    has_soil_class = SOIL_CLASS_VARIANT_ID in site_encoding_specs
    spectral_spec_keys = set(site_encoding_specs.keys()) - {SOIL_CLASS_VARIANT_ID}
    if spectral_spec_keys != set(expected_specs.keys()):
        raise ValueError(
            f"Variantes em 'site_encodings' ({sorted(site_encoding_specs.keys())}) "
            f"divergem das variantes esperadas pela política ({sorted(expected_specs.keys())}) "
            f"em '{source_name}'."
        )
    if set(site_encoding_maps.keys()) != set(site_encoding_specs.keys()):
        raise ValueError(
            f"Mapas em 'site_encodings' ({sorted(site_encoding_maps.keys())}) "
            f"divergem das variantes esperadas ({sorted(site_encoding_specs.keys())}) em '{source_name}'."
        )

    if has_soil_class:
        actual_soil_spec = site_encoding_specs[SOIL_CLASS_VARIANT_ID]
        if actual_soil_spec != SOIL_CLASS_SPEC:
            raise ValueError(
                f"Especificação da variante '{SOIL_CLASS_VARIANT_ID}' incoerente em '{source_name}': "
                f"{actual_soil_spec!r} vs {SOIL_CLASS_SPEC!r}."
            )
        if raw_site_encodings_variants is not None:
            raw_soil_entry = raw_site_encodings_variants.get(SOIL_CLASS_VARIANT_ID)
            if isinstance(raw_soil_entry, dict) and (
                "k" not in raw_soil_entry or raw_soil_entry["k"] is not None
            ):
                raise ValueError(
                    f"Campo 'site_encodings.variants.{SOIL_CLASS_VARIANT_ID}.k' deve estar "
                    f"presente e ser None em '{source_name}' "
                    f"(recebido {raw_soil_entry.get('k', '<ausente>')!r})."
                )
        soil_map = site_encoding_maps[SOIL_CLASS_VARIANT_ID]
        if not isinstance(soil_map, dict) or set(soil_map.keys()) != expected_stations:
            raise ValueError(
                f"Estações do mapa '{SOIL_CLASS_VARIANT_ID}' em 'site_encodings' divergem de "
                f"'support_counts' em '{source_name}'."
            )
        valid_macroclasses = set(REPORTED_SOIL_MACROCLASSES)
        for st, lbl in soil_map.items():
            if not isinstance(lbl, str) or lbl not in valid_macroclasses:
                raise ValueError(
                    f"Macroclasse inválida em 'site_encodings' para '{SOIL_CLASS_VARIANT_ID}'[{st!r}] "
                    f"em '{source_name}': {lbl!r} (esperado uma de {sorted(valid_macroclasses)})."
                )

    for vid, expected_spec in expected_specs.items():
        actual_spec = site_encoding_specs[vid]
        if actual_spec != expected_spec:
            raise ValueError(
                f"Especificação da variante '{vid}' incoerente com 'site_encoding_policy' "
                f"em '{source_name}': {actual_spec!r} vs {expected_spec!r}."
            )
        enc_map = site_encoding_maps[vid]
        if not isinstance(enc_map, dict) or set(enc_map.keys()) != expected_stations:
            raise ValueError(
                f"Estações do mapa '{vid}' em 'site_encodings' divergem de 'support_counts' "
                f"em '{source_name}'."
            )
        k_val = k_values[expected_spec.representation]
        if expected_spec.is_categorical:
            for st, lbl in enc_map.items():
                if isinstance(lbl, bool) or not isinstance(lbl, int) or not (0 <= lbl < k_val):
                    raise ValueError(
                        f"Rótulo inválido em 'site_encodings' para '{vid}'[{st!r}] "
                        f"em '{source_name}': {lbl!r} (esperado inteiro em [0, {k_val}))."
                    )
            rep_cluster_map = representations[expected_spec.representation].get("cluster_map")
            if rep_cluster_map is not None and rep_cluster_map != enc_map:
                raise ValueError(
                    f"Divergência entre 'representations.{expected_spec.representation}.cluster_map' "
                    f"e 'site_encodings.variants.{vid}.map' em '{source_name}'."
                )
        else:
            for st, vec in enc_map.items():
                if not isinstance(vec, list) or len(vec) != k_val or not all(
                    _is_finite_non_bool_number(x) for x in vec
                ):
                    raise ValueError(
                        f"Vetor inválido em 'site_encodings' para '{vid}'[{st!r}] "
                        f"em '{source_name}': esperado lista de {k_val} números finitos."
                    )
                if expected_spec.encoding_mode == "kmeans_dist" and any(float(x) < 0.0 for x in vec):
                    raise ValueError(
                        f"Distância negativa em 'site_encodings' para '{vid}'[{st!r}] "
                        f"em '{source_name}'."
                    )

    if "hard_kmeans" in encoding_modes and "kmeans_dist" in encoding_modes:
        for rep in active_reps:
            hard_map = site_encoding_maps[f"clusters_{rep}"]
            dist_map = site_encoding_maps[f"kmeans_dist_{rep}"]
            for st in expected_stations:
                hard_lbl = int(hard_map[st])
                dists = [float(x) for x in dist_map[st]]
                if dists[hard_lbl] > min(dists) + 1e-12:
                    raise ValueError(
                        f"Inconsistência entre 'clusters_{rep}' e 'kmeans_dist_{rep}' "
                        f"para estação '{st}' em '{source_name}'."
                    )

    if "wpca" in encoding_modes:
        if not isinstance(wpca_explained_variance, dict) or set(wpca_explained_variance.keys()) != set(active_reps):
            raise ValueError(
                f"Campo 'wpca_explained_variance' ausente ou inconsistente com "
                f"'active_representations' em '{source_name}'."
            )
        for rep in active_reps:
            evr = wpca_explained_variance[rep]
            k_val = k_values[rep]
            if (
                not isinstance(evr, list)
                or len(evr) != k_val
                or not all(_is_finite_non_bool_number(v) and 0.0 <= float(v) <= 1.0 for v in evr)
                or sum(float(v) for v in evr) > 1.0 + 1e-9
            ):
                raise ValueError(
                    f"Campo 'wpca_explained_variance[{rep!r}]' inválido em '{source_name}': {evr!r}."
                )
    elif wpca_explained_variance is not None:
        raise ValueError(
            f"Campo 'wpca_explained_variance' deve ser nulo quando 'wpca' não está em "
            f"'encoding_modes' em '{source_name}'."
        )


def _validate_representations_metadata(
    representations: Any,
    *,
    source_name: str = "contexto de experimento",
) -> None:
    """Valida metadados de política por representação no ``ExperimentContext``."""
    if not isinstance(representations, dict) or not representations:
        raise ValueError(
            f"Campo 'representations' inválido em '{source_name}': esperado mapeamento não vazio."
        )
    for rep, meta in representations.items():
        if rep not in REP_PROFILE_METHODS:
            raise ValueError(
                f"Representação desconhecida em '{source_name}': {rep!r}."
            )
        if not isinstance(meta, dict):
            raise ValueError(
                f"Metadados inválidos para representação '{rep}' em '{source_name}'."
            )
        expected_method = REP_PROFILE_METHODS[rep]
        if meta.get("profile_method") != expected_method:
            raise ValueError(
                f"Campo 'representations.{rep}.profile_method' incompatível em '{source_name}': "
                f"{meta.get('profile_method')!r} (esperado {expected_method!r})."
            )
        _validate_shared_clustering_fields(
            meta,
            field_prefix=f"representations.{rep}",
            source_name=source_name,
        )
        if rep in S2S_REPRESENTATIONS:
            _validate_feature_list(
                meta.get("s2s_covariates"),
                field_name=f"representations.{rep}.s2s_covariates",
                expected=config.V2_MODEL_NUM_FEATURES,
                source_name=source_name,
            )
        elif "s2s_covariates" in meta:
            raise ValueError(
                f"Representação '{rep}' não deve registrar 's2s_covariates' em '{source_name}'."
            )


def _validate_lof_policy_consistency(
    config_payload: Any,
    history_policy: Any,
    split_payload: Any,
    *,
    source_name: str,
) -> None:
    """Valida consistência entre ``config.use_lof``, ``history_policy.lof_applied_to`` e ``split``."""
    if not isinstance(config_payload, dict):
        raise ValueError(f"Campo 'config' deve ser um objeto JSON em '{source_name}'.")
    if not isinstance(history_policy, dict):
        raise ValueError(
            f"Campo 'history_policy' deve ser um objeto JSON em '{source_name}'."
        )
    lof_applied_to = history_policy.get("lof_applied_to")
    if lof_applied_to not in {"train_regression_only", "none"}:
        raise ValueError(
            f"Valor inválido para 'history_policy.lof_applied_to' em '{source_name}': "
            f"{lof_applied_to!r}."
        )

    if "use_lof" in config_payload:
        use_lof = _require_strict_bool(
            config_payload["use_lof"],
            field_name="config.use_lof",
            source_name=source_name,
        )
        expected_applied = "train_regression_only" if use_lof else "none"
        if lof_applied_to != expected_applied:
            raise ValueError(
                f"Inconsistência entre 'config.use_lof' ({use_lof!r}) e "
                f"'history_policy.lof_applied_to' ({lof_applied_to!r}, esperado "
                f"{expected_applied!r}) em '{source_name}'."
            )
    else:
        if lof_applied_to != "train_regression_only":
            raise ValueError(
                f"Contexto sem 'config.use_lof' em '{source_name}' só é aceito "
                "quando 'history_policy.lof_applied_to' == 'train_regression_only'."
            )
        use_lof = True

    if not use_lof and isinstance(split_payload, dict):
        removed_ids = split_payload.get("lof_removed_record_ids")
        if removed_ids:
            raise ValueError(
                f"Contexto com 'use_lof=False' em '{source_name}' não pode ter "
                "'split.lof_removed_record_ids' não vazio."
            )
        counts = split_payload.get("counts")
        removed_count = counts.get("lof_removed_records") if isinstance(counts, dict) else None
        if removed_count != 0:
            raise ValueError(
                f"Contexto com 'use_lof=False' em '{source_name}' exige "
                f"'split.counts.lof_removed_records == 0' (recebido {removed_count!r})."
            )


def _validate_context_compatibility(
    context: ExperimentContext,
    *,
    source_name: str = "contexto de experimento",
    raw_site_encodings_variants: dict[str, Any] | None = None,
) -> None:
    """Garante que um ``ExperimentContext`` em memória pertence ao protocolo v7 vigente."""
    if context.schema_version != EXPERIMENT_CONTEXT_SCHEMA_VERSION:
        raise ValueError(
            f"Versão de esquema incompatível no contexto: {context.schema_version!r} "
            f"(esperado {EXPERIMENT_CONTEXT_SCHEMA_VERSION!r})."
        )
    _reject_removed_hv_epsilon(
        context.config,
        context.history_policy,
        context.site_encoding_policy,
    )
    _validate_feature_list(
        context.model_num_features,
        field_name="model_num_features",
        expected=config.V2_MODEL_NUM_FEATURES,
        source_name=source_name,
    )
    _validate_feature_list(
        context.outlier_features,
        field_name="outlier_features",
        expected=config.V2_OUTLIER_FEATURES,
        source_name=source_name,
    )
    validated_policy = _validate_site_encoding_policy(
        context.site_encoding_policy,
        source_name=source_name,
    )
    _validate_reported_soil_policy(
        context.reported_soil_policy,
        source_name=source_name,
    )
    _validate_representations_metadata(
        context.representations,
        source_name=source_name,
    )
    _validate_site_encodings_coherence(
        policy=validated_policy,
        representations=context.representations,
        profiles=context.profiles,
        support_counts=context.support_counts,
        site_encoding_specs=context.site_encoding_specs,
        site_encoding_maps=context.site_encoding_maps,
        wpca_explained_variance=context.wpca_explained_variance,
        raw_site_encodings_variants=raw_site_encodings_variants,
        source_name=source_name,
    )
    _validate_split_protocol_payload(
        context.split,
        context.config,
        analysis_magnitude_column=context.analysis_magnitude_column,
    )
    _validate_lof_policy_consistency(
        context.config,
        context.history_policy,
        context.split,
        source_name=source_name,
    )


def build_experiment_context(prepared: PreparedData) -> ExperimentContext:
    """Constrói ``ExperimentContext`` a partir de um ``PreparedData`` com split e codificações."""
    if (
        prepared.train_pre_lof_df is None
        or prepared.train_df is None
        or prepared.test_df is None
        or prepared.split_info is None
    ):
        raise ValueError(
            "Não é possível construir ExperimentContext sem split executado (run_split=True)."
        )
    if (
        prepared.profiles is None
        or prepared.support_counts is None
        or prepared.site_encoding_specs is None
        or prepared.site_encoding_maps is None
        or "clustering" not in prepared.diagnostics
    ):
        raise ValueError(
            "Não é possível construir ExperimentContext sem perfis e codificações espectrais calculados."
        )

    pre_ids = sorted(prepared.train_pre_lof_df["record_id"].astype(str).tolist())
    post_ids = sorted(prepared.train_df["record_id"].astype(str).tolist())
    post_set = set(post_ids)
    removed_ids = sorted(rid for rid in pre_ids if rid not in post_set)
    test_ids = sorted(prepared.test_df["record_id"].astype(str).tolist())

    split_payload: dict[str, Any] = {
        "train_pre_lof_record_ids": pre_ids,
        "train_post_lof_record_ids": post_ids,
        "lof_removed_record_ids": removed_ids,
        "test_record_ids": test_ids,
        "train_event_ids": list(prepared.split_info["train_event_ids"]),
        "test_event_ids": list(prepared.split_info["test_event_ids"]),
        "train_stations": list(prepared.split_info["train_stations"]),
        "test_stations": list(prepared.split_info["test_stations"]),
        "counts": dict(prepared.diagnostics["counts"]),
        "split_info": dict(prepared.split_info),
    }

    clustering_diag = prepared.diagnostics["clustering"]
    config_payload = dict(prepared.diagnostics.get("config", {}))
    use_lof_flag = _require_strict_bool(
        config_payload.get("use_lof"),
        field_name="config.use_lof",
    )
    period_grid = [float(p) for p in prepared.support_counts.index.tolist()]
    history_policy = {
        "history_scope": clustering_diag["history_scope"],
        "lof_applied_to": "train_regression_only" if use_lof_flag else "none",
        "support_rule": "simultaneous_valid_V_H1_H2_trio_equal_weight",
    }
    analysis_mag = str(prepared.diagnostics["analysis_magnitude_column"])
    model_num_features = _validate_feature_list(
        list(config.V2_MODEL_NUM_FEATURES),
        field_name="model_num_features",
        expected=config.V2_MODEL_NUM_FEATURES,
    )
    outlier_features = _validate_feature_list(
        list(config.V2_OUTLIER_FEATURES),
        field_name="outlier_features",
        expected=config.V2_OUTLIER_FEATURES,
    )
    site_encoding_policy = _validate_site_encoding_policy(
        build_site_encoding_policy(
            active_representations=clustering_diag["representations"],
            encoding_modes=clustering_diag["encoding_modes"],
            k_values=clustering_diag["k_values"],
        )
    )
    reported_soil_policy = _validate_reported_soil_policy(build_reported_soil_policy())

    representations_payload: dict[str, dict[str, Any]] = {}
    for rep in site_encoding_policy["active_representations"]:
        rep_meta: dict[str, Any] = {
            "profile_method": REP_PROFILE_METHODS[rep],
            "period_weighting": site_encoding_policy["period_weighting"],
            "scaling_policy": site_encoding_policy["scaling_policy"],
            "k": int(site_encoding_policy["k_values"][rep]),
            "random_state": int(clustering_diag["random_state"]),
            "n_init": int(clustering_diag["n_init"]),
            "train_pre_lof_record_ids": pre_ids,
            "train_post_lof_record_ids": post_ids,
        }
        if "hard_kmeans" in site_encoding_policy["encoding_modes"]:
            hard_vid = f"clusters_{rep}"
            rep_meta["cluster_column"] = REP_TO_CLUSTER_COL[rep]
            rep_meta["cluster_map"] = {
                str(station): int(label)
                for station, label in sorted(prepared.site_encoding_maps[hard_vid].items())
            }
        if rep in S2S_REPRESENTATIONS:
            rep_meta["s2s_covariates"] = list(site_encoding_policy["s2s_covariates"])
        representations_payload[rep] = rep_meta

    _reject_removed_hv_epsilon(config_payload, history_policy, site_encoding_policy)
    _validate_representations_metadata(representations_payload)
    _validate_split_protocol_payload(
        split_payload,
        config_payload,
        analysis_magnitude_column=analysis_mag,
    )
    input_hashes = {
        str(k): str(v) for k, v in prepared.diagnostics["input_hashes"].items()
    }
    publication_version = str(prepared.diagnostics["publication_version"])
    profiles_copy = {
        rep: prepared.profiles[rep].copy()
        for rep in site_encoding_policy["active_representations"]
    }
    support_copy = prepared.support_counts.copy()
    cluster_maps_copy = {
        rep: dict(representations_payload[rep]["cluster_map"])
        for rep in representations_payload
        if "cluster_map" in representations_payload[rep]
    }
    specs_copy = dict(prepared.site_encoding_specs)
    maps_copy: dict[str, dict[str, int | list[float] | str]] = {}
    for vid, m in prepared.site_encoding_maps.items():
        if specs_copy[vid].encoding_mode == SOIL_CLASS_VARIANT_ID:
            maps_copy[vid] = {str(st): str(lbl) for st, lbl in m.items()}
        elif specs_copy[vid].is_categorical:
            maps_copy[vid] = {str(st): int(lbl) for st, lbl in m.items()}
        else:
            maps_copy[vid] = {str(st): [float(x) for x in vec] for st, vec in m.items()}
    wpca_evr_copy = (
        {
            str(rep): [float(v) for v in vals]
            for rep, vals in prepared.wpca_explained_variance.items()
        }
        if prepared.wpca_explained_variance is not None
        else None
    )

    site_encodings_payload = _build_site_encodings_payload(
        site_encoding_policy=site_encoding_policy,
        site_encoding_specs=specs_copy,
        site_encoding_maps=maps_copy,
        wpca_explained_variance=wpca_evr_copy,
    )
    _validate_site_encodings_coherence(
        policy=site_encoding_policy,
        representations=representations_payload,
        profiles=profiles_copy,
        support_counts=support_copy,
        site_encoding_specs=specs_copy,
        site_encoding_maps=maps_copy,
        wpca_explained_variance=wpca_evr_copy,
    )

    context_hash = _compute_context_hash(
        schema_version=EXPERIMENT_CONTEXT_SCHEMA_VERSION,
        publication_version=publication_version,
        analysis_magnitude_column=analysis_mag,
        model_num_features=model_num_features,
        outlier_features=outlier_features,
        site_encoding_policy=site_encoding_policy,
        reported_soil_policy=reported_soil_policy,
        input_hashes=input_hashes,
        config_payload=config_payload,
        period_grid=period_grid,
        history_policy=history_policy,
        split_payload=split_payload,
        representations_payload=representations_payload,
        site_encodings_payload=site_encodings_payload,
        support_counts=support_copy,
        profiles=profiles_copy,
    )

    return ExperimentContext(
        schema_version=EXPERIMENT_CONTEXT_SCHEMA_VERSION,
        context_hash=context_hash,
        publication_version=publication_version,
        analysis_magnitude_column=analysis_mag,
        model_num_features=model_num_features,
        outlier_features=outlier_features,
        site_encoding_policy=site_encoding_policy,
        input_hashes=input_hashes,
        config=config_payload,
        period_grid=period_grid,
        history_policy=history_policy,
        split=split_payload,
        representations=representations_payload,
        profiles=profiles_copy,
        support_counts=support_copy,
        cluster_maps=cluster_maps_copy,
        site_encoding_specs=specs_copy,
        site_encoding_maps=maps_copy,
        wpca_explained_variance=wpca_evr_copy,
        reported_soil_policy=reported_soil_policy,
    )


def save_experiment_context(
    source: PreparedData | ExperimentContext,
    output_dir: str | Path,
) -> ExperimentContext:
    """Persiste o contexto de atributos do experimento em ``output_dir``.

    Grava ``experiment_context.json`` (esquema ``psa_v2_experiment_context_v7``),
    ``support_counts.csv`` e um arquivo ``profile_<representacao>.csv`` apenas
    para os perfis ativos, retornando o ``ExperimentContext`` persistido.
    """
    if isinstance(source, ExperimentContext):
        ctx = source
        _validate_context_compatibility(ctx)
        assert ctx.reported_soil_policy is not None
        site_encodings_payload = _build_site_encodings_payload(
            site_encoding_policy=ctx.site_encoding_policy,
            site_encoding_specs=ctx.site_encoding_specs,
            site_encoding_maps=ctx.site_encoding_maps,
            wpca_explained_variance=ctx.wpca_explained_variance,
        )
        expected_hash = _compute_context_hash(
            schema_version=ctx.schema_version,
            publication_version=ctx.publication_version,
            analysis_magnitude_column=ctx.analysis_magnitude_column,
            model_num_features=ctx.model_num_features,
            outlier_features=ctx.outlier_features,
            site_encoding_policy=ctx.site_encoding_policy,
            reported_soil_policy=ctx.reported_soil_policy,
            input_hashes=ctx.input_hashes,
            config_payload=ctx.config,
            period_grid=ctx.period_grid,
            history_policy=ctx.history_policy,
            split_payload=ctx.split,
            representations_payload=ctx.representations,
            site_encodings_payload=site_encodings_payload,
            support_counts=ctx.support_counts,
            profiles=ctx.profiles,
        )
        if expected_hash != ctx.context_hash:
            raise ValueError(
                "Integridade do contexto de experimento violada: context_hash divergente."
            )
    else:
        ctx = build_experiment_context(source)
        site_encodings_payload = _build_site_encodings_payload(
            site_encoding_policy=ctx.site_encoding_policy,
            site_encoding_specs=ctx.site_encoding_specs,
            site_encoding_maps=ctx.site_encoding_maps,
            wpca_explained_variance=ctx.wpca_explained_variance,
        )
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    support_filename = "support_counts.csv"
    ctx.support_counts.to_csv(out_dir / support_filename, index_label="period_s")

    reps_json: dict[str, dict[str, Any]] = {}
    for rep, meta in ctx.representations.items():
        profile_filename = f"profile_{rep}.csv"
        ctx.profiles[rep].to_csv(out_dir / profile_filename, index_label="period_s")
        reps_json[rep] = {
            **meta,
            "profile_file": profile_filename,
            "support_file": support_filename,
        }

    manifest_payload = {
        "schema_version": ctx.schema_version,
        "context_hash": ctx.context_hash,
        "publication_version": ctx.publication_version,
        "analysis_magnitude_column": ctx.analysis_magnitude_column,
        "model_num_features": list(ctx.model_num_features),
        "outlier_features": list(ctx.outlier_features),
        "site_encoding_policy": ctx.site_encoding_policy,
        "reported_soil_policy": ctx.reported_soil_policy,
        "input_hashes": ctx.input_hashes,
        "config": ctx.config,
        "period_grid": ctx.period_grid,
        "history_policy": ctx.history_policy,
        "split": ctx.split,
        "representations": reps_json,
        "site_encodings": site_encodings_payload,
    }
    (out_dir / EXPERIMENT_CONTEXT_FILENAME).write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return ctx


def _read_period_matrix_csv(path: Path, *, is_int: bool) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Artefato de contexto ausente: {path}")
    df = pd.read_csv(path, index_col="period_s", float_precision="round_trip")
    df.index = df.index.astype(float)
    df.index.name = "period_s"
    df.columns = [str(c) for c in df.columns]
    if is_int:
        df = df.astype("int64")
    else:
        df = df.astype("float64")
    return df


def _parse_site_encodings_block(
    raw_block: Any,
    *,
    source_name: str,
) -> tuple[
    dict[str, SiteEncodingSpec],
    dict[str, dict[str, int | list[float] | str]],
    dict[str, list[float]] | None,
]:
    if not isinstance(raw_block, dict):
        raise ValueError(
            f"Campo 'site_encodings' inválido em '{source_name}': esperado objeto JSON."
        )
    if "variants" not in raw_block or not isinstance(raw_block["variants"], dict):
        raise ValueError(
            f"Campo 'site_encodings.variants' ausente ou inválido em '{source_name}'."
        )
    specs: dict[str, SiteEncodingSpec] = {}
    maps: dict[str, dict[str, int | list[float] | str]] = {}
    for vid, entry in raw_block["variants"].items():
        if not isinstance(entry, dict):
            raise ValueError(
                f"Entrada inválida em 'site_encodings.variants[{vid!r}]' de '{source_name}'."
            )
        rep = str(entry.get("representation", ""))
        _reject_removed_representation(rep)
        mode = str(entry.get("encoding_mode", ""))
        raw_cols = entry.get("feature_cols")
        if not isinstance(raw_cols, list) or not all(isinstance(c, str) for c in raw_cols):
            raise ValueError(
                f"Campo 'feature_cols' inválido em 'site_encodings.variants[{vid!r}]' de '{source_name}'."
            )
        is_cat = _require_strict_bool(
            entry.get("is_categorical"),
            field_name=f"site_encodings.variants.{vid}.is_categorical",
            source_name=source_name,
        )
        raw_map = entry.get("map")
        if not isinstance(raw_map, dict):
            raise ValueError(
                f"Campo 'map' inválido em 'site_encodings.variants[{vid!r}]' de '{source_name}'."
            )
        specs[str(vid)] = SiteEncodingSpec(
            variant_id=str(entry.get("variant_id", "")),
            encoding_mode=mode,
            representation=rep,
            feature_cols=tuple(str(c) for c in raw_cols),
            is_categorical=is_cat,
        )
        maps[str(vid)] = {str(st): val for st, val in raw_map.items()}

    raw_evr = raw_block.get("wpca_explained_variance")
    wpca_evr: dict[str, list[float]] | None
    if raw_evr is None:
        wpca_evr = None
    elif isinstance(raw_evr, dict):
        for evr_rep in raw_evr:
            _reject_removed_representation(str(evr_rep))
        wpca_evr = {
            str(rep): (
                [float(v) for v in vals]
                if isinstance(vals, list) and all(_is_finite_non_bool_number(v) for v in vals)
                else vals
            )
            for rep, vals in raw_evr.items()
        }
    else:
        raise ValueError(
            f"Campo 'site_encodings.wpca_explained_variance' inválido em '{source_name}'."
        )
    return specs, maps, wpca_evr


def load_experiment_context(context_dir: str | Path) -> ExperimentContext:
    """Recarrega e valida a integridade de um ``ExperimentContext`` salvo em disco."""
    base_dir = Path(context_dir)
    manifest_path = base_dir / EXPERIMENT_CONTEXT_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Contexto de experimento não encontrado em '{base_dir}' "
            f"(esperado '{EXPERIMENT_CONTEXT_FILENAME}')."
        )

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Manifesto de contexto inválido: esperado objeto JSON.")
    # Precedência: rejeita primeiro test_event_count e versões incompatíveis (v1-v6) antes do hash.
    _reject_removed_test_event_count(payload.get("config"), payload.get("split"))
    if payload.get("schema_version") != EXPERIMENT_CONTEXT_SCHEMA_VERSION:
        raise ValueError(
            f"Versão de esquema incompatível no contexto: {payload.get('schema_version')!r} "
            f"(esperado {EXPERIMENT_CONTEXT_SCHEMA_VERSION!r} para o protocolo "
            f"'{SPLIT_PROTOCOL_ID}'). Contextos anteriores (v1-v6) não são migrados "
            "silenciosamente; gere um novo contexto com prepare_data(use_v2=True) "
            "e re-treine os modelos vinculados."
        )

    required_keys = {
        "schema_version",
        "context_hash",
        "publication_version",
        "analysis_magnitude_column",
        "model_num_features",
        "outlier_features",
        "site_encoding_policy",
        "reported_soil_policy",
        "input_hashes",
        "config",
        "period_grid",
        "history_policy",
        "split",
        "representations",
        "site_encodings",
    }
    missing_keys = sorted(required_keys - set(payload.keys()))
    if missing_keys:
        raise ValueError(
            f"Contexto de experimento incompleto; campos ausentes: {missing_keys}."
        )

    model_num_features = _validate_feature_list(
        payload["model_num_features"],
        field_name="model_num_features",
        source_name=str(manifest_path),
    )
    outlier_features = _validate_feature_list(
        payload["outlier_features"],
        field_name="outlier_features",
        source_name=str(manifest_path),
    )

    config_payload = dict(payload["config"])
    split_payload = dict(payload["split"])
    site_encoding_policy_payload = payload["site_encoding_policy"]
    reported_soil_policy_payload = payload["reported_soil_policy"]

    support_counts = _read_period_matrix_csv(
        base_dir / "support_counts.csv", is_int=True
    )
    profiles: dict[str, pd.DataFrame] = {}
    representations: dict[str, dict[str, Any]] = {}
    cluster_maps: dict[str, dict[str, int]] = {}

    if not isinstance(payload["representations"], dict):
        raise ValueError(
            f"Campo 'representations' inválido em '{manifest_path}'."
        )

    for rep, meta in payload["representations"].items():
        _reject_removed_representation(str(rep))
        if not isinstance(meta, dict):
            raise ValueError(
                f"Metadados inválidos para representação '{rep}' em '{manifest_path}'."
            )
        profile_file = meta.get("profile_file", f"profile_{rep}.csv")
        profiles[rep] = _read_period_matrix_csv(
            base_dir / profile_file, is_int=False
        )
        clean_meta = {
            k: v
            for k, v in meta.items()
            if k not in {"profile_file", "support_file"}
        }
        if "cluster_map" in clean_meta and isinstance(clean_meta["cluster_map"], dict):
            clean_meta["cluster_map"] = {
                str(st): int(lbl) for st, lbl in clean_meta["cluster_map"].items()
            }
            cluster_maps[rep] = dict(clean_meta["cluster_map"])
        representations[rep] = clean_meta

    site_encoding_specs, site_encoding_maps, wpca_explained_variance = _parse_site_encodings_block(
        payload["site_encodings"],
        source_name=str(manifest_path),
    )

    expected_hash = _compute_context_hash(
        schema_version=str(payload["schema_version"]),
        publication_version=str(payload["publication_version"]),
        analysis_magnitude_column=str(payload["analysis_magnitude_column"]),
        model_num_features=model_num_features,
        outlier_features=outlier_features,
        site_encoding_policy=site_encoding_policy_payload,
        reported_soil_policy=reported_soil_policy_payload,
        input_hashes={str(k): str(v) for k, v in payload["input_hashes"].items()},
        config_payload=dict(payload["config"]),
        period_grid=[float(p) for p in payload["period_grid"]],
        history_policy=dict(payload["history_policy"]),
        split_payload=dict(payload["split"]),
        representations_payload=representations,
        site_encodings_payload=payload["site_encodings"],
        support_counts=support_counts,
        profiles=profiles,
    )
    if expected_hash != payload["context_hash"]:
        raise ValueError(
            "Integridade do contexto de experimento violada: context_hash divergente."
        )

    ctx = ExperimentContext(
        schema_version=str(payload["schema_version"]),
        context_hash=str(payload["context_hash"]),
        publication_version=str(payload["publication_version"]),
        analysis_magnitude_column=str(payload["analysis_magnitude_column"]),
        model_num_features=model_num_features,
        outlier_features=outlier_features,
        site_encoding_policy=(
            dict(site_encoding_policy_payload)
            if isinstance(site_encoding_policy_payload, dict)
            else site_encoding_policy_payload
        ),
        input_hashes={str(k): str(v) for k, v in payload["input_hashes"].items()},
        config=config_payload,
        period_grid=[float(p) for p in payload["period_grid"]],
        history_policy=dict(payload["history_policy"]),
        split=split_payload,
        representations=representations,
        profiles=profiles,
        support_counts=support_counts,
        cluster_maps=cluster_maps,
        site_encoding_specs=site_encoding_specs,
        site_encoding_maps=site_encoding_maps,
        wpca_explained_variance=wpca_explained_variance,
        reported_soil_policy=(
            dict(reported_soil_policy_payload)
            if isinstance(reported_soil_policy_payload, dict)
            else reported_soil_policy_payload
        ),
    )
    _validate_context_compatibility(
        ctx,
        source_name=str(manifest_path),
        raw_site_encodings_variants=payload["site_encodings"].get("variants"),
    )
    return ctx


def trace_contributing_records(
    context: ExperimentContext,
    psa_bundle: PsaV2Bundle,
) -> dict[str, dict[float, list[str]]]:
    """Rastreia os ``record_id`` contribuintes por estação e período a partir do contexto.

    Valida que os hashes do ``psa_bundle`` coincidem com ``context.input_hashes``,
    restringe a busca a ``train_pre_lof_record_ids`` (sem incluir teste) e aplica
    a máscara esparsa publicada para retornar ``{station_key: {period_s: [record_id, ...]}}``.
    """
    _validate_context_compatibility(context)
    if psa_bundle.version != context.publication_version:
        raise ValueError(
            f"Publicação PSA incompatível: contexto espera '{context.publication_version}', "
            f"recebido '{psa_bundle.version}'."
        )

    for key, expected_hash in psa_bundle.artifact_hashes.items():
        ctx_hash = context.input_hashes.get(key)
        if ctx_hash != expected_hash:
            raise ValueError(
                f"Divergência de hash para o artefato '{key}' ao rastrear contribuições: "
                f"esperado {ctx_hash!r}, obtido {expected_hash!r}."
            )

    period_to_idx = {
        float(val): idx
        for idx, val in enumerate(psa_bundle.spectra_df["period_s"].astype(float).tolist())
    }
    missing_periods = [p for p in context.period_grid if float(p) not in period_to_idx]
    if missing_periods:
        raise ValueError(
            f"Períodos do contexto ausentes na grade PSA: {missing_periods[:5]}."
        )
    selected_idx = [period_to_idx[float(p)] for p in context.period_grid]

    train_pre_ids = set(context.split["train_pre_lof_record_ids"])
    series_lookup, spectra_values_by_series = _prepare_masked_series_arrays(
        train_pre_ids, psa_bundle, selected_idx
    )

    rec_df = psa_bundle.records_df[
        psa_bundle.records_df["record_id"].astype(str).isin(train_pre_ids)
    ]
    station_to_records: dict[str, list[str]] = {}
    for station, group in rec_df.groupby(rec_df["station_key"].astype(str)):
        station_to_records[str(station)] = sorted(group["record_id"].astype(str).unique())

    contributions: dict[str, dict[float, list[str]]] = {}
    for station in sorted(context.support_counts.columns):
        station_records = station_to_records.get(str(station), [])
        if not station_records:
            raise ValueError(
                f"Divergência de suporte ao rastrear '{station}': "
                "nenhum registro de treino pré-LOF encontrado em psa_records."
            )
        comp_mats = [
            np.vstack(
                [spectra_values_by_series[series_lookup[(rid, comp)]] for rid in station_records]
            )
            for comp in EXPECTED_COMPONENT_ROLES
        ]
        valid_mask = np.logical_and.reduce([np.isfinite(m) for m in comp_mats])

        by_period: dict[float, list[str]] = {}
        for p_pos, period_s in enumerate(context.period_grid):
            contrib_ids = [
                station_records[r_pos]
                for r_pos in range(len(station_records))
                if valid_mask[r_pos, p_pos]
            ]
            expected_count = int(context.support_counts.loc[float(period_s), str(station)])
            if len(contrib_ids) != expected_count:
                raise ValueError(
                    f"Divergência de suporte ao rastrear '{station}' em {period_s}s: "
                    f"esperado {expected_count}, encontrado {len(contrib_ids)}."
                )
            by_period[float(period_s)] = contrib_ids
        contributions[str(station)] = by_period

    return contributions


def assign_site_encodings_from_context(
    df: pd.DataFrame,
    context: ExperimentContext,
    variants: str | Sequence[str] = "all",
) -> pd.DataFrame:
    """Atribui codificações de sítio (PSA e/ou ``soil_class``) sem exigir PSA.

    Parâmetros
    ----------
    df:
        DataFrame contendo a coluna ``station_key``.
    context:
        Contexto experimental ``v7`` validado.
    variants:
        ``"all"``, um único ``variant_id`` (incluindo ``"soil_class"``), um
        ``encoding_mode`` (``"hard_kmeans"``, ``"kmeans_dist"`` ou ``"wpca"``)
        ou uma sequência de ``variant_id``.

    Retorno
    -------
    pd.DataFrame
        Cópia de ``df`` com colunas ``str`` (``soil_class``), ``int``
        (``hard_kmeans``) e ``float64`` (``kmeans_dist`` e ``wpca``).
    """
    _validate_context_compatibility(context)
    if "station_key" not in df.columns:
        raise ValueError("DataFrame de entrada exige a coluna 'station_key'.")

    available_specs = context.site_encoding_specs
    if isinstance(variants, str):
        if variants == "all":
            selected_ids = list(available_specs.keys())
        elif variants in SITE_ENCODING_MODES:
            selected_ids = [
                vid
                for vid, spec in available_specs.items()
                if spec.encoding_mode == variants
            ]
            if not selected_ids:
                raise ValueError(
                    f"Modo de codificação '{variants}' não foi persistido neste ExperimentContext "
                    f"(disponíveis: {sorted({s.encoding_mode for s in available_specs.values()})})."
                )
        elif variants in available_specs:
            selected_ids = [variants]
        else:
            raise ValueError(
                f"Variante ou modo de codificação inexistente para atribuição: {variants!r} "
                f"(disponíveis: {sorted(available_specs.keys())})."
            )
    else:
        if not isinstance(variants, Sequence) or isinstance(variants, (bytes, bytearray)) or not variants:
            raise ValueError(
                f"Seleção de variantes inválida: {variants!r}; esperado 'all', "
                "variant_id, encoding_mode ou sequência não vazia de variant_id."
            )
        selected_ids = []
        for item in variants:
            if not isinstance(item, str) or item not in available_specs:
                raise ValueError(
                    f"Variante inexistente para atribuição: {item!r} "
                    f"(disponíveis: {sorted(available_specs.keys())})."
                )
            if item not in selected_ids:
                selected_ids.append(item)

    out = df.copy()
    for vid in selected_ids:
        out = apply_site_encoding_map(
            out,
            context.site_encoding_maps[vid],
            available_specs[vid],
        )
    return out


def assign_clusters_from_context(
    df: pd.DataFrame,
    context: ExperimentContext,
    *,
    cluster_col: str = "all",
) -> pd.DataFrame:
    """Atribui rótulos de cluster a partir de ``ExperimentContext`` sem exigir PSA.

    Estações conhecidas recebem o mesmo ``cluster_id`` persistido; qualquer
    ``station_key`` ausente do mapa levanta ``ValueError`` sem adaptar o mapa
    com dados do novo Evento.
    """
    _validate_context_compatibility(context)
    if "station_key" not in df.columns:
        raise ValueError("DataFrame de entrada exige a coluna 'station_key'.")
    requested_reps = _resolve_requested_representations(cluster_col, {})
    if not requested_reps:
        raise ValueError(
            f"Coluna de cluster inválida para atribuição: {cluster_col!r}."
        )

    out = df.copy()
    for rep in requested_reps:
        vid = REP_TO_CLUSTER_COL[rep]
        if vid not in context.site_encoding_specs:
            raise ValueError(
                f"Representação '{rep}' (variante '{vid}') não foi persistida neste "
                f"ExperimentContext (disponíveis: {sorted(context.site_encoding_specs.keys())})."
            )
        out = apply_site_encoding_map(
            out,
            context.site_encoding_maps[vid],
            context.site_encoding_specs[vid],
        )
    return out


MODEL_BINDING_SCHEMA_VERSION = "psa_v2_model_binding_v7"


def _build_split_protocol_binding(context: ExperimentContext) -> dict[str, Any]:
    split_info = context.split["split_info"]
    envelope = split_info["magnitude_envelope"]
    return {
        "protocol_id": str(split_info["protocol_id"]),
        "protocol_version": str(split_info["protocol_version"]),
        "target_test_ratio_rational": dict(split_info["target_test_ratio_rational"]),
        "random_state": int(split_info["random_state"]),
        "strata_ids": [str(s["stratum_id"]) for s in split_info["strata_definitions"]],
        "criteria_hierarchy": list(split_info["criteria_hierarchy"]),
        "magnitude_envelope_policy": str(envelope["policy"]),
        "train_pre_lof_mw_range": [
            float(envelope["train_pre_lof_min_mw"]),
            float(envelope["train_pre_lof_max_mw"]),
        ],
    }


def validate_binding_structure(
    binding: dict[str, Any],
    *,
    source_name: str = "vínculo de modelo",
) -> None:
    """Valida estrutura e versão de contrato de um vínculo ``.meta.json`` (``v7``).

    Parâmetros
    ----------
    binding:
        Dicionário carregado do arquivo de vínculo ``.meta.json``.
    source_name:
        Rótulo de origem exibido nas mensagens de diagnóstico.

    Exceções
    --------
    ValueError
        Levantada quando o vínculo não é um objeto JSON, usa versão de contrato
        incompatível (``v1``–``v6``), contém a chave removida ``test_event_count``
        ou omite/corrompe campos obrigatórios (``site_encoding_policy``,
        ``variant_id``, ``variant_binding`` ou ``split_protocol``).
    """
    if not isinstance(binding, dict):
        raise ValueError(f"Vínculo inválido em '{source_name}': esperado objeto JSON.")
    if "test_event_count" in binding or (
        isinstance(binding.get("split_protocol"), dict)
        and "test_event_count" in binding["split_protocol"]
    ):
        raise ValueError(
            f"Vínculo incompatível em '{source_name}': 'test_event_count' foi "
            f"removido do protocolo estratificado '{SPLIT_PROTOCOL_ID}'."
        )
    if binding.get("binding_schema_version") != MODEL_BINDING_SCHEMA_VERSION:
        raise ValueError(
            f"Versão de vínculo incompatível em '{source_name}': "
            f"{binding.get('binding_schema_version')!r} (esperado "
            f"{MODEL_BINDING_SCHEMA_VERSION!r} para o protocolo '{SPLIT_PROTOCOL_ID}'). "
            "Modelos de protocolos anteriores (v1-v6) não são compatíveis; regenere o "
            "contexto com prepare_data(use_v2=True) e re-treine os modelos vinculados."
        )

    required_fields = {
        "binding_schema_version",
        "context_schema_version",
        "context_hash",
        "publication_version",
        "analysis_magnitude_column",
        "model_num_features",
        "site_encoding_policy",
        "split_protocol",
        "input_hashes",
        "variant_id",
        "variant_binding",
    }
    missing = sorted(required_fields - set(binding.keys()))
    if missing:
        raise ValueError(
            f"Vínculo de modelo inválido ou legado em '{source_name}' "
            f"(campos ausentes: {missing}). Regenere o contexto com "
            "prepare_data(use_v2=True) e re-treine os modelos vinculados."
        )

    _validate_feature_list(
        binding["model_num_features"],
        field_name="model_num_features",
        source_name=source_name,
    )
    validated_policy = _validate_site_encoding_policy(
        binding["site_encoding_policy"],
        source_name=source_name,
    )

    bound_variant_id = binding.get("variant_id")
    variant_binding = binding.get("variant_binding")
    if bound_variant_id is None:
        if variant_binding is not None:
            raise ValueError(
                f"Campo 'variant_binding' deve ser nulo em '{source_name}' quando 'variant_id' é None."
            )
    else:
        if not isinstance(bound_variant_id, str) or not bound_variant_id.strip():
            raise ValueError(
                f"Campo 'variant_id' inválido em '{source_name}': {bound_variant_id!r}."
            )
        if not isinstance(variant_binding, dict):
            raise ValueError(
                f"Campo 'variant_binding' ausente ou inválido em '{source_name}' "
                f"para modelo com variante {bound_variant_id!r}."
            )
        req_vb = {
            "variant_id",
            "encoding_mode",
            "representation",
            "feature_cols",
            "is_categorical",
            "k",
            "profile_method",
        }
        missing_vb = sorted(req_vb - set(variant_binding.keys()))
        if missing_vb:
            raise ValueError(
                f"Campo 'variant_binding' incompleto em '{source_name}'; "
                f"campos ausentes: {missing_vb}."
            )
        if variant_binding.get("variant_id") != bound_variant_id:
            raise ValueError(
                f"Divergência entre 'variant_id' ({bound_variant_id!r}) e "
                f"'variant_binding.variant_id' ({variant_binding.get('variant_id')!r}) "
                f"em '{source_name}'."
            )
        if bound_variant_id == SOIL_CLASS_VARIANT_ID:
            if variant_binding.get("encoding_mode") != SOIL_CLASS_SPEC.encoding_mode:
                raise ValueError(
                    f"Modo inválido em 'variant_binding' para '{SOIL_CLASS_VARIANT_ID}' "
                    f"em '{source_name}': {variant_binding.get('encoding_mode')!r}."
                )
            if variant_binding.get("representation") != SOIL_CLASS_SPEC.representation:
                raise ValueError(
                    f"Representação inválida em 'variant_binding' para '{SOIL_CLASS_VARIANT_ID}' "
                    f"em '{source_name}': {variant_binding.get('representation')!r}."
                )
            raw_cols = variant_binding.get("feature_cols")
            if not isinstance(raw_cols, list) or tuple(raw_cols) != SOIL_CLASS_SPEC.feature_cols:
                raise ValueError(
                    f"Campo 'variant_binding.feature_cols' incompatível em '{source_name}': "
                    f"{raw_cols!r} (esperado {list(SOIL_CLASS_SPEC.feature_cols)!r})."
                )
            is_cat = _require_strict_bool(
                variant_binding.get("is_categorical"),
                field_name="variant_binding.is_categorical",
                source_name=source_name,
            )
            if is_cat is not True:
                raise ValueError(
                    f"Campo 'variant_binding.is_categorical' incompatível em '{source_name}': "
                    f"{is_cat!r} (esperado True)."
                )
            if variant_binding.get("k") is not None:
                raise ValueError(
                    f"Campo 'variant_binding.k' deve ser None para '{SOIL_CLASS_VARIANT_ID}' "
                    f"em '{source_name}' (recebido {variant_binding.get('k')!r})."
                )
            if variant_binding.get("profile_method") != REPORTED_SOIL_TAXONOMY_VERSION:
                raise ValueError(
                    f"Campo 'variant_binding.profile_method' incompatível em '{source_name}': "
                    f"{variant_binding.get('profile_method')!r} "
                    f"(esperado {REPORTED_SOIL_TAXONOMY_VERSION!r})."
                )
        else:
            rep = variant_binding.get("representation")
            if isinstance(rep, str):
                _reject_removed_representation(rep)
            if rep not in REP_PROFILE_METHODS:
                raise ValueError(
                    f"Representação desconhecida em 'variant_binding' de '{source_name}': {rep!r}."
                )
            mode = variant_binding.get("encoding_mode")
            if mode not in SITE_ENCODING_MODES:
                raise ValueError(
                    f"Modo desconhecido em 'variant_binding' de '{source_name}': {mode!r}."
                )
            k_val = variant_binding.get("k")
            if isinstance(k_val, bool) or not isinstance(k_val, int) or k_val < 1:
                raise ValueError(
                    f"Campo 'variant_binding.k' inválido em '{source_name}': {k_val!r}."
                )
            expected_spec = build_site_encoding_spec(str(rep), str(mode), int(k_val))
            if bound_variant_id != expected_spec.variant_id:
                raise ValueError(
                    f"Divergência entre 'variant_id' ({bound_variant_id!r}) e "
                    f"identificador canônico esperado ({expected_spec.variant_id!r}) em '{source_name}'."
                )
            raw_cols = variant_binding.get("feature_cols")
            if not isinstance(raw_cols, list) or tuple(raw_cols) != expected_spec.feature_cols:
                raise ValueError(
                    f"Campo 'variant_binding.feature_cols' incompatível em '{source_name}': "
                    f"{raw_cols!r} (esperado {list(expected_spec.feature_cols)!r})."
                )
            is_cat = _require_strict_bool(
                variant_binding.get("is_categorical"),
                field_name="variant_binding.is_categorical",
                source_name=source_name,
            )
            if is_cat is not expected_spec.is_categorical:
                raise ValueError(
                    f"Campo 'variant_binding.is_categorical' incompatível em '{source_name}': "
                    f"{is_cat!r} (esperado {expected_spec.is_categorical!r})."
                )
            expected_method = REP_PROFILE_METHODS[str(rep)]
            if variant_binding.get("profile_method") != expected_method:
                raise ValueError(
                    f"Campo 'variant_binding.profile_method' incompatível em '{source_name}': "
                    f"{variant_binding.get('profile_method')!r} (esperado {expected_method!r})."
                )
            if rep not in validated_policy["active_representations"]:
                raise ValueError(
                    f"Representação '{rep}' em 'variant_binding' não está ativa em "
                    f"'site_encoding_policy.active_representations' de '{source_name}'."
                )
            if mode not in validated_policy["encoding_modes"]:
                raise ValueError(
                    f"Modo '{mode}' em 'variant_binding' não está ativo em "
                    f"'site_encoding_policy.encoding_modes' de '{source_name}'."
                )
            if int(k_val) != int(validated_policy["k_values"][str(rep)]):
                raise ValueError(
                    f"K em 'variant_binding' ({k_val}) diverge de "
                    f"'site_encoding_policy.k_values[{rep!r}]' ({validated_policy['k_values'][str(rep)]}) "
                    f"em '{source_name}'."
                )

    proto = binding.get("split_protocol")
    required_proto = {
        "protocol_id",
        "protocol_version",
        "target_test_ratio_rational",
        "random_state",
        "strata_ids",
        "criteria_hierarchy",
        "magnitude_envelope_policy",
        "train_pre_lof_mw_range",
    }
    if not isinstance(proto, dict) or not required_proto.issubset(proto.keys()):
        raise ValueError(
            f"Metadados do protocolo de split ausentes ou inválidos em '{source_name}'."
        )
    if proto.get("magnitude_envelope_policy") != MAGNITUDE_ENVELOPE_POLICY:
        raise ValueError(
            f"Política de envelope inválida em '{source_name}' "
            f"(magnitude_envelope_policy={proto.get('magnitude_envelope_policy')!r}, "
            f"esperado {MAGNITUDE_ENVELOPE_POLICY!r})."
        )
    mw_range = proto.get("train_pre_lof_mw_range")
    if (
        not isinstance(mw_range, list)
        or len(mw_range) != 2
        or not all(_is_finite_non_bool_number(v) for v in mw_range)
        or float(mw_range[0]) > float(mw_range[1])
    ):
        raise ValueError(
            f"Faixa 'train_pre_lof_mw_range' inválida em '{source_name}': "
            f"{mw_range!r} (esperado [min_mw, max_mw] finito não-booleano com min <= max)."
        )


def build_model_binding(
    context: ExperimentContext,
    *,
    variant_id: str | None = None,
    cluster_col: str | None = None,
) -> dict[str, Any]:
    """Cria metadados de vínculo ``v7`` entre um modelo e o ``ExperimentContext``.

    Parâmetros
    ----------
    context:
        Contexto experimental ``v7`` validado.
    variant_id:
        Identificador canônico da variante de codificação (ou ``None``/``'none'``
        para o modelo baseline).
    cluster_col:
        Alias legado para ``variant_id`` quando ``variant_id`` é ``None``.

    Retorno
    -------
    dict[str, Any]
        Dicionário pronto para serialização em ``.meta.json`` sob o esquema
        ``psa_v2_model_binding_v7``.

    Exceções
    --------
    ValueError
        Levantada quando ``variant_id`` e ``cluster_col`` conflitam, ou quando
        a variante informada é desconhecida ou ausente em ``context``.
    """
    _validate_context_compatibility(context)
    if variant_id is not None and cluster_col is not None and str(variant_id) != str(cluster_col):
        raise ValueError(
            f"Argumentos conflitantes em build_model_binding: variant_id={variant_id!r}, "
            f"cluster_col={cluster_col!r}."
        )
    raw_id = variant_id if variant_id is not None else cluster_col
    resolved_variant_id = None if raw_id in (None, "none") else str(raw_id)
    variant_binding: dict[str, Any] | None = None
    if resolved_variant_id is not None:
        if resolved_variant_id not in context.site_encoding_specs:
            raise ValueError(
                f"Variante desconhecida ou ausente no ExperimentContext para vínculo: "
                f"{resolved_variant_id!r}."
            )
        spec = context.site_encoding_specs[resolved_variant_id]
        if resolved_variant_id == SOIL_CLASS_VARIANT_ID:
            variant_binding = {
                "variant_id": spec.variant_id,
                "encoding_mode": spec.encoding_mode,
                "representation": spec.representation,
                "feature_cols": list(spec.feature_cols),
                "is_categorical": bool(spec.is_categorical),
                "k": None,
                "profile_method": REPORTED_SOIL_TAXONOMY_VERSION,
            }
        else:
            rep = spec.representation
            meta = context.representations[rep]
            variant_binding = {
                "variant_id": spec.variant_id,
                "encoding_mode": spec.encoding_mode,
                "representation": spec.representation,
                "feature_cols": list(spec.feature_cols),
                "is_categorical": bool(spec.is_categorical),
                "k": int(context.site_encoding_policy["k_values"][rep]),
                "profile_method": str(meta["profile_method"]),
            }

    return {
        "binding_schema_version": MODEL_BINDING_SCHEMA_VERSION,
        "context_schema_version": context.schema_version,
        "context_hash": context.context_hash,
        "publication_version": context.publication_version,
        "analysis_magnitude_column": context.analysis_magnitude_column,
        "model_num_features": list(context.model_num_features),
        "site_encoding_policy": dict(context.site_encoding_policy),
        "split_protocol": _build_split_protocol_binding(context),
        "input_hashes": dict(context.input_hashes),
        "variant_id": resolved_variant_id,
        "variant_binding": variant_binding,
    }


def validate_model_binding(
    binding: dict[str, Any],
    context: ExperimentContext,
    *,
    expected_variant_id: str | None = None,
    expected_cluster_col: str | None = None,
) -> None:
    """Valida se o vínculo ``v7`` de um modelo é compatível com ``context``.

    Parâmetros
    ----------
    binding:
        Dicionário de vínculo ``.meta.json`` carregado.
    context:
        Contexto experimental ``v7`` de referência.
    expected_variant_id:
        Variante esperada para o pipeline carregado (quando informada, exige
        correspondência exata com ``binding['variant_id']``).
    expected_cluster_col:
        Alias legado usado quando ``expected_variant_id`` é ``None``.

    Exceções
    --------
    ValueError
        Levantada diante de qualquer divergência de esquema, protocolo de split,
        publicação, magnitude de análise, ``model_num_features``, hashes de entrada,
        ``site_encoding_policy``, ``variant_binding`` ou ``context_hash``.
    """
    _validate_context_compatibility(context)
    validate_binding_structure(binding)

    if binding.get("context_schema_version") != context.schema_version:
        raise ValueError(
            "Versão de esquema do contexto incompatível entre modelo "
            f"({binding.get('context_schema_version')!r}) e contexto "
            f"({context.schema_version!r})."
        )

    expected_proto = _build_split_protocol_binding(context)
    actual_proto = binding["split_protocol"]
    if (
        actual_proto.get("protocol_id") != expected_proto["protocol_id"]
        or actual_proto.get("protocol_version") != expected_proto["protocol_version"]
    ):
        raise ValueError(
            "Protocolo de split incompatível entre modelo "
            f"({actual_proto.get('protocol_id')!r} v{actual_proto.get('protocol_version')}) "
            f"e contexto ({expected_proto['protocol_id']!r} v{expected_proto['protocol_version']})."
        )
    if actual_proto.get("target_test_ratio_rational") != expected_proto["target_test_ratio_rational"]:
        raise ValueError(
            "Alvo racional (target_test_ratio_rational) incompatível entre modelo "
            f"({actual_proto.get('target_test_ratio_rational')!r}) e contexto "
            f"({expected_proto['target_test_ratio_rational']!r})."
        )
    if int(actual_proto.get("random_state", -1)) != expected_proto["random_state"]:
        raise ValueError(
            "Semente (random_state) do protocolo incompatível entre modelo "
            f"({actual_proto.get('random_state')!r}) e contexto "
            f"({expected_proto['random_state']!r})."
        )
    if (
        actual_proto.get("strata_ids") != expected_proto["strata_ids"]
        or actual_proto.get("criteria_hierarchy") != expected_proto["criteria_hierarchy"]
    ):
        raise ValueError(
            "Definição de estratos ou hierarquia de critérios incompatível entre "
            "modelo e contexto atual."
        )
    if actual_proto.get("magnitude_envelope_policy") != expected_proto["magnitude_envelope_policy"]:
        raise ValueError(
            "Política de envelope (magnitude_envelope_policy) incompatível entre modelo "
            f"({actual_proto.get('magnitude_envelope_policy')!r}) e contexto "
            f"({expected_proto['magnitude_envelope_policy']!r})."
        )
    actual_mw_range = [float(v) for v in actual_proto["train_pre_lof_mw_range"]]
    if actual_mw_range != expected_proto["train_pre_lof_mw_range"]:
        raise ValueError(
            "Faixa de magnitude do treino (train_pre_lof_mw_range) incompatível entre modelo "
            f"({actual_mw_range!r}) e contexto ({expected_proto['train_pre_lof_mw_range']!r})."
        )

    if binding.get("publication_version") != context.publication_version:
        raise ValueError(
            f"Publicação incompatível entre modelo ({binding.get('publication_version')!r}) "
            f"e contexto ({context.publication_version!r})."
        )
    if binding.get("analysis_magnitude_column") != context.analysis_magnitude_column:
        raise ValueError(
            "Magnitude de análise incompatível entre modelo "
            f"({binding.get('analysis_magnitude_column')!r}) e contexto "
            f"({context.analysis_magnitude_column!r})."
        )
    if binding.get("model_num_features") != context.model_num_features:
        raise ValueError(
            "Conjunto/ordem posicional de 'model_num_features' incompatível entre modelo "
            f"({binding.get('model_num_features')!r}) e contexto "
            f"({context.model_num_features!r})."
        )
    if binding.get("input_hashes") != context.input_hashes:
        raise ValueError(
            "Hashes dos insumos incompatíveis entre modelo e contexto atual."
        )
    if binding.get("site_encoding_policy") != context.site_encoding_policy:
        raise ValueError(
            "Política de codificação (site_encoding_policy) incompatível entre modelo "
            f"({binding.get('site_encoding_policy')!r}) e contexto "
            f"({context.site_encoding_policy!r})."
        )

    resolved_expected = expected_variant_id if expected_variant_id is not None else expected_cluster_col
    bound_variant_id = binding.get("variant_id")
    if resolved_expected is not None and bound_variant_id != resolved_expected:
        raise ValueError(
            f"Variante incompatível: modelo usa {bound_variant_id!r}, "
            f"esperado {resolved_expected!r}."
        )
    if bound_variant_id is not None:
        if bound_variant_id not in context.site_encoding_specs:
            raise ValueError(
                f"Variante '{bound_variant_id}' vinculada ao modelo não existe no contexto."
            )
        vb = binding.get("variant_binding") or {}
        spec = context.site_encoding_specs[bound_variant_id]
        if bound_variant_id == SOIL_CLASS_VARIANT_ID:
            expected_k: int | None = None
            expected_method = REPORTED_SOIL_TAXONOMY_VERSION
        else:
            expected_k = int(context.site_encoding_policy["k_values"][spec.representation])
            expected_method = context.representations[spec.representation].get("profile_method")
        if (
            vb.get("encoding_mode") != spec.encoding_mode
            or vb.get("representation") != spec.representation
            or tuple(vb.get("feature_cols", ())) != spec.feature_cols
            or vb.get("is_categorical") is not spec.is_categorical
            or vb.get("k") != expected_k
            or vb.get("profile_method") != expected_method
        ):
            raise ValueError(
                f"Configuração de 'variant_binding' incompatível para '{bound_variant_id}' "
                f"entre modelo ({vb!r}) e contexto."
            )

    if binding.get("context_hash") != context.context_hash:
        raise ValueError(
            "Identificador do experimento (context_hash) incompatível entre modelo e contexto."
        )


def format_preparation_summary(prepared: PreparedData) -> str:
    """Formata resumo diagnóstico da preparação v0005 com protocolo, objetivos e estratos.

    Assume que ``prepared.diagnostics['counts']`` contém as contagens básicas
    da população. Quando ``prepared.split_info`` ou os DataFrames de partição
    estão ausentes (ex.: ``run_split=False``), exibe apenas o resumo da
    população sem a seção de protocolo, objetivos e estratos.
    """
    counts = prepared.diagnostics["counts"]
    use_lof = (prepared.diagnostics.get("config") or {}).get("use_lof", True)
    lines = [
        "1. Preparação compartilhada (contrato PSA v2 / v0005) concluída:",
        f"   -> Publicação PSA: {prepared.diagnostics.get('publication_version')}",
        f"   -> Magnitude da análise: {config.ANALYSIS_MAGNITUDE_COLUMN}",
        f"   -> Atributos numéricos do modelo: {', '.join(config.V2_MODEL_NUM_FEATURES)}",
        f"   -> Registros no catálogo: {counts['catalog_records']}",
        f"   -> Registros elegíveis: {counts['eligible_records']}",
    ]
    if not use_lof:
        lines.append("   -> LOF: desativado")

    split_info = prepared.split_info
    df_train_pre = prepared.train_pre_lof_df
    df_train = prepared.train_df
    df_test = prepared.test_df
    if split_info is not None and df_train_pre is not None and df_train is not None and df_test is not None:
        ratio_rational = split_info.get("target_test_ratio_rational") or {}
        ratio_str = (
            f"{ratio_rational.get('numerator')}/{ratio_rational.get('denominator')}"
            if "numerator" in ratio_rational and "denominator" in ratio_rational
            else str(split_info.get("target_test_ratio"))
        )
        lines.append(
            f"   -> Protocolo de split: {split_info.get('protocol_id')} "
            f"(v{split_info.get('protocol_version')}) | Alvo: {ratio_str} | "
            f"Semente: {split_info.get('random_state')}"
        )
        if use_lof:
            lines.append(
                f"   -> Registros - Treino pré-LOF: {len(df_train_pre)} | "
                f"Removidos LOF: {counts.get('lof_removed_records', len(df_train_pre) - len(df_train))} | "
                f"Treino pós-LOF: {len(df_train)} | Teste: {len(df_test)}"
            )
            lines.append(
                f"   -> Eventos (seismic_id) - Treino pré-LOF: {df_train_pre['seismic_id'].nunique()} | "
                f"Treino pós-LOF: {df_train['seismic_id'].nunique()} | "
                f"Teste: {df_test['seismic_id'].nunique()}"
            )
        else:
            lines.append(
                f"   -> Registros - Treino: {len(df_train)} | "
                f"Removidos LOF: 0 (LOF desativado) | "
                f"Teste: {len(df_test)}"
            )
            lines.append(
                f"   -> Eventos (seismic_id) - Treino: {df_train['seismic_id'].nunique()} | "
                f"Teste: {df_test['seismic_id'].nunique()}"
            )
        split_counts = split_info.get("counts") or {}
        lines.append(
            f"   -> Estações - Treino: {split_counts.get('train_stations', df_train_pre['station_key'].nunique())} | "
            f"Teste: {split_counts.get('test_stations', df_test['station_key'].nunique())}"
        )
        overlap = set(df_train_pre["seismic_id"]).intersection(set(df_test["seismic_id"]))
        lines.append(f"   -> Sobreposição de seismic_id entre Treino e Teste: {len(overlap)}")

        envelope = split_info.get("magnitude_envelope")
        if isinstance(envelope, dict):
            train_envelope_label = "Treino pré-LOF" if use_lof else "Treino"
            lines.append(
                f"   -> Envelope de {envelope.get('magnitude_column', config.ANALYSIS_MAGNITUDE_COLUMN)} "
                f"({envelope.get('policy')}): "
                f"{train_envelope_label} [{envelope.get('train_pre_lof_min_mw')}, "
                f"{envelope.get('train_pre_lof_max_mw')}] | "
                f"Teste [{envelope.get('test_min_mw')}, {envelope.get('test_max_mw')}]"
            )

        obj_rational = split_info.get("objective_vector_rational") or []
        if obj_rational:
            obj_header = (
                "   -> Seis objetivos lexicográficos (pré-LOF):"
                if use_lof
                else "   -> Seis objetivos lexicográficos:"
            )
            lines.append(obj_header)
            for idx, item in enumerate(obj_rational, start=1):
                lines.append(
                    f"      {idx}. {item['criterion']}: "
                    f"{item['numerator']}/{item['denominator']} ({item['float_value']:.6f})"
                )

        strata = split_info.get("strata") or {}
        post_lof_by_stratum = counts.get("train_post_lof_by_stratum") or {}
        if strata:
            lines.append("   -> Distribuição por Estrato de magnitude (Registros / Eventos):")
            for stratum_id, stratum_data in strata.items():
                eligible = stratum_data["eligible"]
                pre_lof = stratum_data["train_pre_lof"]
                post_lof = post_lof_by_stratum.get(stratum_id, {})
                test_stratum = stratum_data["test"]
                if use_lof:
                    train_stratum_summary = (
                        f"Pré-LOF {pre_lof['records']}R/{pre_lof['events']}E | "
                        f"Pós-LOF {post_lof.get('records', '?')}R/{post_lof.get('events', '?')}E | "
                    )
                else:
                    train_stratum_summary = f"Treino {pre_lof['records']}R/{pre_lof['events']}E | "
                lines.append(
                    f"      - {stratum_data['label']} [{stratum_id}]: "
                    f"Elegível {eligible['records']}R/{eligible['events']}E | "
                    f"{train_stratum_summary}"
                    f"Teste {test_stratum['records']}R/{test_stratum['events']}E "
                    f"(fração R={test_stratum['stratum_test_fraction_records']:.3f}, "
                    f"E={test_stratum['stratum_test_fraction_events']:.3f})"
                )

    clustering_diag = prepared.diagnostics.get("clustering")
    if isinstance(clustering_diag, dict):
        policy = clustering_diag.get("clustering_policy") or {}
        k_values = clustering_diag.get("k_values") or {}
        k_summary = ", ".join(f"{rep}={k}" for rep, k in k_values.items())
        reps = clustering_diag.get("representations") or []
        modes = clustering_diag.get("encoding_modes") or []
        lines.append(
            f"   -> Política de perfis/clusterização: "
            f"perfil={policy.get('profile_method')}, "
            f"ponderação={policy.get('period_weighting')}, "
            f"escala={policy.get('scaling_policy')}, "
            f"n_init={policy.get('n_init', clustering_diag.get('n_init'))}"
        )
        if reps:
            lines.append(f"   -> Perfis espectrais ativos: {', '.join(str(r) for r in reps)}")
        if modes:
            lines.append(f"   -> Modos de codificação: {', '.join(str(m) for m in modes)}")
        if k_summary:
            lines.append(f"   -> Clusters/componentes configurados (K): {k_summary}")
        wpca_evr = prepared.wpca_explained_variance or clustering_diag.get("wpca_explained_variance")
        if isinstance(wpca_evr, dict) and wpca_evr:
            evr_parts = [
                f"{rep}={100.0 * sum(vals):.2f}% ({len(vals)} comp.)"
                for rep, vals in wpca_evr.items()
            ]
            lines.append(f"   -> Variância explicada wPCA: {', '.join(evr_parts)}")

    return "\n".join(lines)
