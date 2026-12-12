"""End-to-end classical image deduplication & best-quality selection pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .clustering import cluster_and_rank_photos
from .config import SIMILARITY_PRESETS, QualityWeights, SimilarityPreset
from .io_utils import (
    build_image_record_from_bytes,
    build_image_record_from_path,
    iter_folder_sources,
)
from .models import (
    ImageFeatures,
    ImageRecord,
    PairSimilarity,
    PipelineResult,
    QualityBreakdown,
    SkippedFile,
)
from .quality import evaluate_image_quality, reweight_quality_breakdown
from .similarity import compute_similarity_matrix, extract_image_features

ProgressCallback = Optional[Callable[[float, str], None]]


@dataclass
class ExtractedBatch:
    """Reusable extracted features & raw NR-IQA metrics for instant re-clustering/re-weighting."""

    ordered_ids: List[str]
    records: Dict[str, ImageRecord]
    features: Dict[str, ImageFeatures]
    base_qualities: Dict[str, QualityBreakdown]
    skipped_files: List[SkippedFile]
    extraction_seconds: float
    similarity_cache: Dict[
        Tuple[float, float], Tuple[np.ndarray, Dict[Tuple[str, str], PairSimilarity]]
    ] = field(default_factory=dict)


def _notify(cb: ProgressCallback, progress: float, message: str) -> None:
    if cb is not None:
        cb(float(np.clip(progress, 0.0, 1.0)), message)


def extract_batch_from_folder(
    folder_path: str | Path,
    recursive: bool = False,
    progress_cb: ProgressCallback = None,
) -> ExtractedBatch:
    """Stream-load images from a local folder, extracting features and quality per image."""
    t0 = time.perf_counter()
    valid_sources, skipped = iter_folder_sources(folder_path, recursive=recursive)

    ordered_ids: List[str] = []
    records: Dict[str, ImageRecord] = {}
    features: Dict[str, ImageFeatures] = {}
    base_qualities: Dict[str, QualityBreakdown] = {}
    default_weights = QualityWeights()

    total = max(1, len(valid_sources))
    for idx, (display_name, file_path) in enumerate(valid_sources, start=1):
        _notify(
            progress_cb,
            (idx - 1) / total,
            f"Mengekstrak fitur & kualitas ({idx}/{len(valid_sources)}): {display_name}",
        )
        image_id = f"img_{idx:04d}"
        try:
            record, bgr = build_image_record_from_path(image_id, display_name, file_path)
            feat = extract_image_features(record, bgr)
            qual = evaluate_image_quality(image_id, bgr, default_weights)
        except Exception as exc:
            skipped.append(SkippedFile(filename=display_name, reason=str(exc)))
            continue

        ordered_ids.append(image_id)
        records[image_id] = record
        features[image_id] = feat
        base_qualities[image_id] = qual

    _notify(progress_cb, 1.0, "Ekstraksi fitur & penilaian kualitas selesai.")
    return ExtractedBatch(
        ordered_ids=ordered_ids,
        records=records,
        features=features,
        base_qualities=base_qualities,
        skipped_files=skipped,
        extraction_seconds=time.perf_counter() - t0,
    )


def extract_batch_from_uploads(
    files: Sequence[Tuple[str, bytes]],
    progress_cb: ProgressCallback = None,
) -> ExtractedBatch:
    """Stream-load uploaded (filename, raw_bytes) pairs into an ExtractedBatch."""
    t0 = time.perf_counter()
    ordered_ids: List[str] = []
    records: Dict[str, ImageRecord] = {}
    features: Dict[str, ImageFeatures] = {}
    base_qualities: Dict[str, QualityBreakdown] = {}
    skipped: List[SkippedFile] = []
    default_weights = QualityWeights()

    total = max(1, len(files))
    for idx, (filename, raw_bytes) in enumerate(files, start=1):
        _notify(
            progress_cb,
            (idx - 1) / total,
            f"Mengekstrak fitur & kualitas ({idx}/{len(files)}): {filename}",
        )
        image_id = f"img_{idx:04d}"
        try:
            record, bgr = build_image_record_from_bytes(image_id, filename, raw_bytes)
            feat = extract_image_features(record, bgr)
            qual = evaluate_image_quality(image_id, bgr, default_weights)
        except Exception as exc:
            skipped.append(SkippedFile(filename=filename, reason=str(exc)))
            continue

        ordered_ids.append(image_id)
        records[image_id] = record
        features[image_id] = feat
        base_qualities[image_id] = qual

    _notify(progress_cb, 1.0, "Ekstraksi fitur & penilaian kualitas selesai.")
    return ExtractedBatch(
        ordered_ids=ordered_ids,
        records=records,
        features=features,
        base_qualities=base_qualities,
        skipped_files=skipped,
        extraction_seconds=time.perf_counter() - t0,
    )


def run_grouping_and_ranking(
    batch: ExtractedBatch,
    preset_key: str = "balanced",
    threshold_override: Optional[float] = None,
    linkage_override: Optional[str] = None,
    quality_weights: Optional[QualityWeights] = None,
    progress_cb: ProgressCallback = None,
) -> PipelineResult:
    """Run pairwise similarity, agglomerative clustering, and quality ranking on an ExtractedBatch."""
    t0 = time.perf_counter()
    base_preset = SIMILARITY_PRESETS.get(preset_key, SIMILARITY_PRESETS["balanced"])
    eff_threshold = (
        float(threshold_override) if threshold_override is not None else base_preset.threshold
    )
    eff_linkage = linkage_override if linkage_override in ("average", "complete") else base_preset.linkage

    # Adjust Stage 1 gates gracefully if user lowers threshold below preset defaults
    eff_phash_gate = min(base_preset.phash_gate, max(0.40, eff_threshold - 0.14))
    eff_hsv_gate = min(base_preset.hsv_gate, max(0.40, eff_threshold - 0.12))
    active_preset = SimilarityPreset(
        key=base_preset.key,
        label=base_preset.label,
        description=base_preset.description,
        threshold=eff_threshold,
        phash_gate=eff_phash_gate,
        hsv_gate=eff_hsv_gate,
        linkage=eff_linkage,
    )

    weights = quality_weights if quality_weights is not None else QualityWeights()
    qualities: Dict[str, QualityBreakdown] = {
        iid: reweight_quality_breakdown(q, weights)
        for iid, q in batch.base_qualities.items()
    }

    gate_key = (round(eff_phash_gate, 4), round(eff_hsv_gate, 4))
    cached = batch.similarity_cache.get(gate_key)
    if cached is None:
        # Reuse any existing cached matrix computed with equal or looser Stage-1 gates
        for (c_ph, c_hs), val in batch.similarity_cache.items():
            if c_ph <= gate_key[0] + 1e-9 and c_hs <= gate_key[1] + 1e-9:
                cached = val
                break

    if cached is not None:
        sim_matrix, pair_map = cached
        _notify(progress_cb, 0.55, "Menggunakan cache matriks kemiripan...")
    else:
        _notify(progress_cb, 0.25, "Menghitung matriks kemiripan 2-tahap (pHash/HSV -> SSIM/ORB)...")
        sim_matrix, pair_map = compute_similarity_matrix(
            batch.ordered_ids, batch.features, active_preset
        )
        batch.similarity_cache[gate_key] = (sim_matrix, pair_map)

    _notify(progress_cb, 0.75, f"Mengelompokkan foto (Agglomerative {eff_linkage}-linkage)...")
    similar_groups, unique_groups = cluster_and_rank_photos(
        ordered_ids=batch.ordered_ids,
        similarity_matrix=sim_matrix,
        records=batch.records,
        qualities=qualities,
        similarity_threshold=eff_threshold,
        linkage_method=eff_linkage,
    )

    elapsed = batch.extraction_seconds + (time.perf_counter() - t0)
    _notify(progress_cb, 1.0, "Analisis selesai.")

    return PipelineResult(
        records=batch.records,
        qualities=qualities,
        pair_similarities=pair_map,
        similarity_matrix=sim_matrix,
        ordered_ids=batch.ordered_ids,
        similar_groups=similar_groups,
        unique_groups=unique_groups,
        skipped_files=batch.skipped_files,
        elapsed_seconds=elapsed,
        preset_name=active_preset.label,
        similarity_threshold=eff_threshold,
        linkage_method=eff_linkage,
    )


def run_pipeline_on_folder(
    folder_path: str | Path,
    preset_key: str = "balanced",
    threshold_override: Optional[float] = None,
    linkage_override: Optional[str] = None,
    quality_weights: Optional[QualityWeights] = None,
    recursive: bool = False,
    progress_cb: ProgressCallback = None,
) -> Tuple[ExtractedBatch, PipelineResult]:
    """Convenience end-to-end entrypoint for local folder analysis."""

    def cb_extract(p: float, msg: str) -> None:
        _notify(progress_cb, 0.70 * p, msg)

    def cb_group(p: float, msg: str) -> None:
        _notify(progress_cb, 0.70 + 0.30 * p, msg)

    batch = extract_batch_from_folder(folder_path, recursive=recursive, progress_cb=cb_extract)
    result = run_grouping_and_ranking(
        batch,
        preset_key=preset_key,
        threshold_override=threshold_override,
        linkage_override=linkage_override,
        quality_weights=quality_weights,
        progress_cb=cb_group,
    )
    return batch, result


def run_pipeline_on_uploads(
    files: Sequence[Tuple[str, bytes]],
    preset_key: str = "balanced",
    threshold_override: Optional[float] = None,
    linkage_override: Optional[str] = None,
    quality_weights: Optional[QualityWeights] = None,
    progress_cb: ProgressCallback = None,
) -> Tuple[ExtractedBatch, PipelineResult]:
    """Convenience end-to-end entrypoint for uploaded files."""

    def cb_extract(p: float, msg: str) -> None:
        _notify(progress_cb, 0.70 * p, msg)

    def cb_group(p: float, msg: str) -> None:
        _notify(progress_cb, 0.70 + 0.30 * p, msg)

    batch = extract_batch_from_uploads(files, progress_cb=cb_extract)
    result = run_grouping_and_ranking(
        batch,
        preset_key=preset_key,
        threshold_override=threshold_override,
        linkage_override=linkage_override,
        quality_weights=quality_weights,
        progress_cb=cb_group,
    )
    return batch, result
