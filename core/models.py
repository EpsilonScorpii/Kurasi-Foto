"""Typed data models for the image deduplication and quality selection pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ImageRecord:
    """Metadata and lightweight preview of a validated input image."""

    id: str
    filename: str
    source_path: Optional[str]
    raw_bytes: Optional[bytes]
    sha256: str
    file_size_bytes: int
    width: int
    height: int
    megapixels: float
    exif_oriented: bool
    format_ext: str
    thumbnail_rgb: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class ImageFeatures:
    """Compact classical visual features extracted once per image."""

    image_id: str
    sha256: str
    width: int
    height: int
    phash_bits: np.ndarray               # shape (64,), bool
    hsv_hist_hs: np.ndarray              # normalized 2D H-S histogram
    hsv_hist_spatial: np.ndarray         # normalized 2x2 grid HSV histogram
    gray_ssim: np.ndarray                # shape (256, 256), uint8
    orb_keypoints_xy: np.ndarray         # shape (K, 2), float32
    orb_descriptors: Optional[np.ndarray]  # shape (K, 32), uint8 or None


@dataclass
class PairSimilarity:
    """Detailed similarity breakdown between two images."""

    id_a: str
    id_b: str
    is_exact_duplicate: bool
    stage1_passed: bool
    phash_sim: float
    hsv_sim: float
    ssim_sim: float
    orb_good_matches: int
    orb_inliers: int
    orb_inlier_ratio: float
    orb_score: float
    final_similarity: float
    match_reason: str


@dataclass
class QualityBreakdown:
    """No-Reference IQA 5-pillar scores (0-100) and raw diagnostic metrics."""

    image_id: str
    sharpness_score: float
    exposure_score: float
    noise_score: float
    contrast_score: float
    resolution_compression_score: float
    total_score: float

    # Raw diagnostics for Bedah Algoritma & academic evaluation
    raw_laplacian_top30: float
    raw_tenengrad_top30: float
    raw_sharpness_global: float
    raw_sharpness_noise_penalty: float
    raw_mean_luminance: float
    raw_dark_clip_ratio: float
    raw_bright_clip_ratio: float
    raw_noise_sigma: float
    raw_rms_contrast: float
    raw_dynamic_range: float
    raw_entropy: float
    raw_megapixels: float
    raw_blockiness: float


@dataclass
class PhotoGroup:
    """A cluster of similar photos (or a singleton unique photo) ranked by quality."""

    group_id: str
    is_singleton: bool
    image_ids: List[str]
    recommended_best_id: str
    tie_breaker_used: bool
    tie_breaker_reason: str
    avg_intra_similarity: float
    min_intra_similarity: float


@dataclass
class SkippedFile:
    """Record of an input file that was skipped due to format or corruption."""

    filename: str
    reason: str


@dataclass
class PipelineResult:
    """Complete output of an end-to-end similarity + quality selection run."""

    records: Dict[str, ImageRecord]
    qualities: Dict[str, QualityBreakdown]
    pair_similarities: Dict[Tuple[str, str], PairSimilarity]
    similarity_matrix: np.ndarray
    ordered_ids: List[str]
    similar_groups: List[PhotoGroup]
    unique_groups: List[PhotoGroup]
    skipped_files: List[SkippedFile]
    elapsed_seconds: float
    preset_name: str
    similarity_threshold: float
    linkage_method: str
