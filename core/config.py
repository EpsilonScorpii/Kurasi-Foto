"""Configuration constants, similarity presets, and quality weighting presets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Working dimensions to balance classical DIP accuracy and 5-200 photo speed
QUALITY_WORK_MAX_DIM = 1024
ORB_MAX_DIM = 640
ORB_NFEATURES = 600
SSIM_SIZE: Tuple[int, int] = (256, 256)
THUMBNAIL_MAX_DIM = 480

# Tie-breaker threshold (in 0-100 quality points)
TIE_BREAKER_MARGIN = 0.25


@dataclass(frozen=True)
class SimilarityPreset:
    """Parameters governing 2-stage similarity detection and clustering."""

    key: str
    label: str
    description: str
    threshold: float          # Minimum fused similarity to cluster (distance = 1 - threshold)
    phash_gate: float         # Stage 1 OR-gate minimum pHash Hamming similarity
    hsv_gate: float           # Stage 1 OR-gate minimum HSV histogram similarity
    linkage: str              # Agglomerative linkage: 'average' or 'complete'


SIMILARITY_PRESETS: Dict[str, SimilarityPreset] = {
    "strict": SimilarityPreset(
        key="strict",
        label="Ketat (Near-Duplicate)",
        description="Hanya mengelompokkan duplikat, kompresi ulang, resize, atau burst yang sangat identik.",
        threshold=0.82,
        phash_gate=0.68,
        hsv_gate=0.68,
        linkage="complete",
    ),
    "balanced": SimilarityPreset(
        key="balanced",
        label="Seimbang (Default)",
        description="Ideal untuk near-duplicate (Level 1) dan foto burst/multi-take dengan geseran ringan (Level 2).",
        threshold=0.70,
        phash_gate=0.56,
        hsv_gate=0.58,
        linkage="average",
    ),
    "loose": SimilarityPreset(
        key="loose",
        label="Longgar (Burst Lebar)",
        description="Toleransi lebih besar terhadap pergeseran sudut, crop ringan (10-30%), dan perubahan pencahayaan.",
        threshold=0.58,
        phash_gate=0.46,
        hsv_gate=0.46,
        linkage="average",
    ),
}


@dataclass(frozen=True)
class QualityWeights:
    """Weights for the 5 classical No-Reference IQA pillars (normalized internally)."""

    sharpness: float = 0.35
    exposure: float = 0.20
    noise: float = 0.15
    contrast: float = 0.15
    resolution_compression: float = 0.15

    def normalized(self) -> "QualityWeights":
        total = (
            self.sharpness
            + self.exposure
            + self.noise
            + self.contrast
            + self.resolution_compression
        )
        if total <= 0:
            return QualityWeights()
        return QualityWeights(
            sharpness=self.sharpness / total,
            exposure=self.exposure / total,
            noise=self.noise / total,
            contrast=self.contrast / total,
            resolution_compression=self.resolution_compression / total,
        )

    def as_dict(self) -> Dict[str, float]:
        norm = self.normalized()
        return {
            "sharpness": norm.sharpness,
            "exposure": norm.exposure,
            "noise": norm.noise,
            "contrast": norm.contrast,
            "resolution_compression": norm.resolution_compression,
        }


QUALITY_PRESETS: Dict[str, Tuple[str, QualityWeights]] = {
    "balanced": (
        "Seimbang (Default 35/20/15/15/15)",
        QualityWeights(0.35, 0.20, 0.15, 0.15, 0.15),
    ),
    "sharpness": (
        "Prioritas Tajam (50/15/15/10/10)",
        QualityWeights(0.50, 0.15, 0.15, 0.10, 0.10),
    ),
    "resolution": (
        "Prioritas Resolusi & Asli (25/15/15/10/35)",
        QualityWeights(0.25, 0.15, 0.15, 0.10, 0.35),
    ),
}
