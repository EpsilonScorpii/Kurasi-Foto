"""Core Classical Digital Image Processing engine for Similar Photo Detection & Best Quality Selection."""

from .clustering import cluster_and_rank_photos
from .config import (
    QUALITY_PRESETS,
    SIMILARITY_PRESETS,
    SUPPORTED_EXTENSIONS,
    QualityWeights,
    SimilarityPreset,
)
from .exporter import (
    ExportSummary,
    build_summary_csv,
    export_to_local_folder,
    export_to_zip_bytes,
    resolve_selected_records,
)
from .io_utils import load_record_bgr
from .models import (
    ImageFeatures,
    ImageRecord,
    PairSimilarity,
    PhotoGroup,
    PipelineResult,
    QualityBreakdown,
    SkippedFile,
)
from .pipeline import (
    ExtractedBatch,
    extract_batch_from_folder,
    extract_batch_from_uploads,
    run_grouping_and_ranking,
    run_pipeline_on_folder,
    run_pipeline_on_uploads,
)
from .quality import evaluate_image_quality, reweight_quality_breakdown
from .similarity import compare_image_pair, compute_similarity_matrix, extract_image_features
from .visualize import (
    compute_sharpness_heatmap_rgb,
    render_dct_phash_figure,
    render_luminance_histogram_figure,
    render_orb_matches_rgb,
    render_pillar_comparison_figure,
)

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "SIMILARITY_PRESETS",
    "QUALITY_PRESETS",
    "SimilarityPreset",
    "QualityWeights",
    "ImageRecord",
    "ImageFeatures",
    "PairSimilarity",
    "QualityBreakdown",
    "PhotoGroup",
    "SkippedFile",
    "PipelineResult",
    "ExtractedBatch",
    "ExportSummary",
    "load_record_bgr",
    "extract_image_features",
    "compare_image_pair",
    "compute_similarity_matrix",
    "cluster_and_rank_photos",
    "evaluate_image_quality",
    "reweight_quality_breakdown",
    "extract_batch_from_folder",
    "extract_batch_from_uploads",
    "run_grouping_and_ranking",
    "run_pipeline_on_folder",
    "run_pipeline_on_uploads",
    "compute_sharpness_heatmap_rgb",
    "render_luminance_histogram_figure",
    "render_orb_matches_rgb",
    "render_pillar_comparison_figure",
    "render_dct_phash_figure",
    "resolve_selected_records",
    "build_summary_csv",
    "export_to_zip_bytes",
    "export_to_local_folder",
]
