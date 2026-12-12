"""Academic 3-layer evaluation package (INRIA Copydays, TID2013, Custom Burst)."""

from .loaders import (
    TID2013_CORE_DISTORTIONS,
    TID2013_DISTORTION_NAMES,
    LabeledBenchmarkItem,
    LabeledDataset,
    build_smoke_benchmark,
    extract_labeled_dataset,
    load_copydays_benchmark,
    load_custom_burst_benchmark,
    load_tid2013_records,
)
from .metrics import (
    BestPickMetrics,
    ClusteringMetrics,
    CorrelationMetrics,
    evaluate_best_pick,
    evaluate_clustering,
    evaluate_nriqa_vs_mos,
    sweep_similarity_thresholds,
)
from .report_plots import (
    plot_algorithm_walkthrough,
    plot_burst_case_study,
    plot_nriqa_vs_mos,
    plot_similarity_distribution,
    plot_system_architecture_diagram,
    plot_threshold_sweep,
    plot_tid2013_per_distortion_srcc,
)

__all__ = [
    "TID2013_CORE_DISTORTIONS",
    "TID2013_DISTORTION_NAMES",
    "LabeledBenchmarkItem",
    "LabeledDataset",
    "ClusteringMetrics",
    "BestPickMetrics",
    "CorrelationMetrics",
    "build_smoke_benchmark",
    "extract_labeled_dataset",
    "load_copydays_benchmark",
    "load_tid2013_records",
    "load_custom_burst_benchmark",
    "evaluate_clustering",
    "evaluate_best_pick",
    "evaluate_nriqa_vs_mos",
    "sweep_similarity_thresholds",
    "plot_threshold_sweep",
    "plot_similarity_distribution",
    "plot_nriqa_vs_mos",
    "plot_algorithm_walkthrough",
    "plot_system_architecture_diagram",
    "plot_tid2013_per_distortion_srcc",
    "plot_burst_case_study",
]
