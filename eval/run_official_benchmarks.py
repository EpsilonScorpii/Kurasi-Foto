"""Run all 4 official evaluations, save benchmark_results.json, and generate report figures."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import QualityWeights
from core.io_utils import decode_image_bytes, load_record_bgr
from core.pipeline import run_grouping_and_ranking, run_pipeline_on_folder
from core.quality import evaluate_image_quality
from core.visualize import render_dct_phash_figure, render_luminance_histogram_figure
from eval import (
    TID2013_CORE_DISTORTIONS,
    build_smoke_benchmark,
    evaluate_best_pick,
    evaluate_clustering,
    evaluate_nriqa_vs_mos,
    extract_labeled_dataset,
    load_copydays_benchmark,
    load_tid2013_records,
    plot_algorithm_walkthrough,
    plot_burst_case_study,
    plot_nriqa_vs_mos,
    plot_similarity_distribution,
    plot_system_architecture_diagram,
    plot_threshold_sweep,
    plot_tid2013_per_distortion_srcc,
    sweep_similarity_thresholds,
)

FIG_DIR = PROJECT_ROOT / "eval" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = PROJECT_ROOT / "eval" / "benchmark_results.json"


def main() -> None:
    t_start = time.perf_counter()
    results = {}

    # 0. Architecture diagram
    print("[0/4] Generating architecture diagram...")
    fig_arch = plot_system_architecture_diagram(save_path=FIG_DIR / "arch_pipeline.png")
    plt.close(fig_arch)

    # 1. Smoke Benchmark (20 controlled degraded photos from real course images)
    print("[1/4] Running Smoke Benchmark (20 photos)...")
    smoke_ds = build_smoke_benchmark(PROJECT_ROOT / "eval" / "smoke_sample")
    smoke_batch, smoke_gt_g, smoke_gt_b, _ = extract_labeled_dataset(smoke_ds)
    smoke_res = run_grouping_and_ranking(smoke_batch, preset_key="balanced")
    smoke_cm = evaluate_clustering(smoke_res, smoke_gt_g)
    smoke_bp = evaluate_best_pick(smoke_res, smoke_gt_g, smoke_gt_b)
    smoke_sweep = sweep_similarity_thresholds(smoke_batch, smoke_gt_g, linkage_method="average")

    fig = plot_threshold_sweep(
        smoke_sweep,
        title="Smoke Benchmark — Sensitivitas Ambang Kemiripan (Average Linkage)",
        save_path=FIG_DIR / "smoke_threshold_sweep.png",
    )
    plt.close(fig)
    fig = plot_similarity_distribution(
        smoke_res,
        smoke_gt_g,
        title="Smoke Benchmark — Distribusi Skor Kemiripan",
        save_path=FIG_DIR / "smoke_similarity_dist.png",
    )
    plt.close(fig)

    grp0 = smoke_res.similar_groups[0]
    best_id, worst_id = grp0.recommended_best_id, grp0.image_ids[-1]
    bgr_best = load_record_bgr(smoke_res.records[best_id])
    bgr_worst = load_record_bgr(smoke_res.records[worst_id])
    fig = plot_algorithm_walkthrough(
        bgr_best,
        bgr_worst,
        smoke_res.qualities[best_id],
        smoke_res.qualities[worst_id],
        smoke_res.records[best_id].filename,
        smoke_res.records[worst_id].filename,
        save_path=FIG_DIR / "smoke_algorithm_walkthrough.png",
    )
    plt.close(fig)
    fig = render_luminance_histogram_figure(
        bgr_best, smoke_res.qualities[best_id], title=smoke_res.records[best_id].filename
    )
    fig.savefig(FIG_DIR / "smoke_histogram_best.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    fig = render_dct_phash_figure(bgr_best, title=f"2D-DCT & pHash — {smoke_res.records[best_id].filename}")
    fig.savefig(FIG_DIR / "smoke_dct_phash.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    results["smoke"] = {
        "n_photos": len(smoke_res.ordered_ids),
        "elapsed_seconds": round(smoke_res.elapsed_seconds, 2),
        "similar_groups": len(smoke_res.similar_groups),
        "unique_groups": len(smoke_res.unique_groups),
        "pairwise_precision": round(smoke_cm.pairwise_precision, 4),
        "pairwise_recall": round(smoke_cm.pairwise_recall, 4),
        "pairwise_f1": round(smoke_cm.pairwise_f1, 4),
        "bcubed_f1": round(smoke_cm.bcubed_f1, 4),
        "exact_groups": f"{smoke_cm.exact_group_matches}/{smoke_cm.total_gt_multi_groups}",
        "nriqa_top1_hits": smoke_bp.nriqa_top1_hits,
        "evaluated_groups": smoke_bp.evaluated_groups,
        "nriqa_top1_accuracy": round(smoke_bp.nriqa_top1_accuracy, 4),
        "e2e_top1_accuracy": round(smoke_bp.end_to_end_accuracy, 4),
        "sweep": smoke_sweep.to_dict(orient="records"),
    }

    # 2. INRIA Copydays — Scenario A (original + jpegqual) & Scenario B (original + jpegqual + mild crop <=30%)
    print("[2/4] Running INRIA Copydays benchmarks (25 groups)...")
    cd_dir = PROJECT_ROOT / "datasets" / "copydays"

    # Scenario A: Pure JPEG compression (original + q10, q15, q30, q50, q75 = 150 photos)
    ds_cd_jpg = load_copydays_benchmark(
        cd_dir, max_groups=25, include_jpegqual=True, include_mild_crop=False, max_variants_per_group=5
    )
    b_jpg, gt_g_jpg, gt_b_jpg, _ = extract_labeled_dataset(ds_cd_jpg)
    r_jpg = run_grouping_and_ranking(b_jpg, preset_key="balanced")
    cm_jpg = evaluate_clustering(r_jpg, gt_g_jpg)
    bp_jpg = evaluate_best_pick(r_jpg, gt_g_jpg, gt_b_jpg)

    # Scenario B: Combined JPEG + mild crop <=30% (175 photos)
    ds_cd_all = load_copydays_benchmark(
        cd_dir, max_groups=25, include_jpegqual=True, include_mild_crop=True, max_crop_pct=30, max_variants_per_group=6
    )
    b_all, gt_g_all, gt_b_all, _ = extract_labeled_dataset(ds_cd_all)
    r_all = run_grouping_and_ranking(b_all, preset_key="balanced")
    cm_all = evaluate_clustering(r_all, gt_g_all)
    bp_all = evaluate_best_pick(r_all, gt_g_all, gt_b_all)
    cd_sweep = sweep_similarity_thresholds(b_all, gt_g_all, linkage_method="average")

    fig = plot_threshold_sweep(
        cd_sweep,
        title="INRIA Copydays (25 Grup, 175 Foto) — Sensitivitas Ambang Kemiripan",
        save_path=FIG_DIR / "copydays_threshold_sweep.png",
    )
    plt.close(fig)
    fig = plot_similarity_distribution(
        r_all,
        gt_g_all,
        title="INRIA Copydays (175 Foto) — Distribusi Skor Kemiripan",
        save_path=FIG_DIR / "copydays_similarity_dist.png",
    )
    plt.close(fig)

    # Compute similarity separation margin on Copydays
    same_s = [
        p.final_similarity
        for (a, b), p in r_all.pair_similarities.items()
        if gt_g_all[a] == gt_g_all[b]
    ]
    diff_s = [
        p.final_similarity
        for (a, b), p in r_all.pair_similarities.items()
        if gt_g_all[a] != gt_g_all[b]
    ]

    results["copydays_jpeg_only"] = {
        "n_photos": len(r_jpg.ordered_ids),
        "n_groups": 25,
        "elapsed_seconds": round(r_jpg.elapsed_seconds, 2),
        "pairwise_precision": round(cm_jpg.pairwise_precision, 4),
        "pairwise_recall": round(cm_jpg.pairwise_recall, 4),
        "pairwise_f1": round(cm_jpg.pairwise_f1, 4),
        "bcubed_f1": round(cm_jpg.bcubed_f1, 4),
        "exact_groups": f"{cm_jpg.exact_group_matches}/{cm_jpg.total_gt_multi_groups}",
        "nriqa_top1_hits": bp_jpg.nriqa_top1_hits,
        "evaluated_groups": bp_jpg.evaluated_groups,
        "nriqa_top1_accuracy": round(bp_jpg.nriqa_top1_accuracy, 4),
        "e2e_top1_accuracy": round(bp_jpg.end_to_end_accuracy, 4),
        "misses": [d for d in bp_jpg.details if not d["e2e_correct"]],
    }
    results["copydays_jpeg_crop"] = {
        "n_photos": len(r_all.ordered_ids),
        "n_groups": 25,
        "elapsed_seconds": round(r_all.elapsed_seconds, 2),
        "pairwise_precision": round(cm_all.pairwise_precision, 4),
        "pairwise_recall": round(cm_all.pairwise_recall, 4),
        "pairwise_f1": round(cm_all.pairwise_f1, 4),
        "bcubed_f1": round(cm_all.bcubed_f1, 4),
        "exact_groups": f"{cm_all.exact_group_matches}/{cm_all.total_gt_multi_groups}",
        "nriqa_top1_hits": bp_all.nriqa_top1_hits,
        "evaluated_groups": bp_all.evaluated_groups,
        "nriqa_top1_accuracy": round(bp_all.nriqa_top1_accuracy, 4),
        "e2e_top1_accuracy": round(bp_all.end_to_end_accuracy, 4),
        "min_same_sim": round(min(same_s), 4) if same_s else 0.0,
        "mean_same_sim": round(sum(same_s) / len(same_s), 4) if same_s else 0.0,
        "max_diff_sim": round(max(diff_s), 4) if diff_s else 0.0,
        "mean_diff_sim": round(sum(diff_s) / len(diff_s), 4) if diff_s else 0.0,
        "sweep": cd_sweep.to_dict(orient="records"),
        "misses": [d for d in bp_all.details if not d["e2e_correct"]],
    }

    # 3. TID2013 Full (25 references x 8 core distortions = 1,000 images)
    print("[3/4] Running TID2013 Full Benchmark (1,000 images across 25 references)...")
    t_tid = time.perf_counter()
    tid_recs = load_tid2013_records(
        PROJECT_ROOT / "datasets" / "tid2013",
        distortion_codes=TID2013_CORE_DISTORTIONS,
        max_references=25,
    )
    w_def = QualityWeights()
    tid_rows = []
    for rec in tid_recs:
        bgr, _ = decode_image_bytes(rec["path"].read_bytes())
        q = evaluate_image_quality(rec["filename"], bgr, w_def)
        tid_rows.append(
            {
                "scene_id": rec["scene_id"],
                "distortion_code": rec["distortion_code"],
                "distortion_name": rec["distortion_name"],
                "level": rec["level"],
                "mos": rec["mos"],
                "pred_score": q.total_score,
                "sharpness": q.sharpness_score,
                "exposure": q.exposure_score,
                "noise": q.noise_score,
                "contrast": q.contrast_score,
                "res_comp": q.resolution_compression_score,
            }
        )
    df_tid = pd.DataFrame(tid_rows)
    corr_all = evaluate_nriqa_vs_mos(df_tid)
    per_dist_rows = []
    for d_name, sub in df_tid.groupby("distortion_name"):
        cs = evaluate_nriqa_vs_mos(sub)
        per_dist_rows.append(
            {
                "Jenis Distorsi": d_name,
                "n": cs.n_samples,
                "Overall SRCC": round(cs.overall_srcc, 4),
                "Mean Within-Scene SRCC": round(cs.mean_within_scene_srcc, 4),
                "PLCC": round(cs.overall_plcc, 4),
                "KRCC": round(cs.overall_krcc, 4),
                "Top-1 Acc": round(cs.within_scene_top1_accuracy, 4),
                "Top-1 Hits": f"{cs.within_scene_top1_hits}/{cs.n_scenes}",
            }
        )
    per_dist_df = pd.DataFrame(per_dist_rows).sort_values("Mean Within-Scene SRCC", ascending=False)

    fig = plot_nriqa_vs_mos(
        df_tid, corr_all, save_path=FIG_DIR / "tid2013_nriqa_vs_mos.png"
    )
    plt.close(fig)
    fig = plot_tid2013_per_distortion_srcc(
        per_dist_df, save_path=FIG_DIR / "tid2013_per_distortion_srcc.png"
    )
    plt.close(fig)

    results["tid2013"] = {
        "n_images": corr_all.n_samples,
        "n_references": corr_all.n_scenes,
        "elapsed_seconds": round(time.perf_counter() - t_tid, 2),
        "overall_srcc": round(corr_all.overall_srcc, 4),
        "mean_within_scene_srcc": round(corr_all.mean_within_scene_srcc, 4),
        "overall_plcc": round(corr_all.overall_plcc, 4),
        "overall_krcc": round(corr_all.overall_krcc, 4),
        "within_scene_top1_accuracy": round(corr_all.within_scene_top1_accuracy, 4),
        "per_distortion": per_dist_df.to_dict(orient="records"),
    }

    # 4. Real Smartphone Burst Photos (39 photos in datasets/custom_burst)
    print("[4/4] Running Real Smartphone Burst Case Study (39 photos)...")
    _, cb_res = run_pipeline_on_folder(
        PROJECT_ROOT / "datasets" / "custom_burst", preset_key="balanced"
    )
    fig = plot_burst_case_study(cb_res, max_groups=3, save_path=FIG_DIR / "burst_case_study.png")
    plt.close(fig)

    total_bytes = sum(r.file_size_bytes for r in cb_res.records.values())
    kept_ids = [g.recommended_best_id for g in cb_res.similar_groups] + [
        g.recommended_best_id for g in cb_res.unique_groups
    ]
    kept_bytes = sum(cb_res.records[i].file_size_bytes for i in kept_ids)
    saved_bytes = total_bytes - kept_bytes

    group_rows = []
    for g in cb_res.similar_groups:
        best_r = cb_res.records[g.recommended_best_id]
        best_q = cb_res.qualities[g.recommended_best_id]
        worst_r = cb_res.records[g.image_ids[-1]]
        worst_q = cb_res.qualities[g.image_ids[-1]]
        group_rows.append(
            {
                "group_id": g.group_id,
                "size": len(g.image_ids),
                "avg_sim": round(g.avg_intra_similarity, 3),
                "min_sim": round(g.min_intra_similarity, 3),
                "best_file": best_r.filename,
                "best_score": round(best_q.total_score, 1),
                "best_sharpness": round(best_q.sharpness_score, 1),
                "worst_file": worst_r.filename,
                "worst_score": round(worst_q.total_score, 1),
                "tie_breaker_used": g.tie_breaker_used,
                "tie_breaker_reason": g.tie_breaker_reason,
                "members": [
                    {
                        "filename": cb_res.records[i].filename,
                        "total": round(cb_res.qualities[i].total_score, 1),
                        "sharpness": round(cb_res.qualities[i].sharpness_score, 1),
                        "exposure": round(cb_res.qualities[i].exposure_score, 1),
                        "noise": round(cb_res.qualities[i].noise_score, 1),
                        "size_mb": round(cb_res.records[i].file_size_bytes / 1_048_576, 2),
                    }
                    for i in g.image_ids
                ],
            }
        )

    results["custom_burst"] = {
        "n_valid": len(cb_res.ordered_ids),
        "n_skipped": len(cb_res.skipped_files),
        "elapsed_seconds": round(cb_res.elapsed_seconds, 2),
        "similar_groups_count": len(cb_res.similar_groups),
        "photos_in_similar_groups": sum(len(g.image_ids) for g in cb_res.similar_groups),
        "unique_count": len(cb_res.unique_groups),
        "unique_files": [
            {
                "filename": cb_res.records[g.recommended_best_id].filename,
                "score": round(cb_res.qualities[g.recommended_best_id].total_score, 1),
                "resolution": f"{cb_res.records[g.recommended_best_id].width}x{cb_res.records[g.recommended_best_id].height}",
            }
            for g in cb_res.unique_groups
        ],
        "redundant_photos": len(cb_res.ordered_ids) - len(kept_ids),
        "total_mb": round(total_bytes / 1_048_576, 2),
        "kept_mb": round(kept_bytes / 1_048_576, 2),
        "saved_mb": round(saved_bytes / 1_048_576, 2),
        "saved_pct": round((saved_bytes / max(1, total_bytes)) * 100.0, 1),
        "groups": group_rows,
    }

    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALL_BENCHMARKS_DONE in {time.perf_counter() - t_start:.1f}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
