"""Automated tests for the 3-layer evaluation loaders, metrics, and report plots."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.io_utils import load_record_bgr
from core.pipeline import run_grouping_and_ranking
from eval.loaders import (
    build_smoke_benchmark,
    extract_labeled_dataset,
    load_copydays_benchmark,
    load_custom_burst_benchmark,
    load_tid2013_records,
)
from eval.metrics import (
    evaluate_best_pick,
    evaluate_clustering,
    evaluate_nriqa_vs_mos,
    sweep_similarity_thresholds,
)
from eval.report_plots import (
    plot_algorithm_walkthrough,
    plot_nriqa_vs_mos,
    plot_similarity_distribution,
    plot_threshold_sweep,
)
from tests.test_core import _encode_jpeg, _make_rich_scene


def test_smoke_benchmark_metrics_and_plots(tmp_path: Path) -> None:
    ds = build_smoke_benchmark(tmp_path / "smoke")
    assert len(ds.items) == 20  # 3 groups x 6 variants + 2 unique controls

    batch, gt_groups, gt_bests, _ = extract_labeled_dataset(ds)
    res = run_grouping_and_ranking(batch, preset_key="balanced")

    cm = evaluate_clustering(res, gt_groups)
    assert cm.pairwise_precision >= 0.90
    assert cm.pairwise_recall >= 0.90
    assert cm.pairwise_f1 >= 0.90
    assert cm.bcubed_f1 >= 0.90

    bp = evaluate_best_pick(res, gt_groups, gt_bests)
    assert bp.evaluated_groups == 3
    assert bp.nriqa_top1_accuracy == 1.0
    assert bp.end_to_end_accuracy == 1.0

    sweep_df = sweep_similarity_thresholds(
        batch, gt_groups, thresholds=(0.55, 0.70, 0.85), linkage_method="average"
    )
    assert len(sweep_df) == 3
    assert set(sweep_df.columns) >= {"threshold", "pairwise_f1", "bcubed_f1"}

    # Verify publication plots render cleanly to PNG
    fig1 = plot_threshold_sweep(sweep_df, save_path=tmp_path / "fig_sweep.png")
    plt.close(fig1)
    assert (tmp_path / "fig_sweep.png").is_file()

    fig2 = plot_similarity_distribution(res, gt_groups, save_path=tmp_path / "fig_dist.png")
    plt.close(fig2)
    assert (tmp_path / "fig_dist.png").is_file()

    grp = res.similar_groups[0]
    best_id = grp.recommended_best_id
    other_id = grp.image_ids[-1]
    fig3 = plot_algorithm_walkthrough(
        load_record_bgr(res.records[best_id]),
        load_record_bgr(res.records[other_id]),
        res.qualities[best_id],
        res.qualities[other_id],
        res.records[best_id].filename,
        res.records[other_id].filename,
        save_path=tmp_path / "fig_walk.png",
    )
    plt.close(fig3)
    assert (tmp_path / "fig_walk.png").is_file()


def test_copydays_tid2013_and_custom_burst_loaders(tmp_path: Path) -> None:
    scene_a = _make_rich_scene(21, size=(320, 420))
    scene_b = _make_rich_scene(73, size=(320, 420))

    # 1. Mock INRIA Copydays directory (original + jpegqual + crop 20% & 70%)
    cd_root = tmp_path / "copydays"
    (cd_root / "original").mkdir(parents=True)
    (cd_root / "jpegqual").mkdir(parents=True)
    (cd_root / "crop").mkdir(parents=True)

    cv2.imwrite(str(cd_root / "original" / "200000.jpg"), scene_a, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    (cd_root / "jpegqual" / "200001.jpg").write_bytes(_encode_jpeg(scene_a, quality=15))
    # 20% mild crop (should be included) vs 70% extreme crop (should be excluded by max_crop_pct=30)
    cv2.imwrite(str(cd_root / "crop" / "200020.jpg"), scene_a[25:-25, 35:-35])
    cv2.imwrite(str(cd_root / "crop" / "200070.jpg"), scene_a[110:-110, 140:-140])

    cv2.imwrite(str(cd_root / "original" / "200100.jpg"), scene_b, [int(cv2.IMWRITE_JPEG_QUALITY), 96])
    (cd_root / "jpegqual" / "200101.jpg").write_bytes(_encode_jpeg(scene_b, quality=15))

    ds_cd = load_copydays_benchmark(cd_root, max_groups=10, max_crop_pct=30)
    assert ds_cd is not None
    # 200070.jpg (70% crop) must be excluded -> 5 total items
    names_cd = [it.display_name for it in ds_cd.items]
    assert len(ds_cd.items) == 5
    assert all("200070" not in n for n in names_cd)

    # 2. Mock TID2013 directory with mos_with_names.txt
    tid_root = tmp_path / "tid2013"
    (tid_root / "distorted_images").mkdir(parents=True)
    cv2.imwrite(str(tid_root / "distorted_images" / "i01_08_1.bmp"), scene_a)
    cv2.imwrite(str(tid_root / "distorted_images" / "i01_08_3.bmp"), cv2.GaussianBlur(scene_a, (7, 7), 1.8))
    cv2.imwrite(str(tid_root / "distorted_images" / "i01_08_5.bmp"), cv2.GaussianBlur(scene_a, (19, 19), 5.0))
    (tid_root / "mos_with_names.txt").write_text(
        "6.40 i01_08_1.bmp\n4.20 i01_08_3.bmp\n1.80 i01_08_5.bmp\n",
        encoding="utf-8",
    )

    tid_recs = load_tid2013_records(tid_root, distortion_codes=(8,), max_references=5)
    assert tid_recs is not None and len(tid_recs) == 3

    df_mos = pd.DataFrame(
        [
            {"scene_id": "I01", "distortion_name": "Gaussian blur", "mos": 6.4, "pred_score": 82.0},
            {"scene_id": "I01", "distortion_name": "Gaussian blur", "mos": 4.2, "pred_score": 60.0},
            {"scene_id": "I01", "distortion_name": "Gaussian blur", "mos": 1.8, "pred_score": 32.0},
        ]
    )
    corr = evaluate_nriqa_vs_mos(df_mos)
    assert corr.overall_srcc > 0.99
    assert corr.within_scene_top1_accuracy == 1.0
    fig_mos = plot_nriqa_vs_mos(df_mos, corr, save_path=tmp_path / "fig_mos.png")
    plt.close(fig_mos)
    assert (tmp_path / "fig_mos.png").is_file()

    # 3. Mock Custom Burst folder with _unique and best_labels.csv
    cb_root = tmp_path / "custom_burst"
    (cb_root / "pantai").mkdir(parents=True)
    (cb_root / "_unique").mkdir(parents=True)
    cv2.imwrite(str(cb_root / "pantai" / "shot_sharp.png"), scene_a)
    cv2.imwrite(str(cb_root / "pantai" / "shot_blur.png"), cv2.GaussianBlur(scene_a, (13, 13), 4.0))
    cv2.imwrite(str(cb_root / "_unique" / "other.png"), scene_b)
    (cb_root / "best_labels.csv").write_text("group_name,best_filename\npantai,shot_sharp.png\n", encoding="utf-8")

    ds_cb = load_custom_burst_benchmark(cb_root)
    assert ds_cb is not None and len(ds_cb.items) == 3
    best_items = [it for it in ds_cb.items if it.gt_group == "pantai" and it.is_gt_best]
    assert len(best_items) == 1 and best_items[0].path.name == "shot_sharp.png"
