"""Automated unit & integration tests for the classical DIP core engine."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from core.clustering import cluster_and_rank_photos
from core.config import SIMILARITY_PRESETS, QualityWeights
from core.exporter import build_summary_csv, export_to_local_folder, export_to_zip_bytes
from core.io_utils import compute_sha256, decode_image_bytes
from core.models import ImageRecord, QualityBreakdown
from core.pipeline import (
    run_grouping_and_ranking,
    run_pipeline_on_folder,
    run_pipeline_on_uploads,
)
from core.quality import evaluate_image_quality, reweight_quality_breakdown
from core.similarity import compare_image_pair, extract_image_features
from core.visualize import (
    compute_sharpness_heatmap_rgb,
    render_dct_phash_figure,
    render_luminance_histogram_figure,
    render_orb_matches_rgb,
    render_pillar_comparison_figure,
)


def _make_rich_scene(seed: int, size: tuple[int, int] = (480, 640)) -> np.ndarray:
    """Synthesize a crisp, natural-exposure, feature-rich scene with distinct palette & geometry."""
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Smooth varied background gradient with seed-specific base hue
    base = np.zeros((h, w, 3), dtype=np.float32)
    c1 = rng.integers(55, 195, size=3).astype(np.float32)
    c2 = rng.integers(55, 195, size=3).astype(np.float32)
    alpha = (0.6 * (yy / h) + 0.4 * (xx / w))[..., None]
    base = c1 * (1.0 - alpha) + c2 * alpha

    # Low-frequency smooth wave texture (not high-freq noise!)
    freq_x = float(rng.uniform(2.0, 5.0))
    freq_y = float(rng.uniform(2.0, 5.0))
    wave = 18.0 * np.sin(2.0 * np.pi * freq_x * xx / w) * np.cos(2.0 * np.pi * freq_y * yy / h)
    img = np.clip(base + wave[..., None], 25, 230).astype(np.uint8)

    # Draw distinct crisp geometric structures (giving rich corners for ORB + edges for Tenengrad)
    for _ in range(35):
        color = tuple(int(v) for v in rng.integers(20, 235, size=3))
        shape_type = int(rng.integers(0, 3))
        if shape_type == 0:
            x1, y1 = int(rng.integers(20, w - 80)), int(rng.integers(20, h - 80))
            x2 = min(w - 10, x1 + int(rng.integers(25, 110)))
            y2 = min(h - 10, y1 + int(rng.integers(25, 110)))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            cv2.rectangle(img, (x1, y1), (x2, y2), (15, 15, 15), 2)
        elif shape_type == 1:
            cx, cy = int(rng.integers(40, w - 40)), int(rng.integers(40, h - 40))
            rad = int(rng.integers(15, 55))
            cv2.circle(img, (cx, cy), rad, color, -1)
            cv2.circle(img, (cx, cy), rad, (240, 240, 240), 2)
        else:
            pts = np.stack(
                [rng.integers(30, w - 30, size=3), rng.integers(30, h - 30, size=3)], axis=1
            ).astype(np.int32)
            cv2.fillPoly(img, [pts], color)
            cv2.polylines(img, [pts], True, (25, 25, 25), 2)

    # Add crisp high-contrast architectural lines / text-like markers
    for k in range(5):
        px = int(rng.integers(30, w - 160))
        py = int(rng.integers(40, h - 40))
        cv2.putText(
            img,
            f"S{seed}-{k}",
            (px, py),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
    return img


def _encode_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return buf.tobytes()


def _encode_jpeg(bgr: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    assert ok
    return buf.tobytes()


def _make_motion_blur(bgr: np.ndarray, ksize: int = 19) -> np.ndarray:
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0 / ksize
    return cv2.filter2D(bgr, -1, kernel)


def test_exif_orientation_and_corrupt_skip(tmp_path: Path) -> None:
    scene = _make_rich_scene(101, size=(360, 480))
    rgb = cv2.cvtColor(scene, cv2.COLOR_BGR2RGB)

    # Save upright reference
    ref_path = tmp_path / "upright.jpg"
    Image.fromarray(rgb).save(ref_path, format="JPEG", quality=95)

    # Rotate 90 CCW physically and tag EXIF Orientation=6 (meaning rotate 90 CW on display)
    rot_pil = Image.fromarray(rgb).rotate(90, expand=True)
    exif = rot_pil.getexif()
    exif[274] = 6
    exif_path = tmp_path / "rotated_exif.jpg"
    rot_pil.save(exif_path, format="JPEG", quality=95, exif=exif)

    # Add corrupt JPEG and unsupported txt file
    (tmp_path / "corrupt.jpg").write_bytes(b"not a real jpeg file at all")
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")

    # Verify decode detects EXIF rotation and restores original orientation (480x360)
    bgr_exif, oriented = decode_image_bytes(exif_path.read_bytes())
    assert oriented is True
    assert bgr_exif.shape[:2] == (360, 480)

    # Verify pipeline skips corrupt + txt and groups upright with exif-corrected image
    _, result = run_pipeline_on_folder(tmp_path, preset_key="balanced")
    assert len(result.skipped_files) == 2
    assert len(result.similar_groups) == 1
    assert len(result.similar_groups[0].image_ids) == 2


def test_similarity_level1_and_level2_and_negatives() -> None:
    scene_a = _make_rich_scene(11)
    scene_b = _make_rich_scene(99)  # totally different scene

    # Level 1 variations of scene_a
    raw_orig = _encode_png(scene_a)
    raw_exact = bytes(raw_orig)
    raw_jpeg_low = _encode_jpeg(scene_a, quality=12)
    raw_resized = _encode_png(cv2.resize(scene_a, (320, 240), interpolation=cv2.INTER_AREA))
    raw_blur = _encode_png(cv2.GaussianBlur(scene_a, (15, 15), 4.5))
    raw_dark = _encode_png(np.clip(scene_a.astype(np.float32) * 0.45, 0, 255).astype(np.uint8))

    # Level 2 burst: slight rotation (3.5 deg) + 14% crop + mild shift
    h, w = scene_a.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 3.5, 1.04)
    M[0, 2] += 14.0
    M[1, 2] -= 10.0
    warped = cv2.warpAffine(scene_a, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    cropped_burst = warped[28 : h - 28, 36 : w - 36]
    raw_burst = _encode_jpeg(cropped_burst, quality=88)

    raw_diff = _encode_png(scene_b)

    uploads = [
        ("a_orig.png", raw_orig),
        ("a_exact.png", raw_exact),
        ("a_jpeg12.jpg", raw_jpeg_low),
        ("a_resized.png", raw_resized),
        ("a_blur.png", raw_blur),
        ("a_dark.png", raw_dark),
        ("a_burst_shift.jpg", raw_burst),
        ("b_different.png", raw_diff),
    ]
    _, result = run_pipeline_on_uploads(uploads, preset_key="balanced")

    # Expect exactly 1 similar group containing all 7 variants of scene_a, and 1 unique group for scene_b
    assert len(result.similar_groups) == 1, (
        f"Expected 1 similar group, got {len(result.similar_groups)} "
        f"(unique={len(result.unique_groups)})"
    )
    grp_names = {result.records[iid].filename for iid in result.similar_groups[0].image_ids}
    assert grp_names == {
        "a_orig.png",
        "a_exact.png",
        "a_jpeg12.jpg",
        "a_resized.png",
        "a_blur.png",
        "a_dark.png",
        "a_burst_shift.jpg",
    }
    assert len(result.unique_groups) == 1
    assert result.records[result.unique_groups[0].recommended_best_id].filename == "b_different.png"

    # Best pick must be one of the clean full-res originals (a_orig.png or a_exact.png)
    best_name = result.records[result.similar_groups[0].recommended_best_id].filename
    assert best_name in {"a_orig.png", "a_exact.png"}


def test_anti_chaining_agglomerative_clustering() -> None:
    """Verify A~B~C~D chain where ends are dissimilar does NOT collapse into one cluster."""
    ids = ["A", "B", "C", "D"]
    sim = np.array(
        [
            [1.00, 0.82, 0.40, 0.15],
            [0.82, 1.00, 0.80, 0.38],
            [0.40, 0.80, 1.00, 0.82],
            [0.15, 0.38, 0.82, 1.00],
        ],
        dtype=np.float32,
    )
    records = {
        iid: ImageRecord(
            id=iid,
            filename=f"{iid}.jpg",
            source_path=None,
            raw_bytes=b"",
            sha256=iid,
            file_size_bytes=1000,
            width=640,
            height=480,
            megapixels=0.307,
            exif_oriented=False,
            format_ext=".jpg",
        )
        for iid in ids
    }
    qualities = {
        iid: QualityBreakdown(
            image_id=iid,
            sharpness_score=80.0 - idx,
            exposure_score=80.0,
            noise_score=80.0,
            contrast_score=80.0,
            resolution_compression_score=80.0,
            total_score=80.0 - idx,
            raw_laplacian_top30=100.0,
            raw_tenengrad_top30=1000.0,
            raw_sharpness_global=75.0,
            raw_sharpness_noise_penalty=1.0,
            raw_mean_luminance=128.0,
            raw_dark_clip_ratio=0.0,
            raw_bright_clip_ratio=0.0,
            raw_noise_sigma=1.0,
            raw_rms_contrast=55.0,
            raw_dynamic_range=190.0,
            raw_entropy=7.2,
            raw_megapixels=0.307,
            raw_blockiness=1.0,
        )
        for idx, iid in enumerate(ids)
    }

    sim_groups, _ = cluster_and_rank_photos(
        ids, sim, records, qualities, similarity_threshold=0.70, linkage_method="average"
    )
    # Must split into {A, B} and {C, D}, NOT collapse into {A, B, C, D}
    group_sets = [set(g.image_ids) for g in sim_groups]
    assert len(group_sets) == 2
    assert {"A", "B"} in group_sets
    assert {"C", "D"} in group_sets


def test_nriqa_anti_noise_and_anti_bokeh_and_degradations() -> None:
    clean = _make_rich_scene(42, size=(600, 800))
    rng = np.random.default_rng(7)

    # 1. Gaussian blur & motion blur
    blurred = cv2.GaussianBlur(clean, (15, 15), 4.0)
    motion_blurred = _make_motion_blur(clean, ksize=19)

    # 2. Heavy additive Gaussian noise (classic trap for naive Laplacian!)
    noisy = np.clip(
        clean.astype(np.float32) + rng.normal(0.0, 26.0, size=clean.shape), 0, 255
    ).astype(np.uint8)

    # 3. Exposure failures (underexposed & overexposed)
    underexp = np.clip(clean.astype(np.float32) * 0.20, 0, 255).astype(np.uint8)
    overexp = np.clip(clean.astype(np.float32) * 1.9 + 70.0, 0, 255).astype(np.uint8)

    # 4. Low contrast hazy
    low_contrast = np.clip(128.0 + (clean.astype(np.float32) - 128.0) * 0.25, 0, 255).astype(
        np.uint8
    )

    # 5. Heavy JPEG compression (q=8) & low-res downscale
    jpeg_bad, _ = decode_image_bytes(_encode_jpeg(clean, quality=8))
    low_res = cv2.resize(clean, (240, 180), interpolation=cv2.INTER_AREA)

    # 6. Bokeh scene (sharp center elliptical subject ~30% area, smooth bokeh background) vs motion-blurred
    bokeh = cv2.GaussianBlur(clean, (25, 25), 7.5)
    mask = np.zeros(clean.shape[:2], dtype=np.float32)
    cv2.ellipse(mask, (400, 300), (190, 145), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (21, 21), 5.0)[..., None]
    bokeh = np.clip(clean.astype(np.float32) * mask + bokeh.astype(np.float32) * (1.0 - mask), 0, 255).astype(np.uint8)
    bokeh_motion_blur = _make_motion_blur(bokeh, ksize=15)

    q_clean = evaluate_image_quality("clean", clean)
    q_blur = evaluate_image_quality("blur", blurred)
    q_motion = evaluate_image_quality("motion", motion_blurred)
    q_noisy = evaluate_image_quality("noisy", noisy)
    q_under = evaluate_image_quality("under", underexp)
    q_over = evaluate_image_quality("over", overexp)
    q_hazy = evaluate_image_quality("hazy", low_contrast)
    q_jpeg = evaluate_image_quality("jpeg8", jpeg_bad)
    q_lowres = evaluate_image_quality("lowres", low_res)
    q_bokeh = evaluate_image_quality("bokeh", bokeh)
    q_bokeh_blur = evaluate_image_quality("bokeh_blur", bokeh_motion_blur)

    # Clean beats EVERY degraded version in total score
    for name, q_deg in [
        ("blur", q_blur),
        ("motion", q_motion),
        ("noisy", q_noisy),
        ("under", q_under),
        ("over", q_over),
        ("hazy", q_hazy),
        ("jpeg8", q_jpeg),
        ("lowres", q_lowres),
    ]:
        assert q_clean.total_score > q_deg.total_score, (
            f"Clean ({q_clean.total_score:.2f}) should beat {name} ({q_deg.total_score:.2f})"
        )

    # Specific pillar assertions
    assert q_clean.sharpness_score > q_blur.sharpness_score + 15.0
    assert q_clean.sharpness_score > q_noisy.sharpness_score, "Noise must NOT inflate sharpness!"
    assert q_clean.noise_score > q_noisy.noise_score + 30.0
    assert q_clean.exposure_score > q_under.exposure_score + 25.0
    assert q_clean.exposure_score > q_over.exposure_score + 25.0
    assert q_clean.contrast_score > q_hazy.contrast_score + 20.0
    assert q_clean.resolution_compression_score > q_jpeg.resolution_compression_score + 8.0
    assert q_clean.resolution_compression_score > q_lowres.resolution_compression_score + 10.0

    # Bokeh sharp subject must beat uniformly motion-blurred version
    assert q_bokeh.sharpness_score > q_bokeh_blur.sharpness_score + 10.0
    assert q_bokeh.total_score > q_bokeh_blur.total_score

    # Re-weighting without re-decoding works cleanly
    q_sharp_pref = reweight_quality_breakdown(q_clean, QualityWeights(0.8, 0.05, 0.05, 0.05, 0.05))
    assert 0.0 <= q_sharp_pref.total_score <= 100.0


def test_tie_breaker_and_lossless_export_and_visualizations(tmp_path: Path) -> None:
    scene_a = _make_rich_scene(55, size=(480, 640))
    scene_b = _make_rich_scene(77, size=(480, 640))

    raw_high = _encode_jpeg(scene_a, quality=98)  # larger file size
    raw_exact_copy = bytes(raw_high)
    raw_unique = _encode_png(scene_b)

    uploads = [
        ("copy_b.jpg", raw_exact_copy),
        ("copy_a.jpg", raw_high),
        ("unique_scene.png", raw_unique),
    ]
    batch, result = run_pipeline_on_uploads(uploads, preset_key="balanced")
    assert len(result.similar_groups) == 1
    assert len(result.unique_groups) == 1

    grp = result.similar_groups[0]
    assert grp.tie_breaker_used is True
    # Identical bytes -> alphabetical tie-breaker picks copy_a.jpg
    assert result.records[grp.recommended_best_id].filename == "copy_a.jpg"

    # Re-group instantaneously with different threshold
    result2 = run_grouping_and_ranking(batch, preset_key="strict")
    assert len(result2.similar_groups) == 1

    # Test ZIP export with user override to copy_b.jpg and verify lossless SHA-256 bytes
    override_id = [
        iid for iid in grp.image_ids if result.records[iid].filename == "copy_b.jpg"
    ][0]
    zip_bytes, zip_summary = export_to_zip_bytes(
        result, user_overrides={grp.group_id: override_id}, include_unique=True
    )
    assert zip_summary.exported_count == 2
    assert zip_summary.similar_winners_count == 1
    assert zip_summary.unique_included_count == 1

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "selected_photos/copy_b.jpg" in names
        assert "selected_photos/unique_scene.png" in names
        assert "summary_report.csv" in names
        assert compute_sha256(zf.read("selected_photos/copy_b.jpg")) == compute_sha256(raw_high)
        assert compute_sha256(zf.read("selected_photos/unique_scene.png")) == compute_sha256(
            raw_unique
        )

    # Test local folder export excluding unique photos
    out_dir = tmp_path / "exported"
    folder_summary = export_to_local_folder(
        out_dir, result, user_overrides={grp.group_id: override_id}, include_unique=False
    )
    assert folder_summary.exported_count == 1
    assert (out_dir / "copy_b.jpg").is_file()
    assert not (out_dir / "unique_scene.png").exists()
    assert (out_dir / "summary_report.csv").is_file()
    assert compute_sha256((out_dir / "copy_b.jpg").read_bytes()) == compute_sha256(raw_high)

    csv_text = build_summary_csv(result, user_overrides={grp.group_id: override_id})
    assert "User Override" in csv_text

    # Test all diagnostic visualizations execute cleanly
    q_a = result.qualities[grp.image_ids[0]]
    q_b = result.qualities[result.unique_groups[0].recommended_best_id]

    heat = compute_sharpness_heatmap_rgb(scene_a)
    assert heat.ndim == 3 and heat.shape[2] == 3

    fig_hist = render_luminance_histogram_figure(scene_a, q_a, "Test Hist")
    plt.close(fig_hist)

    orb_vis, n_good, n_inliers = render_orb_matches_rgb(scene_a, scene_a)
    assert orb_vis.ndim == 3 and n_good > 20 and n_inliers > 20

    fig_bar = render_pillar_comparison_figure([q_a, q_b], ["A", "B"])
    plt.close(fig_bar)

    fig_dct = render_dct_phash_figure(scene_a)
    plt.close(fig_dct)
