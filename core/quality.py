"""Five-pillar classical No-Reference Image Quality Assessment (NR-IQA) engine.

Pillars (each calibrated to an absolute 0-100 scale):
    1. Sharpness (35% default): Working-res normalization (<=1024px), light Gaussian
       pre-smoothing (sigma=0.8), Tenengrad (Sobel) + Structure-Tensor isotropic
       sharpness (catches 1D directional motion blur) + Laplacian, 6x6 patch Top-30%
       anti-bokeh aggregation, Immerkaer noise-floor compensation, and mild discount
       for severe 8x8 JPEG blockiness artifacts.
    2. Exposure (20% default): Luminance histogram balance + dark/bright clipping
       penalties + midtone utilization.
    3. Noise Cleanliness (15% default): Homogeneous-block MAD-Immerkaer 3x3 noise
       sigma estimator (ignores dense natural textures like fur/foliage while
       accurately catching camera ISO/Gaussian noise).
    4. Contrast & Dynamic Range (15% default): RMS contrast + P95-P5 dynamic range
       + Shannon luminance entropy.
    5. Resolution & Compression Artifacts (15% default): Original megapixel log-scale
       + 8x8 JPEG blockiness boundary-to-interior discontinuity detector.
"""

from __future__ import annotations

import math
from typing import List, Tuple

import cv2
import numpy as np

from .config import QUALITY_WORK_MAX_DIM, QualityWeights
from .io_utils import resize_max_dim
from .models import QualityBreakdown

# Immerkaer (1996) 3x3 fast noise estimation kernel (sum of squares = 36)
_IMMERKAER_KERNEL = np.array(
    [[1.0, -2.0, 1.0], [-2.0, 4.0, -2.0], [1.0, -2.0, 1.0]], dtype=np.float64
)


def estimate_noise_immerkaer(gray_work: np.ndarray) -> Tuple[float, float]:
    """Estimate additive noise sigma via homogeneous-block MAD-Immerkaer filter.

    Evaluates the MAD-Immerkaer statistic per local block and averages the lowest
    20% non-clipped blocks. This prevents dense natural textures (fur, foliage,
    fabric) from masquerading as noise while accurately detecting true sensor noise
    that affects smooth regions uniformly.

    Returns:
        (noise_sigma, noise_cleanliness_score_0_to_100)
    """
    gray_f = gray_work.astype(np.float64)
    conv = cv2.filter2D(gray_f, cv2.CV_64F, _IMMERKAER_KERNEL)
    if conv.shape[0] > 4 and conv.shape[1] > 4:
        conv = conv[1:-1, 1:-1]
        gray_inner = gray_f[1:-1, 1:-1]
    else:
        gray_inner = gray_f

    h, w = conv.shape[:2]
    g = 8 if min(h, w) >= 128 else (4 if min(h, w) >= 48 else 1)

    block_sigmas: List[float] = []
    if g == 1:
        med_abs = float(np.median(np.abs(conv)))
        block_sigmas.append(med_abs / 4.0469385)
    else:
        row_edges = np.linspace(0, h, g + 1, dtype=int)
        col_edges = np.linspace(0, w, g + 1, dtype=int)
        all_sigmas: List[float] = []
        for r in range(g):
            r0, r1 = int(row_edges[r]), int(row_edges[r + 1])
            for c in range(g):
                c0, c1 = int(col_edges[c]), int(col_edges[c + 1])
                patch_gray = gray_inner[r0:r1, c0:c1]
                patch_conv = conv[r0:r1, c0:c1]
                if patch_conv.size < 16:
                    continue
                sig = float(np.median(np.abs(patch_conv))) / 4.0469385
                all_sigmas.append(sig)
                # Exclude completely clipped flat white/black saturated regions
                clip_frac = float(
                    np.count_nonzero((patch_gray <= 2.0) | (patch_gray >= 253.0))
                ) / float(patch_gray.size)
                if clip_frac < 0.50:
                    block_sigmas.append(sig)
        if not block_sigmas:
            block_sigmas = all_sigmas

    block_sigmas.sort()
    k_smooth = max(1, int(math.ceil(0.20 * len(block_sigmas))))
    sigma = float(np.mean(block_sigmas[:k_smooth]))

    # Higher score = cleaner image (less noise); gentle plateau up to sigma=1.5
    clean_score = 100.0 * math.exp(-max(0.0, sigma - 1.5) / 14.0)
    return float(sigma), float(np.clip(clean_score, 0.0, 100.0))


def compute_sharpness_patch_noise_aware(
    gray_work: np.ndarray,
    noise_sigma: float,
    blockiness_ratio: float = 1.0,
    grid_size: int = 6,
) -> Tuple[float, float, float, float, float]:
    """Compute bokeh-tolerant, motion-blur-aware & noise-compensated sharpness (0-100).

    Uses light Gaussian pre-smoothing (3x3, sigma=0.8), Tenengrad (Sobel),
    2x2 Structure-Tensor minor eigenvalue (rotation-invariant 1D motion blur detector),
    and Laplacian variance aggregated over 70% Top-30% sharpest 6x6 patches + 30% global.

    Returns:
        (sharpness_score, lap_top30, ten_top30, global_score_raw, noise_penalty_factor)
    """
    gray_f = gray_work.astype(np.float64)
    smooth = cv2.GaussianBlur(gray_f, (3, 3), sigmaX=0.8)

    gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
    gxx = gx * gx
    gyy = gy * gy
    gxy = gx * gy
    ten_map = gxx + gyy
    lap_map = cv2.Laplacian(smooth, cv2.CV_64F, ksize=3)

    h, w = smooth.shape[:2]
    g = grid_size if min(h, w) >= grid_size * 12 else (2 if min(h, w) >= 24 else 1)

    patch_ten: List[float] = []
    patch_iso: List[float] = []
    patch_lap: List[float] = []
    row_edges = np.linspace(0, h, g + 1, dtype=int)
    col_edges = np.linspace(0, w, g + 1, dtype=int)

    for r in range(g):
        r0, r1 = int(row_edges[r]), int(row_edges[r + 1])
        for c in range(g):
            c0, c1 = int(col_edges[c]), int(col_edges[c + 1])
            if r1 <= r0 or c1 <= c0:
                continue
            jxx = float(np.mean(gxx[r0:r1, c0:c1]))
            jyy = float(np.mean(gyy[r0:r1, c0:c1]))
            jxy = float(np.mean(gxy[r0:r1, c0:c1]))
            # Structure-tensor trace (total energy) and minor eigenvalue (isotropic sharpness)
            trace = jxx + jyy
            disc = math.sqrt(max(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
            lambda_min = max(0.0, 0.5 * (trace - disc))

            patch_ten.append(trace)
            # 2 * lambda_min equals trace when gradients are isotropic, collapses toward 0 on 1D motion blur
            patch_iso.append(2.0 * lambda_min)
            patch_lap.append(float(np.var(lap_map[r0:r1, c0:c1])))

    k_top = max(1, int(math.ceil(0.30 * len(patch_ten))))
    ten_top30 = float(np.mean(sorted(patch_ten, reverse=True)[:k_top]))
    iso_top30 = float(np.mean(sorted(patch_iso, reverse=True)[:k_top]))
    lap_top30 = float(np.mean(sorted(patch_lap, reverse=True)[:k_top]))

    # Global structure tensor & Laplacian
    g_jxx = float(np.mean(gxx))
    g_jyy = float(np.mean(gyy))
    g_jxy = float(np.mean(gxy))
    ten_global = g_jxx + g_jyy
    g_disc = math.sqrt(max(0.0, (g_jxx - g_jyy) ** 2 + 4.0 * g_jxy * g_jxy))
    iso_global = max(0.0, ten_global - g_disc)
    lap_global = float(np.var(lap_map))

    # 70% Top-30% sharpest regions (anti-bokeh) + 30% global sharpness
    ten_eff = 0.70 * ten_top30 + 0.30 * ten_global
    iso_eff = 0.70 * iso_top30 + 0.30 * iso_global
    lap_eff = 0.70 * lap_top30 + 0.30 * lap_global

    # Subtract analytical noise floor energy after sigma=0.8 pre-filter
    ten_clean = max(0.0, ten_eff - 7.5 * (noise_sigma ** 2))
    iso_clean = max(0.0, iso_eff - 7.5 * (noise_sigma ** 2))
    lap_clean = max(0.0, lap_eff - 6.0 * (noise_sigma ** 2))

    # Geometric-mean blend with isotropic energy penalizes 1D directional motion blur cleanly
    ten_rms = math.sqrt(ten_clean)
    iso_rms = math.sqrt(iso_clean)
    eff_grad_rms = 0.55 * ten_rms + 0.45 * iso_rms
    lap_std = math.sqrt(lap_clean)

    # Smooth non-saturating calibration across real-world sharpness range
    score_grad = 100.0 * (eff_grad_rms / (eff_grad_rms + 36.0))
    score_lap = 100.0 * (lap_std / (lap_std + 13.0))
    raw_sharp = 0.60 * score_grad + 0.40 * score_lap

    # Multiplicative penalty if sensor noise is clearly elevated
    noise_excess = max(0.0, noise_sigma - 3.5)
    noise_penalty = 1.0 / (1.0 + (noise_excess / 14.0) ** 2)

    # Mild discount for severe 8x8 JPEG blockiness (false artificial grid edges)
    block_excess = max(0.0, blockiness_ratio - 1.25)
    block_discount = 1.0 / (1.0 + (block_excess / 0.75) ** 2)

    final_sharp = float(np.clip(raw_sharp * noise_penalty * block_discount, 0.0, 100.0))

    global_ten_rms = math.sqrt(max(0.0, ten_global - 7.5 * (noise_sigma ** 2)))
    global_score_raw = 100.0 * (global_ten_rms / (global_ten_rms + 36.0))

    return final_sharp, lap_top30, ten_top30, global_score_raw, float(noise_penalty)


def compute_exposure_score(gray_work: np.ndarray) -> Tuple[float, float, float, float]:
    """Evaluate exposure balance via luminance histogram statistics and clipping.

    Returns:
        (exposure_score, mean_luminance, dark_clip_ratio, bright_clip_ratio)
    """
    total_px = float(gray_work.size)
    mean_lum = float(np.mean(gray_work))
    dark_clip = float(np.count_nonzero(gray_work <= 5)) / total_px
    bright_clip = float(np.count_nonzero(gray_work >= 250)) / total_px
    mid_ratio = float(np.count_nonzero((gray_work >= 25) & (gray_work <= 230))) / total_px

    # Bell curve around ideal mid-luminance (127.5) with generous +/-18 plateau
    dist = abs(mean_lum - 127.5)
    mean_score = 100.0 * math.exp(-((max(0.0, dist - 18.0)) / 58.0) ** 2)

    # Exponential penalty for crushed shadows + blown highlights beyond 1%
    total_clip = dark_clip + bright_clip
    clip_score = 100.0 * math.exp(-max(0.0, total_clip - 0.01) * 5.5)

    # Midtone coverage
    mid_score = 100.0 * min(1.0, mid_ratio / 0.85)

    exposure_score = 0.50 * mean_score + 0.35 * clip_score + 0.15 * mid_score
    return float(np.clip(exposure_score, 0.0, 100.0)), mean_lum, dark_clip, bright_clip


def compute_contrast_score(gray_work: np.ndarray) -> Tuple[float, float, float, float]:
    """Evaluate RMS contrast, percentile dynamic range (P95-P5), and Shannon entropy.

    Returns:
        (contrast_score, rms_contrast, dynamic_range_p95_p5, shannon_entropy)
    """
    rms = float(np.std(gray_work.astype(np.float64)))
    p5, p95 = np.percentile(gray_work, [5, 95])
    dyn_range = float(p95 - p5)

    # Shannon entropy of 256-bin luminance histogram
    hist = np.bincount(gray_work.ravel(), minlength=256).astype(np.float64)
    probs = hist / max(1.0, float(hist.sum()))
    nonzero = probs[probs > 0]
    entropy = float(-np.sum(nonzero * np.log2(nonzero)))

    rms_score = 100.0 * (1.0 - math.exp(-rms / 28.0))
    if rms > 95.0:
        rms_score *= max(0.75, 1.0 - (rms - 95.0) / 120.0)

    dr_score = 100.0 * min(1.0, dyn_range / 210.0)
    entropy_score = 100.0 * min(1.0, entropy / 7.5)

    contrast_score = 0.40 * rms_score + 0.35 * dr_score + 0.25 * entropy_score
    return float(np.clip(contrast_score, 0.0, 100.0)), rms, dyn_range, entropy


def compute_jpeg_blockiness(gray_orig: np.ndarray) -> Tuple[float, float]:
    """Measure 8x8 JPEG block boundary artifacts on un-resized original luminance.

    Preserves exact 8-pixel grid alignment even when taking a center window on
    very large images (>1536px).

    Returns:
        (blockiness_ratio, blockiness_free_score_0_to_100)
    """
    h, w = gray_orig.shape[:2]
    if h < 32 or w < 32:
        return 1.0, 100.0

    # Take an 8-aligned center window if very large to stay fast without breaking the 8x8 grid
    max_crop = 1536
    r0 = 0
    c0 = 0
    if h > max_crop:
        r0 = (((h - max_crop) // 2) // 8) * 8
        h_end = r0 + max_crop
    else:
        h_end = h
    if w > max_crop:
        c0 = (((w - max_crop) // 2) // 8) * 8
        w_end = c0 + max_crop
    else:
        w_end = w

    roi = gray_orig[r0:h_end, c0:w_end].astype(np.float64)

    # Horizontal differences across columns x and x+1; JPEG boundary is between 7 and 8 (idx 7, 15, ...)
    dh = np.abs(roi[:, 1:] - roi[:, :-1])
    h_boundary_mask = np.zeros(dh.shape[1], dtype=bool)
    h_boundary_mask[7::8] = True

    # Vertical differences across rows y and y+1; JPEG boundary is between 7 and 8 (idx 7, 15, ...)
    dv = np.abs(roi[1:, :] - roi[:-1, :])
    v_boundary_mask = np.zeros(dv.shape[0], dtype=bool)
    v_boundary_mask[7::8] = True

    if not np.any(h_boundary_mask) or not np.any(v_boundary_mask):
        return 1.0, 100.0

    b_h = float(np.mean(dh[:, h_boundary_mask]))
    w_h = float(np.mean(dh[:, ~h_boundary_mask]))
    b_v = float(np.mean(dv[v_boundary_mask, :]))
    w_v = float(np.mean(dv[~v_boundary_mask, :]))

    ratio_h = (b_h + 0.5) / (w_h + 0.5)
    ratio_v = (b_v + 0.5) / (w_v + 0.5)
    ratio = 0.5 * (ratio_h + ratio_v)

    # Gentle plateau up to 1.06 (normal camera JPEG) then smooth exponential decay for heavy JPEG artifacts
    excess = max(0.0, ratio - 1.06)
    clean_score = 100.0 * math.exp(-excess * 2.4)
    return float(ratio), float(np.clip(clean_score, 0.0, 100.0))


def compute_resolution_compression_score(
    gray_orig: np.ndarray, orig_width: int, orig_height: int
) -> Tuple[float, float, float]:
    """Combine original megapixel resolution and 8x8 JPEG blockiness cleanliness.

    Returns:
        (pillar5_score_0_to_100, megapixels, blockiness_ratio)
    """
    megapixels = (orig_width * orig_height) / 1_000_000.0
    res_score = 100.0 * (math.log1p(megapixels * 2.5) / math.log1p(12.0 * 2.5))
    res_score = float(np.clip(res_score, 0.0, 100.0))

    blockiness_ratio, block_free_score = compute_jpeg_blockiness(gray_orig)
    combined = 0.50 * res_score + 0.50 * block_free_score
    return float(np.clip(combined, 0.0, 100.0)), float(megapixels), float(blockiness_ratio)


def combine_pillar_scores(
    sharpness: float,
    exposure: float,
    noise: float,
    contrast: float,
    resolution_compression: float,
    weights: QualityWeights,
) -> float:
    """Compute weighted final quality score in [0, 100]."""
    w = weights.normalized()
    total = (
        w.sharpness * sharpness
        + w.exposure * exposure
        + w.noise * noise
        + w.contrast * contrast
        + w.resolution_compression * resolution_compression
    )
    return float(np.clip(total, 0.0, 100.0))


def reweight_quality_breakdown(
    q: QualityBreakdown, weights: QualityWeights
) -> QualityBreakdown:
    """Recompute total_score with updated pillar weights without re-reading the image."""
    new_total = combine_pillar_scores(
        q.sharpness_score,
        q.exposure_score,
        q.noise_score,
        q.contrast_score,
        q.resolution_compression_score,
        weights,
    )
    return QualityBreakdown(
        image_id=q.image_id,
        sharpness_score=q.sharpness_score,
        exposure_score=q.exposure_score,
        noise_score=q.noise_score,
        contrast_score=q.contrast_score,
        resolution_compression_score=q.resolution_compression_score,
        total_score=new_total,
        raw_laplacian_top30=q.raw_laplacian_top30,
        raw_tenengrad_top30=q.raw_tenengrad_top30,
        raw_sharpness_global=q.raw_sharpness_global,
        raw_sharpness_noise_penalty=q.raw_sharpness_noise_penalty,
        raw_mean_luminance=q.raw_mean_luminance,
        raw_dark_clip_ratio=q.raw_dark_clip_ratio,
        raw_bright_clip_ratio=q.raw_bright_clip_ratio,
        raw_noise_sigma=q.raw_noise_sigma,
        raw_rms_contrast=q.raw_rms_contrast,
        raw_dynamic_range=q.raw_dynamic_range,
        raw_entropy=q.raw_entropy,
        raw_megapixels=q.raw_megapixels,
        raw_blockiness=q.raw_blockiness,
    )


def evaluate_image_quality(
    image_id: str,
    bgr: np.ndarray,
    weights: QualityWeights | None = None,
) -> QualityBreakdown:
    """Run all 5 classical NR-IQA pillars on an EXIF-oriented BGR image."""
    w = weights if weights is not None else QualityWeights()
    orig_h, orig_w = bgr.shape[:2]

    gray_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_work = resize_max_dim(gray_orig, QUALITY_WORK_MAX_DIM)

    # Pillar 5 computed early so severe JPEG blockiness ratio can inform Pillar 1 artifact discount
    res_comp_score, mp, blockiness = compute_resolution_compression_score(
        gray_orig, orig_w, orig_h
    )

    # Pillar 3: Homogeneous-block MAD-Immerkaer noise estimation
    noise_sigma, noise_score = estimate_noise_immerkaer(gray_work)

    # Pillar 1: Patch-based + motion-blur-aware + noise-compensated sharpness
    sharp_score, lap_top30, ten_top30, sharp_global_raw, sharp_penalty = (
        compute_sharpness_patch_noise_aware(
            gray_work, noise_sigma=noise_sigma, blockiness_ratio=blockiness
        )
    )

    # Pillar 2: Exposure balance (luminance histogram)
    exp_score, mean_lum, dark_clip, bright_clip = compute_exposure_score(gray_work)

    # Pillar 4: Contrast, dynamic range, and entropy
    cont_score, rms_cont, dyn_range, entropy = compute_contrast_score(gray_work)

    total = combine_pillar_scores(
        sharp_score, exp_score, noise_score, cont_score, res_comp_score, w
    )

    return QualityBreakdown(
        image_id=image_id,
        sharpness_score=sharp_score,
        exposure_score=exp_score,
        noise_score=noise_score,
        contrast_score=cont_score,
        resolution_compression_score=res_comp_score,
        total_score=total,
        raw_laplacian_top30=lap_top30,
        raw_tenengrad_top30=ten_top30,
        raw_sharpness_global=sharp_global_raw,
        raw_sharpness_noise_penalty=sharp_penalty,
        raw_mean_luminance=mean_lum,
        raw_dark_clip_ratio=dark_clip,
        raw_bright_clip_ratio=bright_clip,
        raw_noise_sigma=noise_sigma,
        raw_rms_contrast=rms_cont,
        raw_dynamic_range=dyn_range,
        raw_entropy=entropy,
        raw_megapixels=mp,
        raw_blockiness=blockiness,
    )
