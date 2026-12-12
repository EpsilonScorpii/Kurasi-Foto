"""Diagnostic visualization generators for 'Bedah Algoritma' (Streamlit) & reports."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import ORB_MAX_DIM, ORB_NFEATURES, QUALITY_WORK_MAX_DIM
from .io_utils import resize_max_dim
from .models import QualityBreakdown
from .similarity import _is_valid_homography, compute_phash_2d_dct


def compute_sharpness_heatmap_rgb(
    bgr: np.ndarray, grid_size: int = 6, max_dim: int = 640
) -> np.ndarray:
    """Create a visual sharpness heatmap with Top-30% sharpest grid patches outlined.

    Returns an RGB uint8 image suitable for st.image() or matplotlib.
    """
    work = resize_max_dim(bgr, max_dim)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float64)
    smooth = cv2.GaussianBlur(gray, (3, 3), sigmaX=0.8)

    gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)

    # Normalize gradient magnitude robustly using 99th percentile
    p99 = float(np.percentile(mag, 99))
    norm = np.clip(mag / max(p99, 1e-6), 0.0, 1.0)
    heat_u8 = (norm * 255.0).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO)

    # Blend 65% heatmap + 35% grayscale base for spatial context
    gray_bgr = cv2.cvtColor(gray.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    blended = cv2.addWeighted(heat_bgr, 0.68, gray_bgr, 0.32, 0.0)

    # Draw 6x6 patch grid and highlight Top-30% sharpest patches in bright cyan/green
    h, w = gray.shape[:2]
    g = grid_size if min(h, w) >= grid_size * 12 else 2
    row_edges = np.linspace(0, h, g + 1, dtype=int)
    col_edges = np.linspace(0, w, g + 1, dtype=int)

    patch_info: List[Tuple[float, int, int, int, int]] = []
    ten_map = gx * gx + gy * gy
    for r in range(g):
        r0, r1 = int(row_edges[r]), int(row_edges[r + 1])
        for c in range(g):
            c0, c1 = int(col_edges[c]), int(col_edges[c + 1])
            if r1 <= r0 or c1 <= c0:
                continue
            score = float(np.mean(ten_map[r0:r1, c0:c1]))
            patch_info.append((score, r0, r1, c0, c1))
            cv2.rectangle(blended, (c0, r0), (c1 - 1, r1 - 1), (90, 90, 90), 1)

    k_top = max(1, int(math.ceil(0.30 * len(patch_info))))
    top_patches = sorted(patch_info, key=lambda x: x[0], reverse=True)[:k_top]
    for _, r0, r1, c0, c1 in top_patches:
        cv2.rectangle(blended, (c0 + 1, r0 + 1), (c1 - 2, r1 - 2), (80, 255, 120), 2)

    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)


def render_luminance_histogram_figure(
    bgr: np.ndarray,
    quality: QualityBreakdown,
    title: str = "Histogram Luminance",
    dark_mode: bool = False,
) -> plt.Figure:
    """Plot luminance histogram highlighting dark/bright clipping and ideal exposure zone."""
    gray = cv2.cvtColor(resize_max_dim(bgr, QUALITY_WORK_MAX_DIM), cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist_pct = (hist / max(1.0, float(hist.sum()))) * 100.0
    bins = np.arange(256)

    bg = "#141518" if dark_mode else "#ffffff"
    fg = "#d4d7dd" if dark_mode else "#111827"
    muted = "#7a818c" if dark_mode else "#6b7280"
    spine_c = "#2a2d33" if dark_mode else "#d1d5db"
    fill_c = "#60a5fa" if dark_mode else "#3b82f6"
    line_c = "#93c5fd" if dark_mode else "#1d4ed8"

    fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=115, facecolor=bg)
    ax.set_facecolor(bg)
    ax.fill_between(bins, hist_pct, color=fill_c, alpha=0.45 if dark_mode else 0.55)
    ax.plot(bins, hist_pct, color=line_c, linewidth=1.15)

    # Highlight dark clipping [0..5] and bright clipping [250..255]
    ax.axvspan(0, 5, color="#ef4444", alpha=0.35, label=f"Gelap (<=5): {quality.raw_dark_clip_ratio*100:.1f}%")
    ax.axvspan(250, 255, color="#f59e0b", alpha=0.38, label=f"Terang (>=250): {quality.raw_bright_clip_ratio*100:.1f}%")
    ax.axvspan(109.5, 145.5, color="#34b37e", alpha=0.14, label="Rentang ideal (110-145)")
    ax.axvline(
        quality.raw_mean_luminance,
        color=fg,
        linestyle="--",
        linewidth=1.3,
        label=f"Rata-rata: {quality.raw_mean_luminance:.1f}",
    )

    ax.set_xlim(0, 255)
    ax.set_xlabel("Luminance (0 = gelap, 255 = terang)", color=muted, fontsize=8.5)
    ax.set_ylabel("Proporsi piksel (%)", color=muted, fontsize=8.5)
    ax.set_title(
        f"{title}  |  Pencahayaan {quality.exposure_score:.1f}  ·  Kontras {quality.contrast_score:.1f}  ·  Entropi {quality.raw_entropy:.2f} bit",
        fontsize=8.8,
        color=fg,
        pad=8,
    )
    ax.tick_params(colors=muted, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(spine_c)
    ax.grid(axis="y", linestyle=":", alpha=0.3, color=muted)
    leg = ax.legend(fontsize=7.4, loc="upper right", facecolor=bg, edgecolor=spine_c, labelcolor=fg)
    leg.get_frame().set_alpha(0.85)
    fig.tight_layout()
    return fig


def render_orb_matches_rgb(
    bgr_a: np.ndarray,
    bgr_b: np.ndarray,
    max_draw: int = 60,
    ratio_thresh: float = 0.78,
) -> Tuple[np.ndarray, int, int]:
    """Render side-by-side ORB keypoint matching visualization with RANSAC inliers.

    Returns:
        (rgb_match_image, good_match_count, ransac_inlier_count)
    """
    img_a = resize_max_dim(bgr_a, ORB_MAX_DIM)
    img_b = resize_max_dim(bgr_b, ORB_MAX_DIM)
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=ORB_NFEATURES, scaleFactor=1.2, nlevels=8)
    kp_a, des_a = orb.detectAndCompute(gray_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)

    good_matches: List[cv2.DMatch] = []
    inlier_matches: List[cv2.DMatch] = []

    if des_a is not None and des_b is not None and len(kp_a) >= 4 and len(kp_b) >= 4:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        knn = bf.knnMatch(des_a, des_b, k=2)
        for pair in knn:
            if len(pair) == 2 and pair[0].distance < ratio_thresh * pair[1].distance:
                good_matches.append(pair[0])

        if len(good_matches) >= 8:
            src_pts = np.float32([kp_a[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            dst_pts = np.float32([kp_b[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            if mask is not None and _is_valid_homography(H):
                flags = mask.ravel().astype(bool)
                inlier_matches = [m for m, ok in zip(good_matches, flags) if ok]

    matches_to_draw = sorted(
        inlier_matches if inlier_matches else good_matches,
        key=lambda m: m.distance,
    )[:max_draw]

    color = (34, 197, 94) if inlier_matches else (234, 179, 8)
    vis_bgr = cv2.drawMatches(
        img_a,
        kp_a,
        img_b,
        kp_b,
        matches_to_draw,
        None,
        matchColor=(color[2], color[1], color[0]),  # BGR
        singlePointColor=(140, 140, 140),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
    return vis_rgb, len(good_matches), len(inlier_matches)


def render_pillar_comparison_figure(
    qualities: Sequence[QualityBreakdown],
    labels: Sequence[str],
    title: str = "Perbandingan 5 Pilar Kualitas (NR-IQA)",
) -> plt.Figure:
    """Create a grouped horizontal bar chart comparing 5 NR-IQA pillars + total score."""
    categories = [
        "Ketajaman\n(Sharpness)",
        "Pencahayaan\n(Exposure)",
        "Kebersihan Noise\n(Immerkaer)",
        "Kontras &\nDinamis",
        "Resolusi &\nKompresi",
        "SKOR TOTAL",
    ]
    y = np.arange(len(categories))
    n_items = len(qualities)
    bar_h = min(0.36, 0.72 / max(1, n_items))
    palette = ["#10b981", "#3b82f6", "#f59e0b", "#ef4444", "#8b5cf6"]

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=110)
    for idx, (q, lbl) in enumerate(zip(qualities, labels)):
        vals = [
            q.sharpness_score,
            q.exposure_score,
            q.noise_score,
            q.contrast_score,
            q.resolution_compression_score,
            q.total_score,
        ]
        offset = (idx - (n_items - 1) / 2.0) * bar_h
        bars = ax.barh(
            y + offset,
            vals,
            height=bar_h * 0.9,
            label=lbl,
            color=palette[idx % len(palette)],
            alpha=0.88,
        )
        for bar, v in zip(bars, vals):
            ax.text(
                min(99.0, v + 1.2),
                bar.get_y() + bar.get_height() / 2.0,
                f"{v:.1f}",
                va="center",
                ha="left",
                fontsize=7.5,
                fontweight="bold" if idx == 0 else "normal",
            )

    ax.set_yticks(y)
    ax.set_yticklabels(categories, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Skor Absolut (0 - 100)")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def render_dct_phash_figure(
    bgr: np.ndarray, title: str = "2D-DCT & Pola pHash 8x8", dark_mode: bool = False
) -> plt.Figure:
    """Visualize 32x32 grayscale, log-magnitude 2D-DCT low-freq block, and 8x8 pHash bits."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct_low = np.abs(cv2.dct(small)[:8, :8])
    bits = compute_phash_2d_dct(bgr).reshape(8, 8).astype(np.uint8)

    bg = "#141518" if dark_mode else "#ffffff"
    fg = "#d4d7dd" if dark_mode else "#111827"

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), dpi=115, facecolor=bg)
    for ax in axes:
        ax.set_facecolor(bg)
    axes[0].imshow(small, cmap="gray")
    axes[0].set_title("Grayscale 32x32", fontsize=8.2, color=fg)
    axes[0].axis("off")

    axes[1].imshow(np.log1p(dct_low), cmap="viridis")
    axes[1].set_title("2D-DCT 8x8 (Log)", fontsize=8.2, color=fg)
    axes[1].axis("off")

    axes[2].imshow(bits, cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("pHash 64-bit (AC)", fontsize=8.2, color=fg)
    axes[2].axis("off")

    fig.suptitle(title, fontsize=9.0, color=fg)
    fig.tight_layout()
    return fig
