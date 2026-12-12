"""Publication-quality white-background matplotlib figures for reports & slides."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core.models import PipelineResult, QualityBreakdown
from core.visualize import (
    compute_sharpness_heatmap_rgb,
    render_orb_matches_rgb,
)
from .metrics import CorrelationMetrics


def _maybe_save(fig: plt.Figure, save_path: Optional[str | Path]) -> None:
    if save_path is not None:
        p = Path(save_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=160, bbox_inches="tight", facecolor="white")


def plot_threshold_sweep(
    sweep_df: pd.DataFrame,
    title: str = "Sensitivitas Ambang Kemiripan terhadap Metrik Pengelompokan",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot Precision, Recall, Pairwise F1, and B-Cubed F1 across similarity thresholds."""
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=130)

    x = sweep_df["threshold"]
    ax.plot(x, sweep_df["pairwise_precision"], marker="o", linewidth=1.8, label="Pairwise Precision", color="#2563eb")
    ax.plot(x, sweep_df["pairwise_recall"], marker="s", linewidth=1.8, label="Pairwise Recall", color="#f59e0b")
    ax.plot(x, sweep_df["pairwise_f1"], marker="^", linewidth=2.2, label="Pairwise F1-Score", color="#059669")
    ax.plot(x, sweep_df["bcubed_f1"], marker="d", linestyle="--", linewidth=1.8, label="B-Cubed F1", color="#7c3aed")

    # Mark best Pairwise F1 threshold
    best_idx = int(sweep_df["pairwise_f1"].idxmax())
    best_th = float(sweep_df.loc[best_idx, "threshold"])
    best_f1 = float(sweep_df.loc[best_idx, "pairwise_f1"])
    ax.axvline(best_th, color="#059669", linestyle=":", alpha=0.6)
    ax.annotate(
        f"Optimal F1 = {best_f1:.3f}\n(threshold = {best_th:.2f})",
        xy=(best_th, best_f1),
        xytext=(min(0.84, best_th + 0.03), max(0.25, best_f1 - 0.16)),
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec="#059669", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669"),
    )

    ax.set_ylim(-0.02, 1.06)
    ax.set_xlabel("Ambang Batas Kemiripan (Similarity Threshold)")
    ax.set_ylabel("Skor Metrik (0 - 1)")
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_similarity_distribution(
    result: PipelineResult,
    gt_group_by_id: Dict[str, str],
    title: str = "Distribusi Skor Kemiripan: Grup Sama vs Foto Berbeda",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot histogram comparing intra-group vs cross-scene similarity scores."""
    same_scores = []
    diff_scores = []
    for (id_a, id_b), pair in result.pair_similarities.items():
        if id_a not in gt_group_by_id or id_b not in gt_group_by_id:
            continue
        if gt_group_by_id[id_a] == gt_group_by_id[id_b]:
            same_scores.append(pair.final_similarity)
        else:
            diff_scores.append(pair.final_similarity)

    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=130)
    bins = np.linspace(0.0, 1.0, 26)
    if diff_scores:
        ax.hist(diff_scores, bins=bins, alpha=0.55, color="#ef4444", edgecolor="white", label=f"Pasangan Berbeda (n={len(diff_scores)})")
    if same_scores:
        ax.hist(same_scores, bins=bins, alpha=0.65, color="#10b981", edgecolor="white", label=f"Pasangan Serupa (n={len(same_scores)})")

    ax.axvline(
        result.similarity_threshold,
        color="#111827",
        linestyle="--",
        linewidth=1.6,
        label=f"Threshold Aktif ({result.similarity_threshold:.2f})",
    )
    ax.set_xlim(0.0, 1.02)
    ax.set_xlabel("Skor Kemiripan Gabungan (0 - 1)")
    ax.set_ylabel("Jumlah Pasangan Foto")
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_nriqa_vs_mos(
    df_mos: pd.DataFrame,
    corr: CorrelationMetrics,
    title: str = "Korelasi Skor NR-IQA 5-Pilar vs Penilaian Manusia (TID2013 MOS)",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Scatter plot of predicted NR-IQA score vs human MOS colored by distortion category."""
    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=130)

    if "distortion_name" in df_mos.columns:
        for dist_name, sub in df_mos.groupby("distortion_name"):
            ax.scatter(sub["mos"], sub["pred_score"], alpha=0.72, s=26, label=dist_name)
    else:
        ax.scatter(df_mos["mos"], df_mos["pred_score"], alpha=0.72, s=26, color="#2563eb")

    # Linear trend line
    x = df_mos["mos"].to_numpy(dtype=np.float64)
    y = df_mos["pred_score"].to_numpy(dtype=np.float64)
    if len(x) >= 2 and np.std(x) > 1e-6:
        coef = np.polyfit(x, y, 1)
        xs = np.linspace(float(x.min()), float(x.max()), 100)
        ax.plot(xs, coef[0] * xs + coef[1], color="#111827", linestyle="--", linewidth=1.4, label="Garis tren")

    stats_text = (
        f"n = {corr.n_samples} citra ({corr.n_scenes} referensi)\n"
        f"Overall SRCC = {corr.overall_srcc:.3f}\n"
        f"Mean Within-Scene SRCC = {corr.mean_within_scene_srcc:.3f}\n"
        f"PLCC = {corr.overall_plcc:.3f} | KRCC = {corr.overall_krcc:.3f}\n"
        f"Within-Scene Top-1 Acc = {corr.within_scene_top1_accuracy*100:.1f}%"
    )
    ax.text(
        0.02,
        0.97,
        stats_text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.4", fc="#f8fafc", ec="#cbd5e1", alpha=0.94),
    )

    ax.set_xlabel("Skor Persepsi Manusia — MOS (TID2013)")
    ax.set_ylabel("Skor Prediksi NR-IQA Sistem (0 - 100)")
    ax.set_title(title, fontsize=10.2, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.45)
    if "distortion_name" in df_mos.columns and df_mos["distortion_name"].nunique() <= 10:
        ax.legend(fontsize=7.3, loc="lower right", ncol=2)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_algorithm_walkthrough(
    bgr_best: np.ndarray,
    bgr_other: np.ndarray,
    q_best: QualityBreakdown,
    q_other: QualityBreakdown,
    name_best: str,
    name_other: str,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Create a 2x3 visual walkthrough panel (images, 6x6 sharpness maps, ORB matching, 5 pillars)."""
    fig = plt.figure(figsize=(12.5, 7.2), dpi=135)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.05], hspace=0.34, wspace=0.22)

    rgb_best = cv2.cvtColor(bgr_best, cv2.COLOR_BGR2RGB)
    rgb_other = cv2.cvtColor(bgr_other, cv2.COLOR_BGR2RGB)
    heat_best = compute_sharpness_heatmap_rgb(bgr_best, grid_size=6, max_dim=540)
    heat_other = compute_sharpness_heatmap_rgb(bgr_other, grid_size=6, max_dim=540)
    orb_rgb, n_good, n_inliers = render_orb_matches_rgb(bgr_best, bgr_other)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(rgb_best)
    ax1.set_title(f"Terpilih: {name_best}\nSkor Total = {q_best.total_score:.1f}/100", fontsize=9, fontweight="bold", color="#047857")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(rgb_other)
    ax2.set_title(f"Pembanding: {name_other}\nSkor Total = {q_other.total_score:.1f}/100", fontsize=9)
    ax2.axis("off")

    ax3 = fig.add_subplot(gs[0, 2])
    cats = ["Ketajaman", "Pencahayaan", "Anti-Noise", "Kontras", "Res & JPEG", "TOTAL"]
    v_a = [
        q_best.sharpness_score,
        q_best.exposure_score,
        q_best.noise_score,
        q_best.contrast_score,
        q_best.resolution_compression_score,
        q_best.total_score,
    ]
    v_b = [
        q_other.sharpness_score,
        q_other.exposure_score,
        q_other.noise_score,
        q_other.contrast_score,
        q_other.resolution_compression_score,
        q_other.total_score,
    ]
    y = np.arange(len(cats))
    ax3.barh(y - 0.18, v_a, height=0.34, color="#10b981", label=name_best)
    ax3.barh(y + 0.18, v_b, height=0.34, color="#64748b", label=name_other)
    ax3.set_yticks(y)
    ax3.set_yticklabels(cats, fontsize=8)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 108)
    ax3.set_title("Perbandingan 5 Pilar NR-IQA", fontsize=9, fontweight="bold")
    ax3.grid(axis="x", linestyle=":", alpha=0.45)
    ax3.legend(fontsize=7.3, loc="lower right")

    ax4 = fig.add_subplot(gs[1, 0])
    ax4.imshow(heat_best)
    ax4.set_title(f"Heatmap Ketajaman 6x6 ({q_best.sharpness_score:.1f})", fontsize=8.8)
    ax4.axis("off")

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.imshow(heat_other)
    ax5.set_title(f"Heatmap Ketajaman 6x6 ({q_other.sharpness_score:.1f})", fontsize=8.8)
    ax5.axis("off")

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.imshow(orb_rgb)
    ax6.set_title(f"ORB + RANSAC Matching\n(Good: {n_good} | Inliers: {n_inliers})", fontsize=8.8)
    ax6.axis("off")

    fig.suptitle("Visualisasi Tahap Pengolahan Citra — Perbandingan Foto Terpilih vs Pembanding", fontsize=11, fontweight="bold")
    _maybe_save(fig, save_path)
    return fig


def plot_system_architecture_diagram(
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Render a clean academic block diagram of the classical DIP pipeline for Bab III."""
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(11.2, 5.8), dpi=160)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#f8fafc", ec="#334155", title_color="#0f172a", lw=1.2):
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2,
            y + h - 2.3,
            title,
            ha="center",
            va="top",
            fontsize=8.6,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + (h - 3.6) / 2,
            body,
            ha="center",
            va="center",
            fontsize=7.5,
            color="#334155",
            linespacing=1.35,
        )

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#475569", lw=1.3, mutation_scale=12),
        )

    # Row 1: Ingestion & Preprocessing
    box(
        2,
        22,
        18,
        14,
        "1. Input & Praproses",
        "Upload / Folder Lokal\nAuto-rotasi EXIF\nValidasi format & skip korup\nHash SHA-256 + Thumbnail",
        fc="#f1f5f9",
        ec="#475569",
    )

    # Upper Branch: Similarity + Clustering
    box(
        25,
        36,
        22,
        15,
        "2A. Saringan Tahap 1",
        "Shortcut SHA-256 (exact=1,0)\npHash 2D-DCT (63 bit AC)\nHSV Global H-S + Grid 2x2\n(Stabilisasi Hue S<20)",
        fc="#eff6ff",
        ec="#2563eb",
        title_color="#1e3a8a",
    )
    box(
        52,
        36,
        22,
        15,
        "2B. Verifikasi Tahap 2",
        "SSIM Grayscale (256x256)\nORB + Lowe Ratio Test\nRANSAC Homography Guard\nAdaptive Fusion (Blur / Burst)",
        fc="#eff6ff",
        ec="#2563eb",
        title_color="#1e3a8a",
    )
    box(
        79,
        36,
        19,
        15,
        "3. Pengelompokan",
        "Matriks Jarak D = 1 - S\nAgglomerative Clustering\n(Average / Complete)\nAnti-Chaining + Tunggal",
        fc="#f5f3ff",
        ec="#6d28d9",
        title_color="#4c1d95",
    )

    # Lower Branch: NR-IQA 5 Pillars
    box(
        25,
        6,
        49,
        16,
        "4. Penilaian Kualitas Citra Tanpa Referensi (NR-IQA 5 Pilar, Skala 0-100)",
        "P1 Ketajaman (35%): Gaussian s=0,8 + Tenengrad + Structure Tensor + Laplacian (Grid 6x6)\n"
        "P2 Pencahayaan (20%): Histogram & Clipping   |   P3 Derau (15%): Block MAD-Immerkaer\n"
        "P4 Kontras (15%): RMS, P95-P5, Entropi   |   P5 Res & JPEG (15%): Megapiksel & Blok 8x8",
        fc="#ecfdf5",
        ec="#059669",
        title_color="#065f46",
    )

    # Final Output Block
    box(
        79,
        6,
        19,
        16,
        "5. Seleksi & Ekspor",
        "Ranking per Grup\nTie-Breaker (d < 0,25)\nReview & Override UI\nExport Lossless ZIP/Folder\n+ summary_report.csv",
        fc="#fffbeb",
        ec="#b45309",
        title_color="#78350f",
    )

    # Arrows
    arrow(20.6, 33, 24.4, 42)
    arrow(20.6, 25, 24.4, 15)
    arrow(47.6, 43.5, 51.4, 43.5)
    arrow(74.6, 43.5, 78.4, 43.5)
    arrow(88.5, 35.4, 88.5, 22.8)
    arrow(74.6, 14, 78.4, 14)

    ax.text(
        50,
        54.2,
        "Arsitektur Pipeline Pengolahan Citra Klasik — Deteksi Foto Serupa dan Pemilihan Kualitas Terbaik",
        ha="center",
        va="center",
        fontsize=10.2,
        fontweight="bold",
        color="#0f172a",
    )
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_tid2013_per_distortion_srcc(
    per_dist_df: pd.DataFrame,
    title: str = "Korelasi Within-Scene SRCC dan Akurasi Top-1 per Jenis Distorsi (TID2013)",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Horizontal bar chart comparing Within-Scene SRCC and Top-1 accuracy across TID2013 distortions."""
    df_s = per_dist_df.sort_values("Mean Within-Scene SRCC", ascending=True).reset_index(drop=True)
    y = np.arange(len(df_s))

    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=140)
    b1 = ax.barh(y + 0.18, df_s["Mean Within-Scene SRCC"], height=0.34, color="#2563eb", label="Mean Within-Scene SRCC")
    b2 = ax.barh(y - 0.18, df_s["Top-1 Acc"], height=0.34, color="#059669", alpha=0.85, label="Within-Scene Top-1 Accuracy")

    for bar, v in zip(b1, df_s["Mean Within-Scene SRCC"]):
        ax.text(min(1.06, v + 0.015), bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=8)
    for bar, v in zip(b2, df_s["Top-1 Acc"]):
        ax.text(min(1.06, v + 0.015), bar.get_y() + bar.get_height() / 2, f"{v*100:.0f}%", va="center", ha="left", fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(df_s["Jenis Distorsi"], fontsize=8.5)
    ax.set_xlim(0.0, 1.14)
    ax.set_xlabel("Skor (0,00 - 1,00)")
    ax.set_title(title, fontsize=10.2, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.3)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_burst_case_study(
    result: PipelineResult,
    max_groups: int = 3,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Visual summary comparing Best Pick vs lowest-scoring shot across top real burst groups."""
    groups = sorted(
        result.similar_groups,
        key=lambda g: (
            result.qualities[g.image_ids[0]].total_score - result.qualities[g.image_ids[-1]].total_score
        ),
        reverse=True,
    )[:max_groups]

    n_rows = len(groups)
    fig, axes = plt.subplots(n_rows, 2, figsize=(10.2, 3.4 * n_rows), dpi=135)
    if n_rows == 1:
        axes = np.array([axes])

    for r_idx, grp in enumerate(groups):
        best_id = grp.recommended_best_id
        worst_id = grp.image_ids[-1]
        rec_b, rec_w = result.records[best_id], result.records[worst_id]
        q_b, q_w = result.qualities[best_id], result.qualities[worst_id]

        axes[r_idx, 0].imshow(rec_b.thumbnail_rgb)
        axes[r_idx, 0].set_title(
            f"{grp.group_id} Terpilih (n={len(grp.image_ids)}) — {rec_b.filename}\n"
            f"Skor {q_b.total_score:.1f} | Tajam {q_b.sharpness_score:.1f} | Cahaya {q_b.exposure_score:.1f}",
            fontsize=7.8,
            color="#047857",
            fontweight="bold",
            pad=6,
        )
        axes[r_idx, 0].axis("off")

        axes[r_idx, 1].imshow(rec_w.thumbnail_rgb)
        axes[r_idx, 1].set_title(
            f"{grp.group_id} Disisihkan — {rec_w.filename}\n"
            f"Skor {q_w.total_score:.1f} | Tajam {q_w.sharpness_score:.1f} | Cahaya {q_w.exposure_score:.1f}",
            fontsize=7.8,
            color="#475569",
            pad=6,
        )
        axes[r_idx, 1].axis("off")

    fig.suptitle(
        "Studi Kasus Foto Burst Kamera Smartphone — Perbandingan Foto Terpilih vs Disisihkan",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.subplots_adjust(wspace=0.22, hspace=0.28, top=0.92, bottom=0.02, left=0.03, right=0.97)
    _maybe_save(fig, save_path)
    return fig
