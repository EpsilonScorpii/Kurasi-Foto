"""Two-stage classical image similarity engine (Level 1 Near-Duplicate + Level 2 Burst).

Stage 1 (Fast Candidate Filtering):
    - SHA-256 exact byte match shortcut
    - Perceptual Hash (pHash via 2D-DCT, AC coefficients only -> illumination-invariant)
    - HSV Color Histogram (Global 2D H-S + 2x2 Spatial Grid HSV via Bhattacharyya)

Stage 2 (Adaptive Verification):
    - SSIM (Structural Similarity on normalized 256x256 grayscale)
    - ORB Feature Matching + Lowe's Ratio Test + RANSAC Homography (with geometric sanity checks)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity as skimage_ssim

from .config import ORB_MAX_DIM, ORB_NFEATURES, SSIM_SIZE, SimilarityPreset
from .io_utils import resize_max_dim
from .models import ImageFeatures, ImageRecord, PairSimilarity

_ORB_DETECTOR = cv2.ORB_create(nfeatures=ORB_NFEATURES, scaleFactor=1.2, nlevels=8)
_BF_MATCHER = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)


def compute_phash_2d_dct(bgr: np.ndarray) -> np.ndarray:
    """Compute 64-bit perceptual hash using 2D-DCT (low-frequency 8x8 block).

    The DC component at (0, 0) is excluded from median calculation and masked
    to False so global exposure shifts do not distort the perceptual hash.
    """
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct_full = cv2.dct(small)
    dct_low = dct_full[:8, :8].flatten()
    ac_coeffs = dct_low[1:]
    median_ac = float(np.median(ac_coeffs))
    bits = np.zeros(64, dtype=bool)
    bits[1:] = ac_coeffs > median_ac
    return bits


def phash_similarity(bits_a: np.ndarray, bits_b: np.ndarray) -> float:
    """Normalized Hamming similarity over the 63 AC bits of pHash in [0, 1]."""
    hamming = int(np.count_nonzero(bits_a[1:] != bits_b[1:]))
    return float(1.0 - (hamming / 63.0))


def compute_hsv_histograms(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (1) global 2D H-S histogram and (2) 2x2 spatial-grid HSV histogram.

    Achromatic pixels (S < 20) have their Hue stabilized to 0 so JPEG chroma noise
    on grayscale/asphalt/neutral scenes cannot corrupt histogram similarity.
    """
    small = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hsv[hsv[:, :, 1] < 20, 0] = 0

    # Global 2D H-S histogram (robust against luminance/exposure changes)
    hist_hs = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256]).astype(np.float32)
    hist_hs_sum = float(hist_hs.sum())
    if hist_hs_sum > 0:
        hist_hs /= hist_hs_sum

    # 2x2 spatial grid HSV histogram (preserves coarse spatial color layout)
    quad_hists: List[np.ndarray] = []
    h, w = hsv.shape[:2]
    mh, mw = h // 2, w // 2
    for r0, r1 in ((0, mh), (mh, h)):
        for c0, c1 in ((0, mw), (mw, w)):
            patch = hsv[r0:r1, c0:c1]
            q_hist = cv2.calcHist(
                [patch], [0, 1, 2], None, [12, 8, 6], [0, 180, 0, 256, 0, 256]
            ).astype(np.float32).flatten()
            q_sum = float(q_hist.sum())
            if q_sum > 0:
                q_hist /= q_sum
            quad_hists.append(q_hist)

    hist_spatial = np.concatenate(quad_hists).astype(np.float32)
    sp_sum = float(hist_spatial.sum())
    if sp_sum > 0:
        hist_spatial /= sp_sum

    return hist_hs, hist_spatial


def hsv_similarity(
    hs_a: np.ndarray,
    sp_a: np.ndarray,
    hs_b: np.ndarray,
    sp_b: np.ndarray,
) -> float:
    """Bhattacharyya-based HSV color similarity in [0, 1]."""
    d_hs = float(cv2.compareHist(hs_a, hs_b, cv2.HISTCMP_BHATTACHARYYA))
    d_sp = float(cv2.compareHist(sp_a, sp_b, cv2.HISTCMP_BHATTACHARYYA))
    sim_hs = float(np.clip(1.0 - d_hs, 0.0, 1.0))
    sim_sp = float(np.clip(1.0 - d_sp, 0.0, 1.0))
    return float(0.55 * sim_hs + 0.45 * sim_sp)


def extract_orb_features(bgr: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Extract ORB keypoints (x, y) and binary descriptors on resized grayscale image."""
    gray = cv2.cvtColor(resize_max_dim(bgr, ORB_MAX_DIM), cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = _ORB_DETECTOR.detectAndCompute(gray, None)
    if not keypoints or descriptors is None or len(keypoints) == 0:
        return np.empty((0, 2), dtype=np.float32), None
    pts = np.array([kp.pt for kp in keypoints], dtype=np.float32)
    return pts, descriptors


def extract_image_features(record: ImageRecord, bgr: np.ndarray) -> ImageFeatures:
    """Extract all compact Stage-1 and Stage-2 visual features once per image."""
    phash_bits = compute_phash_2d_dct(bgr)
    hist_hs, hist_spatial = compute_hsv_histograms(bgr)
    gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_ssim = cv2.resize(gray_full, SSIM_SIZE, interpolation=cv2.INTER_AREA)
    orb_pts, orb_des = extract_orb_features(bgr)

    return ImageFeatures(
        image_id=record.id,
        sha256=record.sha256,
        width=record.width,
        height=record.height,
        phash_bits=phash_bits,
        hsv_hist_hs=hist_hs,
        hsv_hist_spatial=hist_spatial,
        gray_ssim=gray_ssim,
        orb_keypoints_xy=orb_pts,
        orb_descriptors=orb_des,
    )


def compute_ssim_similarity(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    """Compute clamped Structural Similarity Index (SSIM) in [0, 1]."""
    val = float(skimage_ssim(gray_a, gray_b, data_range=255))
    return float(np.clip(val, 0.0, 1.0))


def _is_valid_homography(H: Optional[np.ndarray]) -> bool:
    """Reject degenerate/collapsed projective homographies to prevent false positives."""
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return False
    # Normalize so H[2, 2] == 1
    if abs(H[2, 2]) < 1e-6:
        return False
    Hn = H / H[2, 2]
    det = float(Hn[0, 0] * Hn[1, 1] - Hn[0, 1] * Hn[1, 0])
    # Reject reflections, collapses, or extreme >6x area distortion
    if det < 0.15 or det > 6.5:
        return False
    # Reject severe projective distortion
    if abs(Hn[2, 0]) > 0.004 or abs(Hn[2, 1]) > 0.004:
        return False
    return True


def compute_orb_ransac_similarity(
    pts_a: np.ndarray,
    des_a: Optional[np.ndarray],
    pts_b: np.ndarray,
    des_b: Optional[np.ndarray],
    ratio_thresh: float = 0.78,
) -> Tuple[int, int, float, float]:
    """Match ORB descriptors with Lowe's ratio test + RANSAC Homography verification.

    Returns:
        (good_matches_count, inlier_count, inlier_ratio, orb_score_0_to_1)
    """
    if (
        des_a is None
        or des_b is None
        or len(pts_a) < 8
        or len(pts_b) < 8
    ):
        return 0, 0, 0.0, 0.0

    try:
        knn = _BF_MATCHER.knnMatch(des_a, des_b, k=2)
    except cv2.error:
        return 0, 0, 0.0, 0.0

    good_indices: List[Tuple[int, int]] = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair[0], pair[1]
        if m.distance < ratio_thresh * n.distance:
            good_indices.append((m.queryIdx, m.trainIdx))

    n_good = len(good_indices)
    if n_good < 8:
        return n_good, 0, 0.0, 0.0

    src_pts = np.array([pts_a[q] for q, _ in good_indices], dtype=np.float32).reshape(-1, 1, 2)
    dst_pts = np.array([pts_b[t] for _, t in good_indices], dtype=np.float32).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransacReprojThreshold=5.0)
    if mask is None or not _is_valid_homography(H):
        return n_good, 0, 0.0, 0.0

    inlier_mask = mask.ravel().astype(bool)
    n_inliers = int(np.count_nonzero(inlier_mask))
    if n_inliers < 10:
        return n_good, n_inliers, n_inliers / max(1.0, float(n_good)), 0.0

    # Spatial spread check: ensure inliers are not clustered in a tiny watermark/corner
    inlier_src = src_pts[inlier_mask].reshape(-1, 2)
    spread = float(np.hypot(np.std(inlier_src[:, 0]), np.std(inlier_src[:, 1])))
    if spread < 12.0:
        return n_good, n_inliers, n_inliers / max(1.0, float(n_good)), 0.0

    precision_term = float(np.clip(n_inliers / max(1.0, float(n_good)), 0.0, 1.0))
    count_term = float(1.0 - math.exp(-(n_inliers - 8) / 20.0))
    min_kp = float(min(len(pts_a), len(pts_b)))
    coverage_term = float(np.clip(n_inliers / max(20.0, 0.16 * min_kp), 0.0, 1.0))

    orb_score = 0.60 * count_term + 0.25 * coverage_term + 0.15 * precision_term
    if n_inliers < 15:
        orb_score *= 0.55  # conservative ramp just above noise floor

    return n_good, n_inliers, precision_term, float(np.clip(orb_score, 0.0, 1.0))


def compare_image_pair(
    feat_a: ImageFeatures,
    feat_b: ImageFeatures,
    preset: SimilarityPreset,
) -> PairSimilarity:
    """Compare two ImageFeatures via 2-stage classical pipeline + adaptive fusion."""
    # Shortcut 0: Exact byte-identical duplicate via SHA-256
    if feat_a.sha256 == feat_b.sha256:
        return PairSimilarity(
            id_a=feat_a.image_id,
            id_b=feat_b.image_id,
            is_exact_duplicate=True,
            stage1_passed=True,
            phash_sim=1.0,
            hsv_sim=1.0,
            ssim_sim=1.0,
            orb_good_matches=min(len(feat_a.orb_keypoints_xy), len(feat_b.orb_keypoints_xy)),
            orb_inliers=min(len(feat_a.orb_keypoints_xy), len(feat_b.orb_keypoints_xy)),
            orb_inlier_ratio=1.0,
            orb_score=1.0,
            final_similarity=1.0,
            match_reason="File identik (SHA-256)",
        )

    # Stage 1: Fast candidate generation (pHash 2D-DCT OR HSV Histogram)
    p_sim = phash_similarity(feat_a.phash_bits, feat_b.phash_bits)
    h_sim = hsv_similarity(
        feat_a.hsv_hist_hs,
        feat_a.hsv_hist_spatial,
        feat_b.hsv_hist_hs,
        feat_b.hsv_hist_spatial,
    )

    stage1_passed = (p_sim >= preset.phash_gate) or (h_sim >= preset.hsv_gate)
    if not stage1_passed:
        rough = float(np.clip(min(0.45, 0.50 * p_sim + 0.50 * h_sim), 0.0, 1.0))
        return PairSimilarity(
            id_a=feat_a.image_id,
            id_b=feat_b.image_id,
            is_exact_duplicate=False,
            stage1_passed=False,
            phash_sim=p_sim,
            hsv_sim=h_sim,
            ssim_sim=0.0,
            orb_good_matches=0,
            orb_inliers=0,
            orb_inlier_ratio=0.0,
            orb_score=0.0,
            final_similarity=rough,
            match_reason="Ditolak Saringan Tahap 1 (pHash & HSV rendah)",
        )

    # Stage 2: Detailed verification (SSIM + ORB/RANSAC)
    s_sim = compute_ssim_similarity(feat_a.gray_ssim, feat_b.gray_ssim)
    n_good, n_inliers, inlier_ratio, o_score = compute_orb_ransac_similarity(
        feat_a.orb_keypoints_xy,
        feat_a.orb_descriptors,
        feat_b.orb_keypoints_xy,
        feat_b.orb_descriptors,
    )

    # Adaptive Fusion:
    # Path A (Aligned / Near-duplicate / Blurry burst): strong pHash + SSIM + HSV
    aligned_score = 0.45 * p_sim + 0.40 * s_sim + 0.15 * h_sim

    # Guard against extreme exposure shift where SSIM luminance term dips while pHash & HSV stay high
    if p_sim >= 0.88 and h_sim >= 0.65:
        exposure_aligned_score = 0.65 * p_sim + 0.20 * h_sim + 0.15 * s_sim
        aligned_score = max(aligned_score, exposure_aligned_score)

    # Path B (Shifted / Rotated / Cropped burst): strong ORB/RANSAC + HSV
    if n_inliers >= 12 and o_score > 0.0:
        geometric_score = 0.78 * o_score + 0.12 * h_sim + 0.10 * max(p_sim, s_sim)
        if n_inliers >= 30:
            # Strong geometrically verified homography should survive exposure/chroma shifts
            geometric_score = max(geometric_score, 0.88 * o_score + 0.12 * max(p_sim, h_sim))
    else:
        geometric_score = 0.0

    # Combine adaptively with a modest confirmation bonus when both paths agree
    final_sim = max(aligned_score, geometric_score)
    if aligned_score >= 0.65 and geometric_score >= 0.65:
        final_sim = min(1.0, final_sim + 0.04)
        reason = "Struktur & fitur cocok (pHash/SSIM + ORB)"
    elif geometric_score > aligned_score and geometric_score >= preset.threshold:
        reason = "Jepretan bergeser / terpotong ringan (ORB + RANSAC)"
    elif aligned_score >= preset.threshold:
        reason = "Struktur hampir identik (pHash + SSIM)"
    else:
        reason = "Di bawah ambang kemiripan"

    return PairSimilarity(
        id_a=feat_a.image_id,
        id_b=feat_b.image_id,
        is_exact_duplicate=False,
        stage1_passed=True,
        phash_sim=p_sim,
        hsv_sim=h_sim,
        ssim_sim=s_sim,
        orb_good_matches=n_good,
        orb_inliers=n_inliers,
        orb_inlier_ratio=inlier_ratio,
        orb_score=o_score,
        final_similarity=float(np.clip(final_sim, 0.0, 1.0)),
        match_reason=reason,
    )


def compute_similarity_matrix(
    ordered_ids: List[str],
    features_by_id: Dict[str, ImageFeatures],
    preset: SimilarityPreset,
) -> Tuple[np.ndarray, Dict[Tuple[str, str], PairSimilarity]]:
    """Compute symmetric N x N similarity matrix and detailed pairwise diagnostics."""
    n = len(ordered_ids)
    sim_matrix = np.eye(n, dtype=np.float32)
    pair_map: Dict[Tuple[str, str], PairSimilarity] = {}

    for i in range(n):
        id_a = ordered_ids[i]
        feat_a = features_by_id[id_a]
        for j in range(i + 1, n):
            id_b = ordered_ids[j]
            feat_b = features_by_id[id_b]
            pair_sim = compare_image_pair(feat_a, feat_b, preset)
            sim_matrix[i, j] = pair_sim.final_similarity
            sim_matrix[j, i] = pair_sim.final_similarity
            pair_map[(id_a, id_b)] = pair_sim

    return sim_matrix, pair_map
