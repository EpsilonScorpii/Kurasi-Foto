"""Agglomerative clustering (anti-chaining) and deterministic quality ranking."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .config import TIE_BREAKER_MARGIN
from .models import ImageRecord, PhotoGroup, QualityBreakdown


def rank_group_members(
    member_ids: List[str],
    records: Dict[str, ImageRecord],
    qualities: Dict[str, QualityBreakdown],
    tie_margin: float = TIE_BREAKER_MARGIN,
) -> Tuple[List[str], bool, str]:
    """Sort photos in a group from best to worst using quality score + deterministic tie-breaker.

    When the top candidates are within `tie_margin` points of the highest total score,
    deterministic tie-breaking resolves the winner by:
        1. Higher pixel resolution (width * height)
        2. Higher sharpness score (prevents JPEG byte-size jitter from overriding sharper same-res bursts)
        3. Larger file size in bytes (lower re-compression loss)
        4. Higher total score
        5. Lexicographical filename
    """
    if len(member_ids) <= 1:
        return list(member_ids), False, ""

    # Initial primary sort by total quality score descending
    by_score = sorted(
        member_ids,
        key=lambda iid: (
            -qualities[iid].total_score,
            -(records[iid].width * records[iid].height),
            -qualities[iid].sharpness_score,
            -records[iid].file_size_bytes,
            records[iid].filename.lower(),
        ),
    )

    top_score = qualities[by_score[0]].total_score
    contenders = [
        iid for iid in by_score if (top_score - qualities[iid].total_score) < tie_margin
    ]
    others = [iid for iid in by_score if iid not in contenders]

    if len(contenders) <= 1:
        return by_score, False, ""

    # Deterministic tie-breaker among near-tied top contenders
    def tie_key(iid: str) -> Tuple[int, float, int, float, str]:
        rec = records[iid]
        q = qualities[iid]
        return (
            -(rec.width * rec.height),
            -q.sharpness_score,
            -rec.file_size_bytes,
            -q.total_score,
            rec.filename.lower(),
        )

    ranked_contenders = sorted(contenders, key=tie_key)
    winner = ranked_contenders[0]
    runner_up = ranked_contenders[1]

    rec_w, rec_r = records[winner], records[runner_up]
    q_w, q_r = qualities[winner], qualities[runner_up]
    if (rec_w.width * rec_w.height) != (rec_r.width * rec_r.height):
        reason = (
            f"Skor nyaris sama — memilih resolusi lebih tinggi "
            f"({rec_w.width}×{rec_w.height} dibanding {rec_r.width}×{rec_r.height})."
        )
    elif abs(q_w.sharpness_score - q_r.sharpness_score) > 1e-4:
        reason = (
            f"Skor nyaris sama — memilih ketajaman lebih tinggi "
            f"({q_w.sharpness_score:.1f} dibanding {q_r.sharpness_score:.1f})."
        )
    elif rec_w.file_size_bytes != rec_r.file_size_bytes:
        reason = (
            f"Skor nyaris sama — memilih file asli lebih besar "
            f"({rec_w.file_size_bytes / 1024:.0f} KB dibanding {rec_r.file_size_bytes / 1024:.0f} KB)."
        )
    else:
        reason = f"Skor identik — memilih berdasarkan urutan nama file ({rec_w.filename})."

    return ranked_contenders + others, True, reason


# Backward-compatible private alias
_rank_group_members = rank_group_members


def _compute_intra_cluster_stats(
    member_indices: List[int], sim_matrix: np.ndarray
) -> Tuple[float, float]:
    """Compute average and minimum pairwise similarity inside a cluster."""
    if len(member_indices) <= 1:
        return 1.0, 1.0
    sims: List[float] = []
    for i in range(len(member_indices)):
        for j in range(i + 1, len(member_indices)):
            sims.append(float(sim_matrix[member_indices[i], member_indices[j]]))
    return float(np.mean(sims)), float(np.min(sims))


def cluster_and_rank_photos(
    ordered_ids: List[str],
    similarity_matrix: np.ndarray,
    records: Dict[str, ImageRecord],
    qualities: Dict[str, QualityBreakdown],
    similarity_threshold: float,
    linkage_method: str = "average",
) -> Tuple[List[PhotoGroup], List[PhotoGroup]]:
    """Cluster similar photos via Agglomerative Clustering and rank each group.

    Uses SciPy hierarchical clustering with 'average' or 'complete' linkage to avoid
    the single-linkage chaining effect (A~B~C merging unrelated A and C).
    """
    n = len(ordered_ids)
    if n == 0:
        return [], []

    if linkage_method not in ("average", "complete"):
        linkage_method = "average"

    if n == 1:
        iid = ordered_ids[0]
        single = PhotoGroup(
            group_id="U01",
            is_singleton=True,
            image_ids=[iid],
            recommended_best_id=iid,
            tie_breaker_used=False,
            tie_breaker_reason="",
            avg_intra_similarity=1.0,
            min_intra_similarity=1.0,
        )
        return [], [single]

    # Convert similarity matrix S in [0, 1] to symmetric distance matrix D = 1 - S
    dist_matrix = np.clip(1.0 - similarity_matrix.astype(np.float64), 0.0, 1.0)
    np.fill_diagonal(dist_matrix, 0.0)
    dist_matrix = 0.5 * (dist_matrix + dist_matrix.T)
    condensed_dist = squareform(dist_matrix, checks=False)

    Z = linkage(condensed_dist, method=linkage_method)
    dist_threshold = float(np.clip(1.0 - similarity_threshold, 0.0, 1.0))
    labels = fcluster(Z, t=dist_threshold, criterion="distance")

    clusters_by_label: Dict[int, List[int]] = {}
    for idx, label in enumerate(labels):
        clusters_by_label.setdefault(int(label), []).append(idx)

    raw_similar: List[Tuple[int, float, PhotoGroup]] = []
    raw_unique: List[Tuple[float, PhotoGroup]] = []

    for indices in clusters_by_label.values():
        member_ids = [ordered_ids[i] for i in indices]
        avg_sim, min_sim = _compute_intra_cluster_stats(indices, similarity_matrix)
        ranked_ids, tie_used, tie_reason = _rank_group_members(
            member_ids, records, qualities
        )
        best_id = ranked_ids[0]
        best_score = qualities[best_id].total_score

        group = PhotoGroup(
            group_id="",
            is_singleton=(len(ranked_ids) == 1),
            image_ids=ranked_ids,
            recommended_best_id=best_id,
            tie_breaker_used=tie_used,
            tie_breaker_reason=tie_reason,
            avg_intra_similarity=avg_sim,
            min_intra_similarity=min_sim,
        )
        if group.is_singleton:
            raw_unique.append((best_score, group))
        else:
            raw_similar.append((len(ranked_ids), best_score, group))

    # Deterministic display ordering: largest groups first, then best quality descending
    raw_similar.sort(key=lambda item: (-item[0], -item[1], records[item[2].recommended_best_id].filename.lower()))
    raw_unique.sort(key=lambda item: (-item[0], records[item[1].recommended_best_id].filename.lower()))

    similar_groups: List[PhotoGroup] = []
    for idx, (_, _, grp) in enumerate(raw_similar, start=1):
        grp.group_id = f"G{idx:02d}"
        similar_groups.append(grp)

    unique_groups: List[PhotoGroup] = []
    for idx, (_, grp) in enumerate(raw_unique, start=1):
        grp.group_id = f"U{idx:02d}"
        unique_groups.append(grp)

    return similar_groups, unique_groups
