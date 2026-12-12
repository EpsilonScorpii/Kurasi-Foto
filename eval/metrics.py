"""Quantitative evaluation metrics for clustering, best-pick selection, and NR-IQA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, pearsonr, spearmanr

from core.clustering import cluster_and_rank_photos, rank_group_members
from core.config import QualityWeights
from core.models import PipelineResult
from core.pipeline import ExtractedBatch, run_grouping_and_ranking


@dataclass
class ClusteringMetrics:
    """Pairwise & B-Cubed clustering quality metrics against ground-truth groups."""

    tp: int
    fp: int
    fn: int
    tn: int
    pairwise_precision: float
    pairwise_recall: float
    pairwise_f1: float
    bcubed_precision: float
    bcubed_recall: float
    bcubed_f1: float
    exact_group_matches: int
    total_gt_multi_groups: int
    exact_group_rate: float


@dataclass
class BestPickMetrics:
    """Top-1 accuracy for selecting the ground-truth highest-quality photo in each group."""

    evaluated_groups: int
    nriqa_top1_hits: int
    nriqa_top1_accuracy: float
    end_to_end_hits: int
    end_to_end_accuracy: float
    details: List[Dict[str, object]]


@dataclass
class CorrelationMetrics:
    """Correlation between predicted NR-IQA scores and human MOS ratings."""

    n_samples: int
    overall_srcc: float
    overall_plcc: float
    overall_krcc: float
    mean_within_scene_srcc: float
    n_scenes: int
    within_scene_top1_hits: int
    within_scene_top1_accuracy: float


def _predicted_cluster_map(result: PipelineResult) -> Dict[str, str]:
    pred_map: Dict[str, str] = {}
    for grp in list(result.similar_groups) + list(result.unique_groups):
        for iid in grp.image_ids:
            pred_map[iid] = grp.group_id
    return pred_map


def evaluate_clustering(
    result: PipelineResult,
    gt_group_by_id: Dict[str, str],
) -> ClusteringMetrics:
    """Compute pairwise Precision/Recall/F1, B-Cubed Precision/Recall/F1, and exact group match."""
    pred_map = _predicted_cluster_map(result)
    ids = [iid for iid in result.ordered_ids if iid in gt_group_by_id and iid in pred_map]
    n = len(ids)

    tp = fp = fn = tn = 0
    for i in range(n):
        gi = gt_group_by_id[ids[i]]
        pi = pred_map[ids[i]]
        for j in range(i + 1, n):
            same_gt = gi == gt_group_by_id[ids[j]]
            same_pred = pi == pred_map[ids[j]]
            if same_gt and same_pred:
                tp += 1
            elif (not same_gt) and same_pred:
                fp += 1
            elif same_gt and (not same_pred):
                fn += 1
            else:
                tn += 1

    pw_prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    pw_rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    pw_f1 = (2.0 * pw_prec * pw_rec / (pw_prec + pw_rec)) if (pw_prec + pw_rec) > 0 else 0.0

    # B-Cubed metrics (weights every image equally regardless of cluster size)
    gt_clusters: Dict[str, set[str]] = {}
    pred_clusters: Dict[str, set[str]] = {}
    for iid in ids:
        gt_clusters.setdefault(gt_group_by_id[iid], set()).add(iid)
        pred_clusters.setdefault(pred_map[iid], set()).add(iid)

    bc_precs: List[float] = []
    bc_recs: List[float] = []
    for iid in ids:
        g_set = gt_clusters[gt_group_by_id[iid]]
        p_set = pred_clusters[pred_map[iid]]
        inter = len(g_set & p_set)
        bc_precs.append(inter / len(p_set))
        bc_recs.append(inter / len(g_set))

    bc_prec = float(np.mean(bc_precs)) if bc_precs else 0.0
    bc_rec = float(np.mean(bc_recs)) if bc_recs else 0.0
    bc_f1 = (2.0 * bc_prec * bc_rec / (bc_prec + bc_rec)) if (bc_prec + bc_rec) > 0 else 0.0

    # Exact group recovery for ground-truth multi-photo groups
    pred_sets = set(frozenset(s) for s in pred_clusters.values())
    gt_multi = [frozenset(s) for s in gt_clusters.values() if len(s) >= 2]
    exact_matches = sum(1 for g in gt_multi if g in pred_sets)
    exact_rate = exact_matches / len(gt_multi) if gt_multi else 1.0

    return ClusteringMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        pairwise_precision=float(pw_prec),
        pairwise_recall=float(pw_rec),
        pairwise_f1=float(pw_f1),
        bcubed_precision=bc_prec,
        bcubed_recall=bc_rec,
        bcubed_f1=bc_f1,
        exact_group_matches=exact_matches,
        total_gt_multi_groups=len(gt_multi),
        exact_group_rate=float(exact_rate),
    )


def evaluate_best_pick(
    result: PipelineResult,
    gt_group_by_id: Dict[str, str],
    gt_best_ids_by_group: Dict[str, set[str]],
) -> BestPickMetrics:
    """Evaluate Top-1 Best-Pick accuracy both standalone (NR-IQA) and end-to-end (clustering + NR-IQA)."""
    gt_members: Dict[str, List[str]] = {}
    for iid in result.ordered_ids:
        if iid in gt_group_by_id:
            gt_members.setdefault(gt_group_by_id[iid], []).append(iid)

    pred_group_by_id = {
        iid: grp for grp in list(result.similar_groups) + list(result.unique_groups) for iid in grp.image_ids
    }

    evaluated = 0
    nriqa_hits = 0
    e2e_hits = 0
    details: List[Dict[str, object]] = []

    for gt_gid, member_ids in sorted(gt_members.items()):
        if len(member_ids) < 2 or gt_gid not in gt_best_ids_by_group:
            continue
        true_bests = gt_best_ids_by_group[gt_gid] & set(member_ids)
        if not true_bests:
            continue
        evaluated += 1

        # 1. Standalone NR-IQA ranking using the exact same deterministic ranker as clustering
        ranked, _, _ = rank_group_members(
            member_ids, result.records, result.qualities
        )
        nriqa_pick = ranked[0]
        nriqa_ok = nriqa_pick in true_bests
        if nriqa_ok:
            nriqa_hits += 1

        # 2. End-to-end check: did the predicted cluster containing a true best choose a true best AND group >=2 members?
        sample_true = next(iter(true_bests))
        pred_grp = pred_group_by_id.get(sample_true)
        e2e_ok = False
        pred_pick_name = ""
        if pred_grp is not None:
            pred_pick_name = result.records[pred_grp.recommended_best_id].filename
            same_gt_in_pred = set(pred_grp.image_ids) & set(member_ids)
            e2e_ok = (len(same_gt_in_pred) >= 2) and (pred_grp.recommended_best_id in true_bests)
            if e2e_ok:
                e2e_hits += 1

        details.append(
            {
                "gt_group": gt_gid,
                "group_size": len(member_ids),
                "true_best_files": ", ".join(sorted(result.records[i].filename for i in true_bests)),
                "nriqa_pick": result.records[nriqa_pick].filename,
                "nriqa_score": round(result.qualities[nriqa_pick].total_score, 2),
                "nriqa_correct": nriqa_ok,
                "e2e_pick": pred_pick_name,
                "e2e_correct": e2e_ok,
            }
        )

    return BestPickMetrics(
        evaluated_groups=evaluated,
        nriqa_top1_hits=nriqa_hits,
        nriqa_top1_accuracy=(nriqa_hits / evaluated) if evaluated > 0 else 0.0,
        end_to_end_hits=e2e_hits,
        end_to_end_accuracy=(e2e_hits / evaluated) if evaluated > 0 else 0.0,
        details=details,
    )


def evaluate_nriqa_vs_mos(df: pd.DataFrame) -> CorrelationMetrics:
    """Compute SRCC, PLCC, KRCC, mean within-scene SRCC, and within-scene Top-1 accuracy.

    Expected columns in `df`: ['scene_id', 'mos', 'pred_score'] (and optionally 'is_reference').
    """
    valid = df.dropna(subset=["mos", "pred_score"]).copy()
    n = len(valid)
    if n < 3:
        return CorrelationMetrics(n, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0)

    mos_vals = valid["mos"].to_numpy(dtype=np.float64)
    pred_vals = valid["pred_score"].to_numpy(dtype=np.float64)

    srcc = float(spearmanr(mos_vals, pred_vals).statistic) if np.std(pred_vals) > 1e-9 else 0.0
    plcc = float(pearsonr(mos_vals, pred_vals).statistic) if np.std(pred_vals) > 1e-9 else 0.0
    krcc = float(kendalltau(mos_vals, pred_vals).statistic) if np.std(pred_vals) > 1e-9 else 0.0

    scene_srccs: List[float] = []
    top1_hits = 0
    n_scenes = 0

    for _, grp_df in valid.groupby("scene_id"):
        if len(grp_df) < 3:
            continue
        n_scenes += 1
        g_mos = grp_df["mos"].to_numpy(dtype=np.float64)
        g_pred = grp_df["pred_score"].to_numpy(dtype=np.float64)
        if np.std(g_mos) > 1e-9 and np.std(g_pred) > 1e-9:
            val = float(spearmanr(g_mos, g_pred).statistic)
            if np.isfinite(val):
                scene_srccs.append(val)

        # Within-scene Top-1 check: does predicted best land among top-MOS (within 0.15 MOS tolerance)?
        max_mos = float(np.max(g_mos))
        best_pred_idx = int(np.argmax(g_pred))
        if g_mos[best_pred_idx] >= max_mos - 0.15:
            top1_hits += 1

    mean_scene_srcc = float(np.mean(scene_srccs)) if scene_srccs else 0.0
    top1_acc = (top1_hits / n_scenes) if n_scenes > 0 else 0.0

    return CorrelationMetrics(
        n_samples=n,
        overall_srcc=srcc,
        overall_plcc=plcc,
        overall_krcc=krcc,
        mean_within_scene_srcc=mean_scene_srcc,
        n_scenes=n_scenes,
        within_scene_top1_hits=top1_hits,
        within_scene_top1_accuracy=float(top1_acc),
    )


def sweep_similarity_thresholds(
    batch: ExtractedBatch,
    gt_group_by_id: Dict[str, str],
    thresholds: Sequence[float] = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90),
    linkage_method: str = "average",
    quality_weights: Optional[QualityWeights] = None,
) -> pd.DataFrame:
    """Evaluate clustering precision, recall, pairwise F1, and B-Cubed F1 across thresholds.

    Computes the Stage-2 similarity matrix once (reusing an existing cached balanced matrix
    when available) and sweeps Agglomerative Clustering across every threshold in milliseconds.
    """
    base_res = run_grouping_and_ranking(
        batch=batch,
        preset_key="balanced",
        threshold_override=0.70,
        linkage_override=linkage_method,
        quality_weights=quality_weights,
    )

    from dataclasses import replace

    rows: List[Dict[str, object]] = []
    for th in thresholds:
        th_f = float(th)
        sim_groups, uniq_groups = cluster_and_rank_photos(
            ordered_ids=base_res.ordered_ids,
            similarity_matrix=base_res.similarity_matrix,
            records=base_res.records,
            qualities=base_res.qualities,
            similarity_threshold=th_f,
            linkage_method=linkage_method,
        )
        res = replace(
            base_res,
            similar_groups=sim_groups,
            unique_groups=uniq_groups,
            similarity_threshold=th_f,
            linkage_method=linkage_method,
        )
        cm = evaluate_clustering(res, gt_group_by_id)
        rows.append(
            {
                "threshold": round(th_f, 3),
                "linkage": linkage_method,
                "pred_similar_groups": len(res.similar_groups),
                "pred_unique": len(res.unique_groups),
                "pairwise_precision": round(cm.pairwise_precision, 4),
                "pairwise_recall": round(cm.pairwise_recall, 4),
                "pairwise_f1": round(cm.pairwise_f1, 4),
                "bcubed_precision": round(cm.bcubed_precision, 4),
                "bcubed_recall": round(cm.bcubed_recall, 4),
                "bcubed_f1": round(cm.bcubed_f1, 4),
                "exact_group_rate": round(cm.exact_group_rate, 4),
            }
        )
    return pd.DataFrame(rows)
