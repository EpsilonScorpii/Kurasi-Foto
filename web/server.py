"""FastAPI backend serving the darkroom photo-curation web interface."""

from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import matplotlib.pyplot as plt
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.config import QUALITY_PRESETS, SIMILARITY_PRESETS, QualityWeights
from core.exporter import (
    build_summary_csv,
    export_to_local_folder,
    export_to_zip_bytes,
    resolve_selected_records,
)
from core.io_utils import load_record_bgr, resize_max_dim
from core.models import ImageRecord, PairSimilarity, PhotoGroup, PipelineResult, QualityBreakdown
from core.pipeline import (
    ExtractedBatch,
    extract_batch_from_folder,
    extract_batch_from_uploads,
    run_grouping_and_ranking,
)
from core.visualize import (
    compute_sharpness_heatmap_rgb,
    render_dct_phash_figure,
    render_luminance_histogram_figure,
    render_orb_matches_rgb,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


@dataclass
class WorkspaceState:
    """In-memory state for the active local curation session."""

    session_token: int = 0
    batch: Optional[ExtractedBatch] = None
    result: Optional[PipelineResult] = None
    user_overrides: Dict[str, str] = field(default_factory=dict)
    source_folder_hint: Optional[str] = None
    preset_key: str = "balanced"
    threshold: float = SIMILARITY_PRESETS["balanced"].threshold
    linkage_method: str = SIMILARITY_PRESETS["balanced"].linkage
    weights: QualityWeights = field(default_factory=QualityWeights)


state = WorkspaceState()

app = FastAPI(title="Kurasi Foto — Projek Akhir Pengolahan Citra")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# --- Request Schemas ---


class WeightsPayload(BaseModel):
    sharpness: float = 35.0
    exposure: float = 20.0
    noise: float = 15.0
    contrast: float = 15.0
    resolution_compression: float = 15.0

    def to_model(self) -> QualityWeights:
        return QualityWeights(
            sharpness=max(0.0, self.sharpness),
            exposure=max(0.0, self.exposure),
            noise=max(0.0, self.noise),
            contrast=max(0.0, self.contrast),
            resolution_compression=max(0.0, self.resolution_compression),
        ).normalized()


class FolderAnalyzeRequest(BaseModel):
    folder_path: str
    recursive: bool = False
    preset_key: str = "balanced"
    threshold: Optional[float] = None
    linkage_method: Optional[str] = None
    weights: Optional[WeightsPayload] = None


class ReclusterRequest(BaseModel):
    preset_key: str = "balanced"
    threshold: Optional[float] = None
    linkage_method: Optional[str] = None
    weights: Optional[WeightsPayload] = None


class OverrideRequest(BaseModel):
    group_id: str
    image_id: Optional[str] = None  # None resets to system recommendation


class LocalExportRequest(BaseModel):
    output_dir: str
    include_unique: bool = True


# --- Serialization Helpers ---


def _serialize_record(rec: ImageRecord, q: QualityBreakdown, token: int) -> Dict[str, Any]:
    return {
        "id": rec.id,
        "filename": rec.filename,
        "width": rec.width,
        "height": rec.height,
        "megapixels": round(rec.megapixels, 2),
        "file_size_bytes": rec.file_size_bytes,
        "exif_oriented": rec.exif_oriented,
        "format_ext": rec.format_ext,
        "thumb_url": f"/api/image/{rec.id}/thumb?v={token}",
        "full_url": f"/api/image/{rec.id}/full?v={token}",
        "scores": {
            "total": round(q.total_score, 1),
            "sharpness": round(q.sharpness_score, 1),
            "exposure": round(q.exposure_score, 1),
            "noise": round(q.noise_score, 1),
            "contrast": round(q.contrast_score, 1),
            "resolution_compression": round(q.resolution_compression_score, 1),
        },
        "raw": {
            "tenengrad_top30": round(q.raw_tenengrad_top30, 1),
            "laplacian_top30": round(q.raw_laplacian_top30, 1),
            "sharpness_noise_penalty": round(q.raw_sharpness_noise_penalty, 3),
            "mean_luminance": round(q.raw_mean_luminance, 1),
            "dark_clip_pct": round(q.raw_dark_clip_ratio * 100.0, 2),
            "bright_clip_pct": round(q.raw_bright_clip_ratio * 100.0, 2),
            "noise_sigma": round(q.raw_noise_sigma, 2),
            "rms_contrast": round(q.raw_rms_contrast, 1),
            "dynamic_range": round(q.raw_dynamic_range, 0),
            "entropy": round(q.raw_entropy, 2),
            "blockiness": round(q.raw_blockiness, 3),
        },
    }


def _serialize_group(grp: PhotoGroup, result: PipelineResult) -> Dict[str, Any]:
    active_id = state.user_overrides.get(grp.group_id, grp.recommended_best_id)
    if active_id not in grp.image_ids:
        active_id = grp.recommended_best_id
    return {
        "group_id": grp.group_id,
        "is_singleton": grp.is_singleton,
        "image_ids": grp.image_ids,
        "recommended_best_id": grp.recommended_best_id,
        "selected_id": active_id,
        "is_overridden": (not grp.is_singleton) and (active_id != grp.recommended_best_id),
        "tie_breaker_used": grp.tie_breaker_used,
        "tie_breaker_reason": grp.tie_breaker_reason,
        "avg_intra_similarity": round(grp.avg_intra_similarity, 3),
        "min_intra_similarity": round(grp.min_intra_similarity, 3),
    }


def _serialize_workspace() -> Dict[str, Any]:
    if state.result is None:
        return {"loaded": False}

    res = state.result
    redundant_count = 0
    redundant_bytes = 0
    for grp in res.similar_groups:
        chosen = state.user_overrides.get(grp.group_id, grp.recommended_best_id)
        if chosen not in grp.image_ids:
            chosen = grp.recommended_best_id
        for iid in grp.image_ids:
            if iid != chosen:
                redundant_count += 1
                redundant_bytes += res.records[iid].file_size_bytes

    if state.source_folder_hint:
        p = Path(state.source_folder_hint)
        default_export = str(p.parent / f"{p.name}_pilihan")
    else:
        default_export = str(Path("exports") / "pilihan_foto")

    return {
        "loaded": True,
        "session_token": state.session_token,
        "elapsed_seconds": round(res.elapsed_seconds, 2),
        "source_folder_hint": state.source_folder_hint,
        "default_export_dir": default_export,
        "config": {
            "preset_key": state.preset_key,
            "threshold": round(res.similarity_threshold, 3),
            "linkage_method": res.linkage_method,
            "weights": {
                k: round(v * 100.0, 1) for k, v in state.weights.as_dict().items()
            },
        },
        "stats": {
            "total_valid": len(res.ordered_ids),
            "similar_group_count": len(res.similar_groups),
            "photos_in_similar_groups": sum(len(g.image_ids) for g in res.similar_groups),
            "unique_count": len(res.unique_groups),
            "redundant_count": redundant_count,
            "redundant_bytes": redundant_bytes,
            "skipped_count": len(res.skipped_files),
        },
        "skipped_files": [
            {"filename": sf.filename, "reason": sf.reason} for sf in res.skipped_files
        ],
        "records": {
            iid: _serialize_record(res.records[iid], res.qualities[iid], state.session_token)
            for iid in res.ordered_ids
        },
        "similar_groups": [_serialize_group(g, res) for g in res.similar_groups],
        "unique_groups": [_serialize_group(g, res) for g in res.unique_groups],
    }


def _lookup_pair(result: PipelineResult, id_a: str, id_b: str) -> Optional[PairSimilarity]:
    if (id_a, id_b) in result.pair_similarities:
        return result.pair_similarities[(id_a, id_b)]
    return result.pair_similarities.get((id_b, id_a))


def _encode_rgb_jpeg(rgb, quality: int = 88) -> bytes:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Gagal mengenkode gambar preview.")
    return buf.tobytes()


def _figure_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115, facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


# --- Routes ---


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/presets")
def get_presets() -> Dict[str, Any]:
    return {
        "similarity": {
            k: {
                "key": v.key,
                "label": v.label,
                "threshold": v.threshold,
                "linkage": v.linkage,
            }
            for k, v in SIMILARITY_PRESETS.items()
        },
        "quality": {
            k: {
                "label": lbl,
                "weights": {wk: round(wv * 100.0, 1) for wk, wv in w.as_dict().items()},
            }
            for k, (lbl, w) in QUALITY_PRESETS.items()
        },
    }


@app.get("/api/state")
def get_workspace_state() -> Dict[str, Any]:
    return _serialize_workspace()


@app.post("/api/reset")
def reset_workspace() -> Dict[str, Any]:
    state.batch = None
    state.result = None
    state.user_overrides = {}
    state.source_folder_hint = None
    return {"loaded": False}


@app.post("/api/analyze/upload")
async def analyze_uploads(
    files: List[UploadFile] = File(...),
    preset_key: str = Form("balanced"),
    threshold: Optional[float] = Form(None),
    linkage_method: Optional[str] = Form(None),
    weights_json: Optional[str] = Form(None),
) -> Dict[str, Any]:
    if not files:
        raise HTTPException(status_code=400, detail="Pilih minimal satu file foto.")

    payload = []
    for f in files:
        raw = await f.read()
        payload.append((f.filename or "foto.jpg", raw))

    weights = QualityWeights()
    if weights_json:
        try:
            weights = WeightsPayload(**json.loads(weights_json)).to_model()
        except Exception:
            weights = QualityWeights()

    batch = extract_batch_from_uploads(payload)
    if not batch.ordered_ids:
        raise HTTPException(
            status_code=400,
            detail="Tidak ada file foto valid yang bisa dibaca. Pastikan format JPG, PNG, WEBP, atau BMP.",
        )

    preset = SIMILARITY_PRESETS.get(preset_key, SIMILARITY_PRESETS["balanced"])
    eff_thresh = float(threshold) if threshold is not None else preset.threshold
    eff_link = linkage_method if linkage_method in ("average", "complete") else preset.linkage

    result = run_grouping_and_ranking(
        batch=batch,
        preset_key=preset_key,
        threshold_override=eff_thresh,
        linkage_override=eff_link,
        quality_weights=weights,
    )

    state.session_token = time.time_ns()
    state.batch = batch
    state.result = result
    state.user_overrides = {}
    state.source_folder_hint = None
    state.preset_key = preset_key
    state.threshold = eff_thresh
    state.linkage_method = eff_link
    state.weights = weights
    return _serialize_workspace()


@app.post("/api/analyze/folder")
def analyze_folder(req: FolderAnalyzeRequest) -> Dict[str, Any]:
    folder = Path(req.folder_path.strip())
    if not folder.exists() or not folder.is_dir():
        raise HTTPException(
            status_code=404,
            detail=f"Folder tidak ditemukan: {req.folder_path}",
        )

    batch = extract_batch_from_folder(folder, recursive=req.recursive)
    if not batch.ordered_ids:
        raise HTTPException(
            status_code=400,
            detail="Tidak ditemukan file gambar valid (JPG, PNG, WEBP, BMP) di folder tersebut.",
        )

    weights = req.weights.to_model() if req.weights is not None else QualityWeights()
    preset = SIMILARITY_PRESETS.get(req.preset_key, SIMILARITY_PRESETS["balanced"])
    eff_thresh = float(req.threshold) if req.threshold is not None else preset.threshold
    eff_link = (
        req.linkage_method
        if req.linkage_method in ("average", "complete")
        else preset.linkage
    )

    result = run_grouping_and_ranking(
        batch=batch,
        preset_key=req.preset_key,
        threshold_override=eff_thresh,
        linkage_override=eff_link,
        quality_weights=weights,
    )

    state.session_token = time.time_ns()
    state.batch = batch
    state.result = result
    state.user_overrides = {}
    state.source_folder_hint = str(folder.resolve())
    state.preset_key = req.preset_key
    state.threshold = eff_thresh
    state.linkage_method = eff_link
    state.weights = weights
    return _serialize_workspace()


@app.post("/api/recluster")
def recluster_workspace(req: ReclusterRequest) -> Dict[str, Any]:
    if state.batch is None:
        raise HTTPException(status_code=400, detail="Belum ada foto yang dimuat.")

    prev_cluster_sig = (round(state.threshold, 4), state.linkage_method)
    preset = SIMILARITY_PRESETS.get(req.preset_key, SIMILARITY_PRESETS["balanced"])
    eff_thresh = float(req.threshold) if req.threshold is not None else preset.threshold
    eff_link = (
        req.linkage_method
        if req.linkage_method in ("average", "complete")
        else preset.linkage
    )
    weights = req.weights.to_model() if req.weights is not None else state.weights

    result = run_grouping_and_ranking(
        batch=state.batch,
        preset_key=req.preset_key,
        threshold_override=eff_thresh,
        linkage_override=eff_link,
        quality_weights=weights,
    )

    state.result = result
    state.preset_key = req.preset_key
    state.threshold = eff_thresh
    state.linkage_method = eff_link
    state.weights = weights

    if prev_cluster_sig != (round(eff_thresh, 4), eff_link):
        state.user_overrides = {}

    return _serialize_workspace()


@app.post("/api/override")
def set_group_override(req: OverrideRequest) -> Dict[str, Any]:
    if state.result is None:
        raise HTTPException(status_code=400, detail="Belum ada foto yang dimuat.")

    target = next((g for g in state.result.similar_groups if g.group_id == req.group_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail=f"Grup {req.group_id} tidak ditemukan.")

    if req.image_id is None or req.image_id == target.recommended_best_id:
        state.user_overrides.pop(req.group_id, None)
    else:
        if req.image_id not in target.image_ids:
            raise HTTPException(status_code=400, detail="Foto bukan anggota grup tersebut.")
        state.user_overrides[req.group_id] = req.image_id

    return _serialize_workspace()


@app.get("/api/image/{image_id}/thumb")
def get_thumbnail(image_id: str) -> Response:
    if state.result is None or image_id not in state.result.records:
        raise HTTPException(status_code=404, detail="Foto tidak ditemukan.")
    rec = state.result.records[image_id]
    if rec.thumbnail_rgb is None:
        bgr = resize_max_dim(load_record_bgr(rec), 480)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        data = buf.tobytes() if ok else b""
    else:
        data = _encode_rgb_jpeg(rec.thumbnail_rgb, quality=86)
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})


@app.get("/api/image/{image_id}/full")
def get_full_preview(image_id: str) -> Response:
    if state.result is None or image_id not in state.result.records:
        raise HTTPException(status_code=404, detail="Foto tidak ditemukan.")
    rec = state.result.records[image_id]
    bgr = resize_max_dim(load_record_bgr(rec), 1600)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise HTTPException(status_code=500, detail="Gagal memuat foto penuh.")
    return Response(
        content=buf.tobytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/api/inspect/pair")
def inspect_pair(id_a: str = Query(...), id_b: str = Query(...)) -> Dict[str, Any]:
    if state.result is None:
        raise HTTPException(status_code=400, detail="Belum ada foto yang dimuat.")
    res = state.result
    if id_a not in res.records or id_b not in res.records:
        raise HTTPException(status_code=404, detail="Foto tidak ditemukan.")

    pair = _lookup_pair(res, id_a, id_b)
    pair_data = None
    if pair is not None:
        pair_data = {
            "final_similarity": round(pair.final_similarity, 3),
            "phash_sim": round(pair.phash_sim, 3),
            "hsv_sim": round(pair.hsv_sim, 3),
            "ssim_sim": round(pair.ssim_sim, 3),
            "orb_good_matches": pair.orb_good_matches,
            "orb_inliers": pair.orb_inliers,
            "orb_score": round(pair.orb_score, 3),
            "is_exact_duplicate": pair.is_exact_duplicate,
            "match_reason": pair.match_reason,
        }

    return {
        "a": _serialize_record(res.records[id_a], res.qualities[id_a], state.session_token),
        "b": _serialize_record(res.records[id_b], res.qualities[id_b], state.session_token),
        "pair": pair_data,
    }


@app.get("/api/inspect/heatmap/{image_id}")
def inspect_heatmap(image_id: str) -> Response:
    if state.result is None or image_id not in state.result.records:
        raise HTTPException(status_code=404, detail="Foto tidak ditemukan.")
    bgr = load_record_bgr(state.result.records[image_id])
    heat_rgb = compute_sharpness_heatmap_rgb(bgr, grid_size=6, max_dim=720)
    data = _encode_rgb_jpeg(heat_rgb, quality=90)
    return Response(content=data, media_type="image/jpeg")


@app.get("/api/inspect/histogram/{image_id}")
def inspect_histogram(image_id: str) -> Response:
    if state.result is None or image_id not in state.result.records:
        raise HTTPException(status_code=404, detail="Foto tidak ditemukan.")
    rec = state.result.records[image_id]
    q = state.result.qualities[image_id]
    bgr = load_record_bgr(rec)
    fig = render_luminance_histogram_figure(bgr, q, title=rec.filename, dark_mode=True)
    return Response(content=_figure_to_png_bytes(fig), media_type="image/png")


@app.get("/api/inspect/orb")
def inspect_orb(id_a: str = Query(...), id_b: str = Query(...)) -> Response:
    if state.result is None or id_a not in state.result.records or id_b not in state.result.records:
        raise HTTPException(status_code=404, detail="Foto tidak ditemukan.")
    bgr_a = load_record_bgr(state.result.records[id_a])
    bgr_b = load_record_bgr(state.result.records[id_b])
    vis_rgb, n_good, n_inliers = render_orb_matches_rgb(bgr_a, bgr_b)
    data = _encode_rgb_jpeg(vis_rgb, quality=90)
    return Response(
        content=data,
        media_type="image/jpeg",
        headers={
            "X-ORB-Good-Matches": str(n_good),
            "X-ORB-Inliers": str(n_inliers),
        },
    )


@app.get("/api/inspect/dct/{image_id}")
def inspect_dct(image_id: str) -> Response:
    if state.result is None or image_id not in state.result.records:
        raise HTTPException(status_code=404, detail="Foto tidak ditemukan.")
    rec = state.result.records[image_id]
    bgr = load_record_bgr(rec)
    fig = render_dct_phash_figure(bgr, title=rec.filename, dark_mode=True)
    return Response(content=_figure_to_png_bytes(fig), media_type="image/png")


@app.get("/api/export/zip")
def export_zip(include_unique: bool = Query(True)) -> Response:
    if state.result is None:
        raise HTTPException(status_code=400, detail="Belum ada foto yang dimuat.")
    zip_bytes, _ = export_to_zip_bytes(
        state.result, user_overrides=state.user_overrides, include_unique=include_unique
    )
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="pilihan_foto.zip"'},
    )


@app.get("/api/export/csv")
def export_csv(include_unique: bool = Query(True)) -> Response:
    if state.result is None:
        raise HTTPException(status_code=400, detail="Belum ada foto yang dimuat.")
    csv_text = build_summary_csv(
        state.result, user_overrides=state.user_overrides, include_unique=include_unique
    )
    return Response(
        content=csv_text.encode("utf-8-sig"),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="summary_report.csv"'},
    )


@app.post("/api/export/folder")
def export_folder(req: LocalExportRequest) -> Dict[str, Any]:
    if state.result is None:
        raise HTTPException(status_code=400, detail="Belum ada foto yang dimuat.")
    out_dir = req.output_dir.strip()
    if not out_dir:
        raise HTTPException(status_code=400, detail="Isi path folder tujuan terlebih dahulu.")
    selected, _, _ = resolve_selected_records(
        state.result, user_overrides=state.user_overrides, include_unique=req.include_unique
    )
    if not selected:
        raise HTTPException(status_code=400, detail="Tidak ada foto yang dipilih untuk disimpan.")

    summary = export_to_local_folder(
        output_dir=out_dir,
        result=state.result,
        user_overrides=state.user_overrides,
        include_unique=req.include_unique,
    )
    return {
        "exported_count": summary.exported_count,
        "similar_winners_count": summary.similar_winners_count,
        "unique_included_count": summary.unique_included_count,
        "output_location": summary.output_location,
        "report_filename": summary.report_filename,
    }
