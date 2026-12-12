"""Non-destructive lossless exporter (ZIP & local folder copy) + CSV summary report."""

from __future__ import annotations

import csv
import io
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .io_utils import deduplicate_filenames, get_record_raw_bytes
from .models import ImageRecord, PipelineResult


@dataclass
class ExportSummary:
    """Result metadata returned after exporting selected photos."""

    exported_count: int
    similar_winners_count: int
    unique_included_count: int
    output_location: str
    report_filename: str = "summary_report.csv"


def resolve_selected_records(
    result: PipelineResult,
    user_overrides: Optional[Dict[str, str]] = None,
    include_unique: bool = True,
) -> Tuple[List[Tuple[str, str, ImageRecord]], int, int]:
    """Determine final winning ImageRecord per group respecting user overrides.

    Returns:
        (selected_entries, similar_winners_count, unique_included_count)
        where each entry is (group_id, selection_source, ImageRecord).
    """
    overrides = user_overrides or {}
    selected: List[Tuple[str, str, ImageRecord]] = []
    similar_count = 0
    unique_count = 0

    for grp in result.similar_groups:
        chosen_id = overrides.get(grp.group_id, grp.recommended_best_id)
        if chosen_id not in grp.image_ids:
            chosen_id = grp.recommended_best_id
        source_lbl = (
            "User Override" if chosen_id != grp.recommended_best_id else "Rekomendasi Sistem"
        )
        selected.append((grp.group_id, source_lbl, result.records[chosen_id]))
        similar_count += 1

    if include_unique:
        for grp in result.unique_groups:
            chosen_id = grp.recommended_best_id
            selected.append((grp.group_id, "Foto Unik", result.records[chosen_id]))
            unique_count += 1

    return selected, similar_count, unique_count


def build_summary_csv(
    result: PipelineResult,
    user_overrides: Optional[Dict[str, str]] = None,
    include_unique: bool = True,
) -> str:
    """Generate a UTF-8 CSV report covering all groups, scores, and final selections."""
    overrides = user_overrides or {}
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "group_id",
            "group_type",
            "group_size",
            "avg_intra_similarity",
            "rank_in_group",
            "image_id",
            "filename",
            "is_system_best",
            "is_final_selected",
            "selection_status",
            "tie_breaker_reason",
            "total_score",
            "sharpness_score",
            "exposure_score",
            "noise_score",
            "contrast_score",
            "resolution_compression_score",
            "width",
            "height",
            "megapixels",
            "file_size_kb",
            "raw_noise_sigma",
            "raw_blockiness_ratio",
            "raw_mean_luminance",
            "exif_oriented",
            "sha256",
        ]
    )

    all_groups = list(result.similar_groups) + list(result.unique_groups)
    for grp in all_groups:
        if grp.is_singleton:
            final_id = grp.recommended_best_id if include_unique else None
        else:
            final_id = overrides.get(grp.group_id, grp.recommended_best_id)
            if final_id not in grp.image_ids:
                final_id = grp.recommended_best_id

        for rank_idx, iid in enumerate(grp.image_ids, start=1):
            rec = result.records[iid]
            q = result.qualities[iid]
            is_sys = iid == grp.recommended_best_id
            is_final = iid == final_id
            if grp.is_singleton:
                status = "Dipilih (Foto Unik)" if is_final else "Dikecualikan (Foto Unik)"
            elif is_final and not is_sys:
                status = "Dipilih (User Override)"
            elif is_final and is_sys:
                status = "Dipilih (Rekomendasi Sistem)"
            else:
                status = "Tidak Dipilih (Duplikat/Mirip)"

            writer.writerow(
                [
                    grp.group_id,
                    "Unik" if grp.is_singleton else "Mirip",
                    len(grp.image_ids),
                    f"{grp.avg_intra_similarity:.4f}",
                    rank_idx,
                    iid,
                    rec.filename,
                    "YES" if is_sys else "NO",
                    "YES" if is_final else "NO",
                    status,
                    grp.tie_breaker_reason if is_sys else "",
                    f"{q.total_score:.2f}",
                    f"{q.sharpness_score:.2f}",
                    f"{q.exposure_score:.2f}",
                    f"{q.noise_score:.2f}",
                    f"{q.contrast_score:.2f}",
                    f"{q.resolution_compression_score:.2f}",
                    rec.width,
                    rec.height,
                    f"{rec.megapixels:.3f}",
                    f"{rec.file_size_bytes / 1024.0:.2f}",
                    f"{q.raw_noise_sigma:.3f}",
                    f"{q.raw_blockiness:.4f}",
                    f"{q.raw_mean_luminance:.2f}",
                    "YES" if rec.exif_oriented else "NO",
                    rec.sha256,
                ]
            )

    return buf.getvalue()


def export_to_zip_bytes(
    result: PipelineResult,
    user_overrides: Optional[Dict[str, str]] = None,
    include_unique: bool = True,
) -> Tuple[bytes, ExportSummary]:
    """Package selected original photo bytes (zero re-encode) + summary_report.csv into ZIP."""
    selected, sim_cnt, uniq_cnt = resolve_selected_records(
        result, user_overrides=user_overrides, include_unique=include_unique
    )
    export_names = deduplicate_filenames([rec.filename for _, _, rec in selected])

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for (_, _, rec), out_name in zip(selected, export_names):
            raw = get_record_raw_bytes(rec)
            zf.writestr(f"selected_photos/{out_name}", raw)

        csv_text = build_summary_csv(
            result, user_overrides=user_overrides, include_unique=include_unique
        )
        zf.writestr("summary_report.csv", csv_text.encode("utf-8-sig"))

    summary = ExportSummary(
        exported_count=len(selected),
        similar_winners_count=sim_cnt,
        unique_included_count=uniq_cnt,
        output_location="in-memory ZIP",
    )
    return zip_buf.getvalue(), summary


def export_to_local_folder(
    output_dir: str | Path,
    result: PipelineResult,
    user_overrides: Optional[Dict[str, str]] = None,
    include_unique: bool = True,
) -> ExportSummary:
    """Copy original selected photo files without re-encoding into a local output folder."""
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)

    selected, sim_cnt, uniq_cnt = resolve_selected_records(
        result, user_overrides=user_overrides, include_unique=include_unique
    )
    export_names = deduplicate_filenames([rec.filename for _, _, rec in selected])

    for (_, _, rec), out_name in zip(selected, export_names):
        target_path = dest / out_name
        if rec.source_path is not None and Path(rec.source_path).is_file():
            shutil.copy2(rec.source_path, target_path)
        else:
            target_path.write_bytes(get_record_raw_bytes(rec))

    csv_text = build_summary_csv(
        result, user_overrides=user_overrides, include_unique=include_unique
    )
    (dest / "summary_report.csv").write_bytes(csv_text.encode("utf-8-sig"))

    return ExportSummary(
        exported_count=len(selected),
        similar_winners_count=sim_cnt,
        unique_included_count=uniq_cnt,
        output_location=str(dest.resolve()),
    )
