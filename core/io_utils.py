"""Image loading, EXIF orientation normalization, hashing, and safe batch ingestion."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import SUPPORTED_EXTENSIONS, THUMBNAIL_MAX_DIM
from .models import ImageRecord, SkippedFile

_EXIF_ORIENTATION_TAG = 274


def compute_sha256(raw_bytes: bytes) -> str:
    """Compute SHA-256 hex digest of raw file bytes for exact-duplicate detection."""
    return hashlib.sha256(raw_bytes).hexdigest()


def resize_max_dim(image: np.ndarray, max_dim: int) -> np.ndarray:
    """Resize image preserving aspect ratio so max(H, W) <= max_dim."""
    h, w = image.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return image
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def decode_image_bytes(raw_bytes: bytes) -> Tuple[np.ndarray, bool]:
    """Decode raw image bytes to BGR numpy array with EXIF auto-orientation.

    Returns:
        Tuple of (bgr_image, exif_oriented_flag).

    Raises:
        ValueError: If bytes cannot be decoded as a valid image.
    """
    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            exif_oriented = False
            try:
                exif = pil_img.getexif()
                if exif and exif.get(_EXIF_ORIENTATION_TAG, 1) not in (1, None):
                    exif_oriented = True
            except Exception:
                exif_oriented = False

            pil_img = ImageOps.exif_transpose(pil_img)
            if pil_img.mode == "RGBA":
                bg = Image.new("RGB", pil_img.size, (255, 255, 255))
                bg.paste(pil_img, mask=pil_img.split()[3])
                rgb = np.array(bg, dtype=np.uint8)
            else:
                rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"File gambar korup atau tidak dapat dibaca: {exc}") from exc

    if rgb.ndim != 3 or rgb.shape[0] < 8 or rgb.shape[1] < 8:
        raise ValueError("Dimensi citra terlalu kecil atau tidak valid (< 8x8 piksel).")

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr, exif_oriented


def load_record_bgr(record: ImageRecord) -> np.ndarray:
    """Reload full-resolution EXIF-oriented BGR array on demand for a record."""
    if record.raw_bytes is not None:
        raw_bytes = record.raw_bytes
    elif record.source_path is not None:
        raw_bytes = Path(record.source_path).read_bytes()
    else:
        raise ValueError(f"ImageRecord {record.id} tidak memiliki source_path maupun raw_bytes.")
    bgr, _ = decode_image_bytes(raw_bytes)
    return bgr


def get_record_raw_bytes(record: ImageRecord) -> bytes:
    """Retrieve original unmodified file bytes for lossless export."""
    if record.raw_bytes is not None:
        return record.raw_bytes
    if record.source_path is not None:
        return Path(record.source_path).read_bytes()
    raise ValueError(f"ImageRecord {record.id} tidak memiliki data asli untuk diekspor.")


def make_thumbnail_rgb(bgr: np.ndarray, max_dim: int = THUMBNAIL_MAX_DIM) -> np.ndarray:
    """Create a lightweight RGB preview thumbnail for UI rendering."""
    resized = resize_max_dim(bgr, max_dim)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def iter_folder_sources(
    folder_path: str | Path, recursive: bool = False
) -> Tuple[List[Tuple[str, Path]], List[SkippedFile]]:
    """Collect supported image file paths from a local folder and log skipped items."""
    root = Path(folder_path)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Folder tidak ditemukan: {folder_path}")

    entries: Iterable[Path] = root.rglob("*") if recursive else root.iterdir()
    valid_sources: List[Tuple[str, Path]] = []
    skipped: List[SkippedFile] = []

    for path in sorted(entries, key=lambda p: str(p).lower()):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        rel_name = str(path.relative_to(root)) if recursive else path.name
        if ext not in SUPPORTED_EXTENSIONS:
            skipped.append(
                SkippedFile(
                    filename=rel_name,
                    reason=f"Format tidak didukung ({ext or 'tanpa ekstensi'}). Didukung: JPG, PNG, WEBP, BMP.",
                )
            )
            continue
        valid_sources.append((rel_name, path))

    return valid_sources, skipped


def build_image_record_from_path(
    image_id: str, display_name: str, file_path: Path
) -> Tuple[ImageRecord, np.ndarray]:
    """Read and validate a local image file, returning ImageRecord + decoded BGR."""
    raw_bytes = file_path.read_bytes()
    bgr, exif_oriented = decode_image_bytes(raw_bytes)
    h, w = bgr.shape[:2]
    record = ImageRecord(
        id=image_id,
        filename=display_name,
        source_path=str(file_path.resolve()),
        raw_bytes=None,  # keep memory low; reload from source_path on demand
        sha256=compute_sha256(raw_bytes),
        file_size_bytes=len(raw_bytes),
        width=w,
        height=h,
        megapixels=(w * h) / 1_000_000.0,
        exif_oriented=exif_oriented,
        format_ext=file_path.suffix.lower(),
        thumbnail_rgb=make_thumbnail_rgb(bgr),
    )
    return record, bgr


def build_image_record_from_bytes(
    image_id: str, filename: str, raw_bytes: bytes
) -> Tuple[ImageRecord, np.ndarray]:
    """Validate uploaded image bytes, returning ImageRecord + decoded BGR."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Format tidak didukung ({ext or 'tanpa ekstensi'}). Didukung: JPG, PNG, WEBP, BMP."
        )
    bgr, exif_oriented = decode_image_bytes(raw_bytes)
    h, w = bgr.shape[:2]
    record = ImageRecord(
        id=image_id,
        filename=filename,
        source_path=None,
        raw_bytes=raw_bytes,  # retain original bytes for lossless ZIP export
        sha256=compute_sha256(raw_bytes),
        file_size_bytes=len(raw_bytes),
        width=w,
        height=h,
        megapixels=(w * h) / 1_000_000.0,
        exif_oriented=exif_oriented,
        format_ext=ext,
        thumbnail_rgb=make_thumbnail_rgb(bgr),
    )
    return record, bgr


def deduplicate_filenames(names: Sequence[str]) -> List[str]:
    """Ensure exported filenames do not collide when multiple inputs share a basename."""
    seen: dict[str, int] = {}
    unique: List[str] = []
    for name in names:
        clean = Path(name).name
        key = clean.lower()
        if key not in seen:
            seen[key] = 1
            unique.append(clean)
        else:
            seen[key] += 1
            stem = Path(clean).stem
            suffix = Path(clean).suffix
            unique.append(f"{stem}_{seen[key]}{suffix}")
    return unique
