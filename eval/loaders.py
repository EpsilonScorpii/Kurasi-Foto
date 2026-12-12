"""Modular 3-layer benchmark loaders (INRIA Copydays, TID2013, Custom Burst) + Smoke Sample."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.config import SUPPORTED_EXTENSIONS, QualityWeights
from core.io_utils import build_image_record_from_path, decode_image_bytes
from core.models import ImageFeatures, ImageRecord, QualityBreakdown, SkippedFile
from core.pipeline import ExtractedBatch
from core.quality import evaluate_image_quality
from core.similarity import extract_image_features


@dataclass
class LabeledBenchmarkItem:
    """Single image entry with ground-truth clustering & quality metadata."""

    path: Path
    display_name: str
    gt_group: str
    is_gt_best: bool = False
    category: str = ""
    mos: Optional[float] = None


@dataclass
class LabeledDataset:
    """Collection of labeled benchmark items ready to extract into an ExtractedBatch."""

    name: str
    items: List[LabeledBenchmarkItem]


# TID2013 official distortion names (codes 01-24)
TID2013_DISTORTION_NAMES: Dict[int, str] = {
    1: "Additive Gaussian noise",
    2: "Additive noise in color components",
    3: "Spatially correlated noise",
    4: "Masked noise",
    5: "High frequency noise",
    6: "Impulse noise",
    7: "Quantization noise",
    8: "Gaussian blur",
    9: "Image denoising",
    10: "JPEG compression",
    11: "JPEG2000 compression",
    12: "JPEG transmission errors",
    13: "JPEG2000 transmission errors",
    14: "Non eccentricity pattern noise",
    15: "Local block-wise distortions",
    16: "Mean shift (exposure shift)",
    17: "Contrast change",
    18: "Change of color saturation",
    19: "Multiplicative Gaussian noise",
    20: "Comfort noise",
    21: "Lossy compression of noisy images",
    22: "Image color quantization with dither",
    23: "Chromatic aberrations",
    24: "Sparse sampling and reconstruction",
}

# Core camera/compression distortions matching our 5 classical NR-IQA pillars
TID2013_CORE_DISTORTIONS: Tuple[int, ...] = (1, 5, 8, 10, 11, 16, 17, 19)


def extract_labeled_dataset(
    dataset: LabeledDataset,
    weights: Optional[QualityWeights] = None,
) -> Tuple[ExtractedBatch, Dict[str, str], Dict[str, set[str]], Dict[str, LabeledBenchmarkItem]]:
    """Convert a LabeledDataset into an ExtractedBatch plus aligned ground-truth maps."""
    import time

    t0 = time.perf_counter()
    ordered_ids: List[str] = []
    records: Dict[str, ImageRecord] = {}
    features: Dict[str, ImageFeatures] = {}
    base_qualities: Dict[str, QualityBreakdown] = {}
    skipped: List[SkippedFile] = []

    gt_group_by_id: Dict[str, str] = {}
    gt_best_ids_by_group: Dict[str, set[str]] = {}
    item_by_id: Dict[str, LabeledBenchmarkItem] = {}
    eff_weights = weights if weights is not None else QualityWeights()

    for idx, item in enumerate(dataset.items, start=1):
        iid = f"img_{idx:04d}"
        try:
            rec, bgr = build_image_record_from_path(iid, item.display_name, item.path)
            feat = extract_image_features(rec, bgr)
            qual = evaluate_image_quality(iid, bgr, eff_weights)
        except Exception as exc:
            skipped.append(SkippedFile(filename=item.display_name, reason=str(exc)))
            continue

        ordered_ids.append(iid)
        records[iid] = rec
        features[iid] = feat
        base_qualities[iid] = qual
        gt_group_by_id[iid] = item.gt_group
        item_by_id[iid] = item
        if item.is_gt_best:
            gt_best_ids_by_group.setdefault(item.gt_group, set()).add(iid)

    batch = ExtractedBatch(
        ordered_ids=ordered_ids,
        records=records,
        features=features,
        base_qualities=base_qualities,
        skipped_files=skipped,
        extraction_seconds=time.perf_counter() - t0,
    )
    return batch, gt_group_by_id, gt_best_ids_by_group, item_by_id


# ---------------------------------------------------------------------------
# Benchmark 1: INRIA Copydays Loader
# ---------------------------------------------------------------------------


def _parse_copydays_group_id(path: Path) -> Optional[str]:
    """Extract 4-digit base group ID from Copydays filenames like '200000.jpg' or '200001_q30.jpg'."""
    m = re.match(r"^(\d{4})\d{2}", path.stem)
    if m:
        return m.group(1)
    # Fallback for Hugging Face / custom prefixed filenames containing 6-digit Copydays ID
    m2 = re.search(r"(\d{4})\d{2}", path.stem)
    if m2:
        return m2.group(1)
    return None


def _extract_crop_percent(path: Path) -> Optional[int]:
    """Detect crop percentage from folder or filename (e.g. 'c20', 'crop20', '200020.jpg')."""
    text = f"{path.parent.name}/{path.stem}".lower()
    m = re.search(r"(?:crop|c)[_-]?(\d{1,2})\b", text)
    if m:
        return int(m.group(1))
    # Official INRIA crop suffix convention: 200010.jpg = 10% crop, 200020.jpg = 20%, ..., 200080.jpg = 80%
    m2 = re.match(r"^\d{4}(\d{2})$", path.stem)
    if m2:
        val = int(m2.group(1))
        if val in (10, 15, 20, 30, 40, 50, 60, 70, 80):
            return val
    return None


def _find_subdir_ci(root: Path, candidates: Sequence[str]) -> Optional[Path]:
    if not root.exists():
        return None
    lower_map = {p.name.lower(): p for p in root.iterdir() if p.is_dir()}
    for c in candidates:
        if c.lower() in lower_map:
            return lower_map[c.lower()]
    return None


def load_copydays_benchmark(
    root_dir: str | Path,
    max_groups: Optional[int] = 25,
    include_jpegqual: bool = True,
    include_mild_crop: bool = True,
    max_crop_pct: int = 30,
    max_variants_per_group: Optional[int] = 6,
) -> Optional[LabeledDataset]:
    """Load INRIA Copydays subset (original + jpegqual + mild crop <=30%).

    Supports both official INRIA subfolders (`original/`, `jpegqual/`, `crop/`)
    and Hugging Face mirror naming (`copydays_original/`, `copydays_jpegqual/`, etc.).
    Returns None if the directory does not contain valid Copydays images.
    """
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        return None

    orig_dir = _find_subdir_ci(root, ["original", "copydays_original", "originals"])
    jpeg_dir = _find_subdir_ci(root, ["jpegqual", "copydays_jpegqual", "jpeg"])
    crop_dir = _find_subdir_ci(root, ["crop", "copydays_crop", "crops"])

    if orig_dir is None:
        return None

    orig_files = sorted(
        [p for p in orig_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS],
        key=lambda p: p.name.lower(),
    )
    if not orig_files:
        return None

    # Map group_id -> original file
    orig_by_group: Dict[str, Path] = {}
    for p in orig_files:
        gid = _parse_copydays_group_id(p) or p.stem
        orig_by_group.setdefault(gid, p)

    selected_groups = sorted(orig_by_group.keys())
    if max_groups is not None:
        selected_groups = selected_groups[:max_groups]
    selected_set = set(selected_groups)

    # Index jpegqual & mild crop variants per group
    variants_by_group: Dict[str, List[Tuple[str, Path]]] = {g: [] for g in selected_groups}

    if include_jpegqual and jpeg_dir is not None:
        for p in sorted(jpeg_dir.rglob("*"), key=lambda x: str(x).lower()):
            if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            gid = _parse_copydays_group_id(p)
            if gid in selected_set:
                variants_by_group[gid].append(("jpegqual", p))

    if include_mild_crop and crop_dir is not None:
        for p in sorted(crop_dir.rglob("*"), key=lambda x: str(x).lower()):
            if not p.is_file() or p.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            gid = _parse_copydays_group_id(p)
            if gid not in selected_set:
                continue
            pct = _extract_crop_percent(p)
            if pct is not None and pct > max_crop_pct:
                continue
            variants_by_group[gid].append(("crop", p))

    items: List[LabeledBenchmarkItem] = []
    for gid in selected_groups:
        orig_p = orig_by_group[gid]
        items.append(
            LabeledBenchmarkItem(
                path=orig_p,
                display_name=f"original/{orig_p.name}",
                gt_group=f"copydays_{gid}",
                is_gt_best=True,
                category="original",
            )
        )
        variants = variants_by_group[gid]
        if max_variants_per_group is not None and len(variants) > max_variants_per_group:
            # Evenly subsample across distortion severities
            idxs = np.linspace(0, len(variants) - 1, max_variants_per_group, dtype=int)
            variants = [variants[i] for i in idxs]

        for cat, vp in variants:
            rel = vp.relative_to(root)
            items.append(
                LabeledBenchmarkItem(
                    path=vp,
                    display_name=str(rel).replace("\\", "/"),
                    gt_group=f"copydays_{gid}",
                    is_gt_best=False,
                    category=cat,
                )
            )

    return LabeledDataset(name="INRIA Copydays", items=items)


# ---------------------------------------------------------------------------
# Benchmark 2: TID2013 Loader (NR-IQA vs Human MOS)
# ---------------------------------------------------------------------------


def load_tid2013_records(
    root_dir: str | Path,
    distortion_codes: Optional[Sequence[int]] = TID2013_CORE_DISTORTIONS,
    max_references: Optional[int] = 15,
) -> Optional[List[Dict[str, object]]]:
    """Parse TID2013 `mos_with_names.txt` and locate distorted & reference images.

    Returns a list of dicts with keys:
        ['scene_id', 'distortion_code', 'distortion_name', 'level', 'mos', 'path', 'filename']
    or None if TID2013 files are not present in `root_dir`.
    """
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        return None

    mos_file = root / "mos_with_names.txt"
    if not mos_file.is_file():
        matches = list(root.rglob("mos_with_names.txt"))
        if not matches:
            return None
        mos_file = matches[0]
        root = mos_file.parent

    dist_dir = _find_subdir_ci(root, ["distorted_images", "distorted"])
    if dist_dir is None:
        return None

    # Build case-insensitive filename index (TID2013 uses mixed upper/lower .bmp/.BMP)
    file_index: Dict[str, Path] = {
        p.name.lower(): p
        for p in dist_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    }
    if not file_index:
        return None

    allowed_codes = set(distortion_codes) if distortion_codes is not None else None
    parsed: List[Dict[str, object]] = []
    seen_scenes: List[str] = []

    for line in mos_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        try:
            mos_val = float(parts[0])
        except ValueError:
            continue
        fname = parts[1].strip()
        m = re.match(r"^[iI](\d{2})_(\d{2})_(\d+)$", Path(fname).stem)
        if not m:
            continue
        scene_id = f"I{m.group(1)}"
        dist_code = int(m.group(2))
        level = int(m.group(3))

        if allowed_codes is not None and dist_code not in allowed_codes:
            continue
        img_path = file_index.get(fname.lower())
        if img_path is None:
            continue

        if scene_id not in seen_scenes:
            if max_references is not None and len(seen_scenes) >= max_references:
                continue
            seen_scenes.append(scene_id)

        parsed.append(
            {
                "scene_id": scene_id,
                "distortion_code": dist_code,
                "distortion_name": TID2013_DISTORTION_NAMES.get(dist_code, f"Distortion {dist_code:02d}"),
                "level": level,
                "mos": mos_val,
                "path": img_path,
                "filename": img_path.name,
            }
        )

    return parsed if parsed else None


# ---------------------------------------------------------------------------
# Benchmark 3: Custom Real-World Burst Folder Loader
# ---------------------------------------------------------------------------


def load_custom_burst_benchmark(root_dir: str | Path) -> Optional[LabeledDataset]:
    """Load real-world burst photos organized as one subfolder per similar group.

    Structure:
        datasets/custom_burst/
            grup_01/  (2+ similar photos)
            grup_02/  (2+ similar photos)
            _unique/  (optional singleton photos with no duplicates)
            best_labels.csv  (optional columns: group_name,best_filename)
    """
    root = Path(root_dir)
    if not root.exists() or not root.is_dir():
        return None

    # Optional manual ground-truth best filename per group
    best_by_group: Dict[str, set[str]] = {}
    labels_csv = root / "best_labels.csv"
    if labels_csv.is_file():
        with labels_csv.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                g = (row.get("group_name") or "").strip()
                fn = (row.get("best_filename") or "").strip().lower()
                if g and fn:
                    best_by_group.setdefault(g, set()).add(fn)

    items: List[LabeledBenchmarkItem] = []
    unique_idx = 0

    for sub in sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name.lower()):
        imgs = sorted(
            [p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS],
            key=lambda p: p.name.lower(),
        )
        if not imgs:
            continue

        is_unique_folder = sub.name.lower() in ("_unique", "unique", "singletons")
        for img_p in imgs:
            if is_unique_folder:
                unique_idx += 1
                items.append(
                    LabeledBenchmarkItem(
                        path=img_p,
                        display_name=f"{sub.name}/{img_p.name}",
                        gt_group=f"unique_{unique_idx:03d}",
                        is_gt_best=True,
                        category="unique",
                    )
                )
            else:
                gt_best_names = best_by_group.get(sub.name, set())
                items.append(
                    LabeledBenchmarkItem(
                        path=img_p,
                        display_name=f"{sub.name}/{img_p.name}",
                        gt_group=sub.name,
                        is_gt_best=(img_p.name.lower() in gt_best_names),
                        category="burst",
                    )
                )

    return LabeledDataset(name="Custom Burst (Real Photos)", items=items) if items else None


# ---------------------------------------------------------------------------
# Built-in Reproducible Smoke Benchmark (Runs Immediately Out-of-the-Box)
# ---------------------------------------------------------------------------


def _make_fallback_scene(seed: int, size: Tuple[int, int] = (420, 560)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    c1 = rng.integers(60, 190, size=3).astype(np.float32)
    c2 = rng.integers(60, 190, size=3).astype(np.float32)
    alpha = (0.55 * (yy / h) + 0.45 * (xx / w))[..., None]
    img = np.clip(c1 * (1.0 - alpha) + c2 * alpha, 30, 225).astype(np.uint8)
    for _ in range(32):
        color = tuple(int(v) for v in rng.integers(20, 235, size=3))
        x1, y1 = int(rng.integers(15, w - 70)), int(rng.integers(15, h - 70))
        x2, y2 = min(w - 8, x1 + int(rng.integers(25, 100))), min(h - 8, y1 + int(rng.integers(25, 95)))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), (20, 20, 20), 2)
    for k in range(4):
        cv2.putText(
            img,
            f"PCD-{seed}-{k}",
            (int(rng.integers(25, w - 160)), int(rng.integers(40, h - 30))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
    return img


def build_smoke_benchmark(output_dir: str | Path) -> LabeledDataset:
    """Create a reproducible controlled benchmark from real course photos (or fallback scenes).

    Generates 3 similar groups x 6 realistic variants (original, JPEG q=15, Gaussian blur,
    1D motion blur, noisy sigma=20, shifted/rotated burst) + 2 unique negative control photos.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Prefer real photographic images already in the parent Pengolahan Citra workspace
    course_root = Path(__file__).resolve().parent.parent.parent
    candidate_real = [
        ("baboon", course_root / "Pertemuan 2" / "BaboonRGB.jpg"),
        ("peppers", course_root / "Pertemuan 6" / "peppersRGB.jpg"),
        ("parkir", course_root / "Pertemuan 10" / "garis parkir.jpeg"),
        ("bunga", course_root / "UTS" / "Bunga2.jpeg"),
        ("matahari", course_root / "Pertemuan 9" / "Tugas" / "bunga matahari.jpg"),
    ]

    base_images: List[Tuple[str, np.ndarray]] = []
    for idx, (label, path) in enumerate(candidate_real):
        if path.is_file():
            try:
                bgr, _ = decode_image_bytes(path.read_bytes())
                base_images.append((label, bgr))
                continue
            except Exception:
                pass
        base_images.append((f"scene{idx+1}", _make_fallback_scene(100 + idx * 17)))

    rng = np.random.default_rng(2026)
    items: List[LabeledBenchmarkItem] = []

    # First 3 scenes -> similar groups of 6 variants each
    for label, bgr in base_images[:3]:
        g_dir = out / f"group_{label}"
        g_dir.mkdir(parents=True, exist_ok=True)
        h, w = bgr.shape[:2]

        # 1. Original clean PNG
        p_orig = g_dir / f"{label}_01_original.png"
        cv2.imwrite(str(p_orig), bgr)
        items.append(LabeledBenchmarkItem(p_orig, f"{label}_01_original.png", f"grp_{label}", True, "original"))

        # 2. Heavy JPEG compression (q=15)
        p_jpg = g_dir / f"{label}_02_jpeg15.jpg"
        cv2.imwrite(str(p_jpg), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 15])
        items.append(LabeledBenchmarkItem(p_jpg, f"{label}_02_jpeg15.jpg", f"grp_{label}", False, "jpeg15"))

        # 3. Gaussian blur
        p_blur = g_dir / f"{label}_03_gblur.jpg"
        cv2.imwrite(str(p_blur), cv2.GaussianBlur(bgr, (11, 11), 3.0), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        items.append(LabeledBenchmarkItem(p_blur, f"{label}_03_gblur.jpg", f"grp_{label}", False, "gblur"))

        # 4. 1D Motion blur
        k = np.zeros((15, 15), dtype=np.float32)
        k[7, :] = 1.0 / 15.0
        p_mblur = g_dir / f"{label}_04_mblur.jpg"
        cv2.imwrite(str(p_mblur), cv2.filter2D(bgr, -1, k), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        items.append(LabeledBenchmarkItem(p_mblur, f"{label}_04_mblur.jpg", f"grp_{label}", False, "mblur"))

        # 5. Additive Gaussian noise (sigma=20)
        noisy = np.clip(bgr.astype(np.float32) + rng.normal(0.0, 20.0, bgr.shape), 0, 255).astype(np.uint8)
        p_noisy = g_dir / f"{label}_05_noisy.jpg"
        cv2.imwrite(str(p_noisy), noisy, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        items.append(LabeledBenchmarkItem(p_noisy, f"{label}_05_noisy.jpg", f"grp_{label}", False, "noisy"))

        # 6. Shifted / rotated / cropped burst + slight darkening
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 3.0, 1.03)
        M[0, 2] += 10.0
        M[1, 2] -= 8.0
        warped = cv2.warpAffine(bgr, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        burst = warped[int(h * 0.06) : int(h * 0.94), int(w * 0.06) : int(w * 0.94)]
        burst = np.clip(burst.astype(np.float32) * 0.72, 0, 255).astype(np.uint8)
        p_burst = g_dir / f"{label}_06_burst_shift.jpg"
        cv2.imwrite(str(p_burst), burst, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        items.append(LabeledBenchmarkItem(p_burst, f"{label}_06_burst_shift.jpg", f"grp_{label}", False, "burst_shift"))

    # Last 2 scenes -> unique negative controls
    u_dir = out / "_unique"
    u_dir.mkdir(parents=True, exist_ok=True)
    for idx, (label, bgr) in enumerate(base_images[3:], start=1):
        p_u = u_dir / f"{label}_unique.png"
        cv2.imwrite(str(p_u), bgr)
        items.append(LabeledBenchmarkItem(p_u, f"{label}_unique.png", f"unique_{idx:02d}", True, "unique"))

    return LabeledDataset(name="Smoke Benchmark (Foto Nyata + Degradasi Terkontrol)", items=items)
