"""End-to-end API & UI integration tests for the FastAPI darkroom web interface."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import cv2
from fastapi.testclient import TestClient

from core.io_utils import compute_sha256
from tests.test_core import _encode_jpeg, _make_rich_scene
from web.server import app


def _prepare_sample_folder(folder: Path) -> dict[str, bytes]:
    folder.mkdir(parents=True, exist_ok=True)
    scene_a = _make_rich_scene(10, size=(360, 480))
    scene_b = _make_rich_scene(88, size=(360, 480))

    raw_clean = cv2.imencode(".png", scene_a)[1].tobytes()
    raw_jpeg = _encode_jpeg(scene_a, quality=15)
    raw_blur = _encode_jpeg(cv2.GaussianBlur(scene_a, (13, 13), 3.5), quality=88)
    raw_unique = cv2.imencode(".png", scene_b)[1].tobytes()

    (folder / "scene_a_clean.png").write_bytes(raw_clean)
    (folder / "scene_a_jpeg15.jpg").write_bytes(raw_jpeg)
    (folder / "scene_a_blur.jpg").write_bytes(raw_blur)
    (folder / "scene_b_unique.png").write_bytes(raw_unique)
    (folder / "broken.jpg").write_bytes(b"corrupted-data")

    return {
        "scene_a_clean.png": raw_clean,
        "scene_a_jpeg15.jpg": raw_jpeg,
        "scene_a_blur.jpg": raw_blur,
        "scene_b_unique.png": raw_unique,
    }


def test_darkroom_web_full_workflow(tmp_path: Path) -> None:
    sample_dir = tmp_path / "album"
    originals = _prepare_sample_folder(sample_dir)

    client = TestClient(app)

    # 1. Static shell loads cleanly
    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "Kurasi Foto" in r_idx.text
    assert "Mode lanjutan" in r_idx.text

    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    # 2. Local folder analysis
    r_folder = client.post(
        "/api/analyze/folder",
        json={"folder_path": str(sample_dir), "recursive": False, "preset_key": "balanced"},
    )
    assert r_folder.status_code == 200
    ws = r_folder.json()
    assert ws["loaded"] is True
    assert ws["stats"]["total_valid"] == 4
    assert ws["stats"]["skipped_count"] == 1
    assert ws["stats"]["similar_group_count"] == 1
    assert ws["stats"]["unique_count"] == 1

    grp = ws["similar_groups"][0]
    best_id = grp["recommended_best_id"]
    other_id = [iid for iid in grp["image_ids"] if iid != best_id][0]
    assert ws["records"][best_id]["filename"] == "scene_a_clean.png"

    # 3. Thumb & full preview images
    assert client.get(f"/api/image/{best_id}/thumb").status_code == 200
    assert client.get(f"/api/image/{best_id}/full").status_code == 200

    # 4. Instant recluster & reweight
    r_recl = client.post(
        "/api/recluster",
        json={
            "preset_key": "balanced",
            "threshold": 0.66,
            "linkage_method": "average",
            "weights": {
                "sharpness": 50,
                "exposure": 15,
                "noise": 15,
                "contrast": 10,
                "resolution_compression": 10,
            },
        },
    )
    assert r_recl.status_code == 200
    assert abs(r_recl.json()["config"]["threshold"] - 0.66) < 1e-6

    # 5. User override & reset
    r_ov = client.post("/api/override", json={"group_id": grp["group_id"], "image_id": other_id})
    assert r_ov.status_code == 200
    assert r_ov.json()["similar_groups"][0]["is_overridden"] is True
    assert r_ov.json()["similar_groups"][0]["selected_id"] == other_id

    r_rst = client.post("/api/override", json={"group_id": grp["group_id"], "image_id": None})
    assert r_rst.status_code == 200
    assert r_rst.json()["similar_groups"][0]["is_overridden"] is False
    assert r_rst.json()["similar_groups"][0]["selected_id"] == best_id

    # 6. Advanced Mode lazy inspection endpoints (pair, heatmap, histogram, ORB, 2D-DCT)
    r_pair = client.get(f"/api/inspect/pair?id_a={best_id}&id_b={other_id}")
    assert r_pair.status_code == 200
    assert r_pair.json()["pair"]["final_similarity"] > 0.65

    assert client.get(f"/api/inspect/heatmap/{best_id}").status_code == 200
    assert client.get(f"/api/inspect/histogram/{best_id}").status_code == 200
    r_orb = client.get(f"/api/inspect/orb?id_a={best_id}&id_b={other_id}")
    assert r_orb.status_code == 200
    assert "X-ORB-Inliers" in r_orb.headers
    assert client.get(f"/api/inspect/dct/{best_id}").status_code == 200

    # 7. Lossless ZIP export (exact SHA-256 verification) & CSV export
    r_zip = client.get("/api/export/zip?include_unique=true")
    assert r_zip.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip.content), "r") as zf:
        names = set(zf.namelist())
        assert "selected_photos/scene_a_clean.png" in names
        assert "selected_photos/scene_b_unique.png" in names
        assert "summary_report.csv" in names
        assert compute_sha256(zf.read("selected_photos/scene_a_clean.png")) == compute_sha256(
            originals["scene_a_clean.png"]
        )

    r_csv = client.get("/api/export/csv?include_unique=true")
    assert r_csv.status_code == 200
    assert "scene_a_clean.png" in r_csv.text

    # 8. Lossless local folder export
    out_dir = tmp_path / "exported_out"
    r_exp = client.post(
        "/api/export/folder",
        json={"output_dir": str(out_dir), "include_unique": True},
    )
    assert r_exp.status_code == 200
    assert r_exp.json()["exported_count"] == 2
    assert (out_dir / "scene_a_clean.png").is_file()
    assert (out_dir / "summary_report.csv").is_file()

    # 9. Multi-file upload endpoint
    r_up = client.post(
        "/api/analyze/upload",
        files=[
            ("files", ("scene_a_clean.png", originals["scene_a_clean.png"], "image/png")),
            ("files", ("scene_a_jpeg15.jpg", originals["scene_a_jpeg15.jpg"], "image/jpeg")),
            ("files", ("scene_b_unique.png", originals["scene_b_unique.png"], "image/png")),
        ],
    )
    assert r_up.status_code == 200
    up_ws = r_up.json()
    assert up_ws["stats"]["similar_group_count"] == 1
    assert up_ws["stats"]["unique_count"] == 1

    # 10. Reset session
    r_reset = client.post("/api/reset")
    assert r_reset.status_code == 200
    assert r_reset.json()["loaded"] is False
