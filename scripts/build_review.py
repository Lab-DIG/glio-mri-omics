#!/usr/bin/env python3
"""Build an offline, slice-by-slice expert review bundle for the 15 cases.

The bundle contains display-only 8-bit copies. Raw NIfTI files are never edited.
Run from the repository root: python3 scripts/build_review.py
"""
import csv
import base64
import gzip
import hashlib
import html
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/review"
ORDER = ("t1", "t1ce", "t2", "flair")
WARNINGS = {
    "UTSW-Glioma:BT0001": ["Corrected mask: 0.2334% of tumor voxels fall outside nonzero T1 support."],
    "UTSW-Glioma:BT0007": ["Corrected mask has undocumented label 3; automatic FeTS mask is selected."],
    "UTSW-Glioma:BT0018": ["Selected mask has no enhancing label 4 voxels."],
    "UPENN-GBM:UPENN-GBM-00001_11": ["Corrected mask is listed as available in metadata but absent from local files and checksum summary; automatic mask is selected."],
    "UPENN-GBM:UPENN-GBM-00002_11": ["Corrected mask: 62 of 211,751 tumor voxels fall outside nonzero T1 support."],
    "UCSF-PDGM:UCSF-PDGM-0231": ["Selected mask contains label 2 only (plus background)."],
    "UCSF-PDGM:UCSF-PDGM-0232": ["Selected mask contains label 2 only (plus background)."],
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def config_path(row):
    if row["dataset"] == "UTSW-Glioma":
        stem = row["source_patient_id"].lower()
    else:
        stem = row["exam_id"].split(":", 1)[1].lower()
    return ROOT / "configs" / (stem + "_case.json")


def display_channel(data):
    support = data[data != 0]
    if not len(support):
        raise ValueError("Empty image channel")
    low, high = (float(x) for x in np.percentile(support, (0.5, 99.5)))
    if high <= low:
        raise ValueError("Degenerate display window")
    scaled = np.clip((data - low) * (255.0 / (high - low)), 0, 255)
    out = np.rint(scaled).astype(np.uint8)
    out[data == 0] = 0
    return out, {"window_low": low, "window_high": high}


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    assets = OUT / "assets"
    assets.mkdir(exist_ok=True)
    with (ROOT / "data/manifests/technical_candidates.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    with (ROOT / "data/manifests/files.csv").open(newline="") as f:
        observed = {r["local_path"]: r for r in csv.DictReader(f)}
    if len(rows) != 15:
        raise ValueError("Expected exactly 15 technical candidates")
    manifest = {"schema_version": 1, "channel_order": list(ORDER) + ["segmentation"],
                "array_order": "C; each channel is [X,Y,Z] in RAS+ orientation",
                "display_encoding": "8-bit percentile-windowed MRI preview; exact integer mask labels",
                "raw_data_untouched": True, "cases": []}
    for row in rows:
        cfg = json.loads(config_path(row).read_text())
        paths = cfg["paths"]
        if set(paths) != set(ORDER) | {"segmentation"}:
            raise ValueError("A complete four-sequence and mask case is required")
        case_id = row["dataset"] + ":" + (row["source_patient_id"] if row["dataset"] == "UTSW-Glioma" else row["exam_id"].split(":", 1)[1])
        stem = case_id.lower().replace(":", "-")
        arrays = []
        windows = {}
        selected_files = {}
        reference = None
        for channel in ORDER + ("segmentation",):
            path = ROOT / paths[channel]
            image = nib.as_closest_canonical(nib.load(str(path)))
            data = image.get_fdata(dtype=np.float32)
            if data.shape != (240, 240, 155) or not np.isfinite(data).all():
                raise ValueError("Unexpected shape/nonfinite data: " + str(path))
            if reference is None:
                reference = image.affine
            elif not np.allclose(reference, image.affine, atol=1e-4, rtol=0):
                raise ValueError("Mismatched affine: " + str(path))
            if channel == "segmentation":
                if not np.array_equal(data, np.rint(data)):
                    raise ValueError("Noninteger mask: " + str(path))
                labels = sorted(int(x) for x in np.unique(data))
                if not set(labels) <= {0, 1, 2, 4}:
                    raise ValueError("Unexpected mask labels: " + str(path))
                mask = data.astype(np.uint8)
                arrays.append(mask)
                pos = np.argwhere(mask > 0)
                if not len(pos):
                    raise ValueError("Empty tumor mask: " + str(path))
                center = np.median(pos, axis=0).astype(int).tolist()
                values, counts = np.unique(mask, return_counts=True)
                label_counts = {str(int(k)): int(v) for k, v in zip(values, counts)}
            else:
                preview, window = display_channel(data)
                arrays.append(preview)
                windows[channel] = window
            relpath = str(path.relative_to(ROOT))
            if relpath not in observed or observed[relpath]["sha256"] != sha256(path):
                raise ValueError("Source file hash differs from inventory: " + relpath)
            selected_files[channel] = {"path": relpath, "sha256": observed[relpath]["sha256"]}
        outpath = assets / (stem + ".bin.gz")
        with outpath.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=4, mtime=0) as f:
                for array in arrays:
                    f.write(array.tobytes(order="C"))
        case = {
            "id": case_id, "dataset": row["dataset"], "patient_id": row["patient_id"],
            "exam_id": row["exam_id"], "source_patient_id": row["source_patient_id"],
            "source_exam_id": row["source_exam_id"], "label": row["label_harmonized"],
            "diagnosis_original": row["diagnosis_original"], "grade_original": row["grade_original"],
            "idh_status": row["idh_status"], "baseline": row["baseline_or_followup"],
            "mask_variant": cfg.get("input_variant", row["mask_provenance"]),
            "label_counts": label_counts, "warnings": WARNINGS.get(case_id, []),
            "shape": [240, 240, 155], "center": center, "windows": windows,
            "asset": "assets/" + outpath.name, "asset_bytes": outpath.stat().st_size,
            "asset_sha256": sha256(outpath), "selected_files": selected_files,
        }
        manifest["cases"].append(case)
        print(case_id, f"{outpath.stat().st_size / 1e6:.1f} MB")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    template = (ROOT / "web/review.html").read_text()
    shutil.copyfile(ROOT / "web/review.html", OUT / "index.html")
    before, after = template.split("<!-- REVIEW_BUNDLE_DATA -->", 1)
    offline = OUT / "expert_review_standalone.html"
    with offline.open("w") as f:
        f.write(before)
        f.write('<script id="embeddedManifest" type="application/json">')
        f.write(json.dumps(manifest).replace("</", "<\\/"))
        f.write("</script>\n")
        for case in manifest["cases"]:
            f.write('<script type="application/octet-stream" data-asset="')
            f.write(html.escape(case["asset"], quote=True))
            f.write('">')
            f.write(base64.b64encode((OUT / case["asset"]).read_bytes()).decode("ascii"))
            f.write("</script>\n")
        f.write(after)
    print("Built", len(manifest["cases"]), "review cases at", offline)


if __name__ == "__main__":
    build()
