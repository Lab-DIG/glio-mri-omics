#!/usr/bin/env python3
"""Input decision experiment H2 under the 5x5 CV of scripts/mgmt_cv.py (reports/mgmt_training_status.md).

    python scripts/mgmt_cv_inputs.py roi-tcga                       # asymmetry ROI for TCGA-LGG
    python scripts/mgmt_cv_inputs.py crop-cache                     # 96^3 1 mm crops for all labelled patients
    python scripts/mgmt_cv_inputs.py field-cache                    # H2-5: 180x180x116 mm around the same centre -> 64x64x48
    python scripts/mgmt_cv_inputs.py cv --input whole --pool attention -- --run h2_whole128_attn --size 128 128 96 ...
    python scripts/mgmt_cv_inputs.py cv --input crop96 --pool mean -- --run h2_crop96 --size 96 96 96 ...

The cv command runs scripts/mgmt_cv.py unchanged (same patients, folds, seeds,
training loop and metrics) with two substitutions: the input tensor (whole-brain
cache of mgmt_finetune.py, or the crop cache built here) and the pooling (mean of
the layer-4 map, as before, or gated attention over its positions; Ilse et al. 2018).

Crop rule (fixed before any H2 result): centre = centroid of the unsupervised
asymmetry region (scripts/unsupervised_roi.py, rules unchanged); if no region was
found, centre = centroid of the T1ce + FLAIR non-zero support. 96^3 window at the
native 1 mm grid, clamped inside the volume, taken after the same per-channel
normalization as preprocess_pair (RAS canonical; z-score over non-zero voxels; clip
+-5; /5). No tumor mask and no label is read.
"""
import argparse
import csv
import glob
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mgmt_finetune as ft  # noqa: E402
import unsupervised_roi as roi  # noqa: E402

ROOT = ft.ROOT
CROP = 96
CROP_CACHE = ROOT / "outputs/mgmt_dev/cache/t1ce_flair_crop96_roi_v1.npz"
# H2-5 (exploratory, pre-registered 2026-10-31): 0.75 x the 240x240x155 volume around the same centre,
# resized to the encoder's 64x64x48 so the voxel aspect matches its training input.
FIELD, FIELD_SIZE = (180, 180, 116), (64, 64, 48)
FIELD_CACHE = ROOT / "outputs/mgmt_dev/cache/t1ce_flair_roi180_64x64x48_v1.npz"
ROI_DIRS = {c: roi.OUT / c for c in ("utsw", "upenn", "tcga_lgg")}


# ------------------------------------------------------------------ ROI for TCGA-LGG

def tcga_paths(patient_id):
    folder = ft.TCGA_ROOT / patient_id.split(":", 1)[1]
    names = {"t1": "t1", "t1ce": "t1Gd", "t2": "t2", "flair": "flair"}
    found = {s: glob.glob(str(folder / f"*_{n}.nii.gz")) for s, n in names.items()}
    if any(len(v) != 1 for v in found.values()):
        return None
    return {s: v[0] for s, v in found.items()}


def roi_tcga_one(job):
    patient_id, out_dir = job
    paths = tcga_paths(patient_id)
    if paths is None:
        return {"patient_id": patient_id, "status": "missing images"}
    images = {s: nib.load(paths[s]) for s in roi.SEQUENCES}
    if any(img.shape != roi.SHAPE for img in images.values()):
        return {"patient_id": patient_id, "status": "unexpected shape"}
    volumes = {s: np.asanyarray(img.dataobj, dtype=np.float32) for s, img in images.items()}
    _, region, enhancing, details = roi.abnormality(volumes)
    label = region.astype(np.uint8) + enhancing.astype(np.uint8)
    nib.save(nib.Nifti1Image(label, images["t1"].affine), out_dir / f"{patient_id.split(':', 1)[1]}_roi.nii.gz")
    return {"patient_id": patient_id, "status": "ok", **details}


def roi_tcga(workers):
    out_dir = ROI_DIRS["tcga_lgg"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with ft.LABELS["tcga_lgg"].open(newline="") as handle:
        ids = [r["patient_id"] for r in csv.DictReader(handle)]  # patient list only
    with Pool(workers) as pool:
        rows = pool.map(roi_tcga_one, [(p, out_dir) for p in ids])
    fields = ["patient_id", "status", "midline_shift", "brain_voxels", "region_voxels", "enhancing_voxels",
              "region_found", "centroid_x", "centroid_y", "centroid_z", "side", "score_max"]
    with (out_dir / "roi_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    ok = [r for r in rows if r["status"] == "ok"]
    print(json.dumps({"cohort": "tcga_lgg", "patients": len(rows), "processed": len(ok),
                      "region_found": sum(r["region_found"] for r in ok)}))


# ------------------------------------------------------------------ crop cache

def roi_centroids():
    """patient_id -> native-voxel centroid of the asymmetry region, or None when no region was found."""
    out = {}
    for cohort, folder in ROI_DIRS.items():
        with (folder / "roi_summary.csv").open(newline="") as handle:
            for r in csv.DictReader(handle):
                if r["status"] == "ok":
                    found = r["region_found"] == "1"
                    out[r["patient_id"]] = [float(r[f"centroid_{a}"]) for a in "xyz"] if found else None
    return out


def crop_one(job):
    i, cohort, patient_id, centroid = job
    paths = ft.paths_for(cohort, patient_id)
    native = nib.load(paths["t1ce"])
    full = ft.preprocess_pair(paths, native.shape)  # RAS canonical, normalized, no resampling (same shape)
    canonical = nib.as_closest_canonical(native)
    support = (full != 0).any(0).numpy()
    if centroid is None:
        centre = np.argwhere(support).mean(0)
        source = "brain"
    else:
        world = native.affine @ np.array([*centroid, 1.0])
        centre = (np.linalg.inv(canonical.affine) @ world)[:3]
        source = "roi"
    start = [int(np.clip(round(c) - CROP // 2, 0, n - CROP)) for c, n in zip(centre, full.shape[1:])]
    x = full[:, start[0]:start[0] + CROP, start[1]:start[1] + CROP, start[2]:start[2] + CROP]
    return i, x.numpy().astype(np.float16), source, start


def field_one(job):
    """H2-5: same centre as crop_one; FIELD window resized like preprocess_pair (trilinear, nearest support)."""
    i, cohort, patient_id, centroid = job
    paths = ft.paths_for(cohort, patient_id)
    native = nib.load(paths["t1ce"])
    full = ft.preprocess_pair(paths, native.shape)
    canonical = nib.as_closest_canonical(native)
    support = (full != 0).any(0).numpy()
    if centroid is None:
        centre, source = np.argwhere(support).mean(0), "brain"
    else:
        centre = (np.linalg.inv(canonical.affine) @ native.affine @ np.array([*centroid, 1.0]))[:3]
        source = "roi"
    start = [int(np.clip(round(c) - f // 2, 0, n - f)) for c, f, n in zip(centre, FIELD, full.shape[1:])]
    window = tuple(slice(s, s + f) for s, f in zip(start, FIELD))
    x = full[(slice(None), *window)].unsqueeze(0)
    x = torch.nn.functional.interpolate(x, size=FIELD_SIZE, mode="trilinear", align_corners=False)
    mask = torch.from_numpy(support[window].astype(np.float32))[None, None]
    x = x * torch.nn.functional.interpolate(mask, size=FIELD_SIZE, mode="nearest")
    return i, x[0].numpy().astype(np.float16), source, start


def field_cache(workers):
    rows = ft.labelled_rows()
    centroids = roi_centroids()
    x = np.zeros((len(rows), 2, *FIELD_SIZE), np.float16)
    sources, starts = [""] * len(rows), [None] * len(rows)
    jobs = [(i, r["cohort"], r["patient_id"], centroids[r["patient_id"]]) for i, r in enumerate(rows)]
    with Pool(workers) as pool:
        for i, v, source, start in pool.imap_unordered(field_one, jobs, chunksize=4):
            x[i], sources[i], starts[i] = v, source, start
    np.savez(FIELD_CACHE, x=x, ids=np.array([r["patient_id"] for r in rows]), source=np.array(sources),
             start=np.array(starts))
    print(json.dumps({"patients": len(rows), "centre_from_roi": sources.count("roi"),
                      "centre_from_brain": sources.count("brain"), "cache": str(FIELD_CACHE.relative_to(ROOT))}))


def crop_cache(workers):
    rows = ft.labelled_rows()  # same order as the whole-brain caches
    centroids = roi_centroids()
    missing = [r["patient_id"] for r in rows if r["patient_id"] not in centroids]
    if missing:
        raise SystemExit(f"{len(missing)} labelled patients have no ROI result, e.g. {missing[:3]}")
    x = np.zeros((len(rows), 2, CROP, CROP, CROP), np.float16)
    sources, starts = [""] * len(rows), [None] * len(rows)
    jobs = [(i, r["cohort"], r["patient_id"], centroids[r["patient_id"]]) for i, r in enumerate(rows)]
    with Pool(workers) as pool:
        for i, v, source, start in pool.imap_unordered(crop_one, jobs, chunksize=4):
            x[i], sources[i], starts[i] = v, source, start
    CROP_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CROP_CACHE, x=x, ids=np.array([r["patient_id"] for r in rows]), source=np.array(sources),
             start=np.array(starts))
    print(json.dumps({"patients": len(rows), "centre_from_roi": sources.count("roi"),
                      "centre_from_brain": sources.count("brain"), "cache": str(CROP_CACHE.relative_to(ROOT))}))


# ------------------------------------------------------------------ attention pooling

class GatedAttentionHead(nn.Module):
    """Gated attention over the positions of the layer-4 map, then dropout + linear."""

    def __init__(self, dim=512, hidden=128):
        super().__init__()
        self.v, self.u, self.w = nn.Linear(dim, hidden), nn.Linear(dim, hidden), nn.Linear(hidden, 1)
        self.fc = nn.Sequential(nn.Dropout(ft.DROPOUT), nn.Linear(dim, 1))

    def forward(self, fmap):
        h = fmap.flatten(2).transpose(1, 2)  # [B, positions, 512]
        a = torch.softmax(self.w(torch.tanh(self.v(h)) * torch.sigmoid(self.u(h))), dim=1)
        return self.fc((a * h).sum(1))


class AttentionClassifier(ft.Classifier):
    def __init__(self, init, depth):
        super().__init__(init, depth)
        self.head = GatedAttentionHead()  # mgmt_cv puts model.head in the head learning-rate group

    def forward(self, x):
        return self.head(self.base.encode(x)[1]).squeeze(1)


def run_cv(input_name, pool, argv):
    import mgmt_cv
    if pool == "attention":
        ft.Classifier = AttentionClassifier
    if input_name in ("crop96", "roi180"):
        path = CROP_CACHE if input_name == "crop96" else FIELD_CACHE

        def load_crop(rows, workers):
            cached = np.load(path, allow_pickle=False)
            if cached["ids"].tolist() != [r["patient_id"] for r in rows]:
                raise SystemExit("crop cache ids differ from the labelled rows; rebuild with crop-cache")
            return torch.from_numpy(cached["x"].astype(np.float32))
        ft.load_cache = load_crop
    sys.argv = ["mgmt_cv.py", *argv]
    mgmt_cv.main()
    run = argv[argv.index("--run") + 1]
    (mgmt_cv.OUT / run / "h2_config.json").write_text(json.dumps({
        "input": input_name, "pool": pool,
        "crop_cache": {"crop96": str(CROP_CACHE.relative_to(ROOT)), "roi180": str(FIELD_CACHE.relative_to(ROOT))}.get(input_name),
        "field_mm": list(FIELD) if input_name == "roi180" else None,
        "crop_rule": __doc__.split("Crop rule")[1].strip() if input_name != "whole" else None,
        "argv": argv, "masks_used": False, "ucsf_used": False}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("roi-tcga", "crop-cache", "field-cache"):
        sub.add_parser(name).add_argument("--workers", type=int, default=10)
    cv = sub.add_parser("cv")
    cv.add_argument("--input", choices=("whole", "crop96", "roi180"), required=True)
    cv.add_argument("--pool", choices=("mean", "attention"), required=True)
    cv.add_argument("rest", nargs=argparse.REMAINDER, help="arguments for scripts/mgmt_cv.py after --")
    args = parser.parse_args()
    if args.command == "roi-tcga":
        roi_tcga(args.workers)
    elif args.command == "crop-cache":
        crop_cache(args.workers)
    elif args.command == "field-cache":
        field_cache(args.workers)
    else:
        rest = args.rest[1:] if args.rest[:1] == ["--"] else args.rest
        run_cv(args.input, args.pool, rest)


if __name__ == "__main__":
    sys.exit(main())
