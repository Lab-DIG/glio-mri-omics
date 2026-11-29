#!/usr/bin/env python3
"""Unsupervised abnormality region from structural MRI only (reports/mgmt_plan.md, direction 1).

    python scripts/unsupervised_roi.py --cohort utsw
    python scripts/unsupervised_roi.py --cohort upenn

No tumor mask is read here. All cohorts share one atlas grid (240x240x155, 1 mm,
LPS), so each voxel can be compared with its left-right mirror. Rules (fixed in the
plan before any mask was opened):
  brain       non-zero in all four sequences, eroded by 2 voxels
  intensity   per-sequence robust z within the brain: (x - median) / (IQR / 1.349)
  midline     integer left-right shift in [-10, 10] maximising brain/mirror overlap
  asymmetry   d = z - mirror(z), Gaussian sigma 2 voxels; 0 where the mirror is outside the brain
  score       S = mean(max(0, d_FLAIR), max(0, d_T2), max(0, d_T1ce), max(0, -d_T1))
  region      largest 26-connected component of {S > 1.0} after a 1-voxel opening;
              "no region" if < 1 cm3; enhancing sub-region = region and {d_T1ce > 1.0}
Output per patient: uint8 NIfTI (1 = region, 2 = enhancing sub-region) and a summary row.
"""
import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_external_embeddings import image_paths  # noqa: E402  (reused, unchanged)

SHAPE = (240, 240, 155)
EROSION, SIGMA, MAX_SHIFT, THRESHOLD, MIN_VOXELS = 2, 2.0, 10, 1.0, 1000
SEQUENCES = ("t1", "t1ce", "t2", "flair")
STRUCTURE = np.ones((3, 3, 3), bool)
OUT = ROOT / "outputs/mgmt/roi"


def robust_z(x, brain):
    values = x[brain]
    median = np.median(values)
    scale = np.subtract(*np.percentile(values, [75, 25])) / 1.349
    z = np.zeros_like(x, dtype=np.float32)
    z[brain] = (values - median) / (scale if scale > 1e-6 else 1.0)
    return z


def mirror(a, shift):
    """Left-right mirror (axis 0) displaced by `shift` voxels, zero-filled."""
    m = np.flip(a, axis=0)
    out = np.zeros_like(m)
    if shift > 0:
        out[shift:] = m[:-shift]
    elif shift < 0:
        out[:shift] = m[-shift:]
    else:
        out = m.copy()
    return out


def midline_shift(brain):
    return max(range(-MAX_SHIFT, MAX_SHIFT + 1), key=lambda s: int(np.count_nonzero(brain & mirror(brain, s))))


def abnormality(volumes):
    """volumes: dict sequence -> float32 array. Returns (score S, region mask, enhancing mask, details)."""
    nonzero = np.logical_and.reduce([volumes[s] != 0 for s in SEQUENCES])
    brain = ndimage.binary_erosion(nonzero, structure=STRUCTURE, iterations=EROSION)
    shift = midline_shift(brain)
    valid = brain & mirror(brain, shift)
    d = {}
    for s in SEQUENCES:
        z = robust_z(volumes[s].astype(np.float32), brain)
        diff = np.where(valid, z - mirror(z, shift), 0.0).astype(np.float32)
        d[s] = ndimage.gaussian_filter(diff, SIGMA)
    score = np.mean([np.maximum(0, d["flair"]), np.maximum(0, d["t2"]), np.maximum(0, d["t1ce"]),
                     np.maximum(0, -d["t1"])], axis=0) * brain
    candidate = ndimage.binary_opening((score > THRESHOLD) & brain, structure=STRUCTURE, iterations=1)
    labels, n = ndimage.label(candidate, structure=STRUCTURE)
    region = np.zeros(SHAPE, bool)
    if n:
        sizes = ndimage.sum(candidate, labels, index=range(1, n + 1))
        region = labels == (int(np.argmax(sizes)) + 1)
    found = int(region.sum()) >= MIN_VOXELS
    if not found:
        region[:] = False
    enhancing = region & (d["t1ce"] > THRESHOLD)
    centroid = ndimage.center_of_mass(region) if found else (np.nan, np.nan, np.nan)
    plane = (SHAPE[0] - 1 + shift) / 2.0  # mirror plane in voxel units along axis 0
    details = {"midline_shift": shift, "brain_voxels": int(brain.sum()), "region_voxels": int(region.sum()),
               "enhancing_voxels": int(enhancing.sum()), "region_found": int(found),
               "centroid_x": centroid[0], "centroid_y": centroid[1], "centroid_z": centroid[2],
               "side": "" if not found else ("axis0_high" if centroid[0] > plane else "axis0_low"),
               "score_max": float(score.max())}
    return score, region, enhancing, details


def process(job):
    cohort, patient_id, out_dir = job
    paths = image_paths(cohort, patient_id)
    if paths is None:
        return {"patient_id": patient_id, "status": "missing images"}
    images = {s: nib.load(paths[s]) for s in SEQUENCES}
    if any(img.shape != SHAPE for img in images.values()):
        return {"patient_id": patient_id, "status": "unexpected shape"}
    volumes = {s: np.asanyarray(img.dataobj, dtype=np.float32) for s, img in images.items()}
    _, region, enhancing, details = abnormality(volumes)
    label = region.astype(np.uint8) + enhancing.astype(np.uint8)  # 1 region, 2 enhancing sub-region
    affine = images["t1"].affine
    nib.save(nib.Nifti1Image(label, affine), out_dir / f"{patient_id.split(':', 1)[1]}_roi.nii.gz")
    return {"patient_id": patient_id, "status": "ok", **details}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", choices=("utsw", "upenn"), required=True,
                        help="UCSF is the locked final test and is processed only at final scoring")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-patients", type=int)
    args = parser.parse_args()
    out_dir = OUT / args.cohort
    out_dir.mkdir(parents=True, exist_ok=True)
    with (ROOT / f"data/manifests/labels_{args.cohort}.csv").open(newline="") as handle:
        ids = [r["patient_id"] for r in csv.DictReader(handle)]  # patient list only
    ids = ids[:args.max_patients] if args.max_patients else ids
    with Pool(args.workers) as pool:
        rows = pool.map(process, [(args.cohort, p, out_dir) for p in ids])
    fields = ["patient_id", "status", "midline_shift", "brain_voxels", "region_voxels", "enhancing_voxels",
              "region_found", "centroid_x", "centroid_y", "centroid_z", "side", "score_max"]
    with (out_dir / "roi_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "roi_config.json").write_text(json.dumps({
        "rules": "reports/mgmt_plan.md direction 1", "erosion": EROSION, "sigma": SIGMA, "max_shift": MAX_SHIFT,
        "threshold": THRESHOLD, "min_voxels": MIN_VOXELS, "masks_used": False, "labels_used": False}, indent=2) + "\n")
    ok = [r for r in rows if r["status"] == "ok"]
    found = sum(r["region_found"] for r in ok)
    print(json.dumps({"cohort": args.cohort, "patients": len(rows), "processed": len(ok), "region_found": found,
                      "median_region_cm3": float(np.median([r["region_voxels"] for r in ok if r["region_found"]]) / 1000)
                      if found else None}, indent=2))


if __name__ == "__main__":
    main()
