#!/usr/bin/env python3
"""Hash and automated-QC the full user-supplied UTSW FeTS NIfTI release."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/UTSW-Glioma-v1"
MODALITIES = {
    "t1": "brain_t1.nii.gz", "t1ce": "brain_t1ce.nii.gz",
    "t2": "brain_t2.nii.gz", "flair": "brain_flair.nii.gz",
    "segmentation": "tumorseg_FeTS.nii.gz",
}
FIELDS = ("cohort", "patient_id", "exam_id", "source_patient_id", "source_exam_id",
          "baseline_status", "primary_status", "modality", "image_path", "mask_path",
          "image_sha256", "image_size_bytes", "series_id", "scanner_make",
          "scanner_model", "scanner_strength_t", "source_metadata_sha256",
          "source_release", "source_file_linkage", "qc_status", "split",
          "prior_debug_exposure")
TARGET_FIELDS = ("cohort", "patient_id", "exam_id", "diagnosis_original",
                 "grade_original", "label_harmonized", "label_mapping_version",
                 "idh_status", "mgmt_status")


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, fields, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect(subject):
    names = set(MODALITIES.values())
    if any(not (subject / name).is_file() for name in names):
        raise ValueError("Missing required FeTS sequence or mask")
    reference = None
    records = {}
    label_values = None
    for modality, filename in MODALITIES.items():
        path = subject / filename
        image = nib.load(str(path))
        if image.ndim != 3 or min(image.shape) < 2:
            raise ValueError(modality + ": invalid shape")
        if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-8:
            raise ValueError(modality + ": invalid affine")
        if any(not np.isfinite(s) or s <= 0 for s in image.header.get_zooms()[:3]):
            raise ValueError(modality + ": invalid spacing")
        grid = (image.shape, image.affine)
        if reference is None:
            reference = grid
        elif image.shape != reference[0] or not np.allclose(image.affine, reference[1], atol=1e-4, rtol=0):
            raise ValueError(modality + ": geometry mismatch")
        data = image.get_fdata(dtype=np.float32)
        if not np.isfinite(data).all():
            raise ValueError(modality + ": nonfinite voxels")
        if modality != "segmentation" and not np.any(data):
            raise ValueError(modality + ": empty MRI")
        if modality == "segmentation":
            values = np.unique(data)
            if not np.array_equal(values, np.rint(values)) or not set(values.tolist()) <= {0, 1, 2, 4}:
                raise ValueError("Unexpected FeTS mask labels")
            label_values = [int(value) for value in values]
        records[modality] = {"path": str(path.relative_to(ROOT)),
                             "bytes": path.stat().st_size, "sha256": digest(path)}
    return records, {"shape": list(reference[0]),
                     "spacing": [float(x) for x in nib.load(str(subject / MODALITIES["t1"])).header.get_zooms()[:3]],
                     "orientation": list(nib.aff2axcodes(reference[1])),
                     "mask_labels": label_values, "mask_empty": label_values == [0]}


def main():
    if not SOURCE.is_dir():
        raise FileNotFoundError(SOURCE)
    metadata = {r["source_patient_id"]: r for r in rows(ROOT / "data/manifests/examinations.csv")
                if r["dataset"] == "UTSW-Glioma"}
    subjects = sorted(path for path in SOURCE.iterdir() if path.is_dir())
    if len(metadata) != 625 or len(subjects) != 625 or set(metadata) != {s.name for s in subjects}:
        raise ValueError("Full package and clinical patient IDs do not match the 625-subject listing")
    image_rows, target_rows, qc_rows = [], [], []
    for index, subject in enumerate(subjects, 1):
        row = metadata[subject.name]
        try:
            records, geometry = inspect(subject)
            status = ("automated_pass_mri;mask_empty;expert_unreviewed" if geometry["mask_empty"]
                      else "automated_pass;expert_unreviewed")
            reason = ""
        except (ValueError, OSError, EOFError) as error:
            records, geometry = None, {}
            status = "automated_fail;expert_unreviewed"
            reason = str(error)
        qc_rows.append({"source_patient_id": subject.name, "patient_id": row["patient_id"],
                        "exam_id": row["exam_id"], "qc_status": status,
                        "reason": reason, "shape": json.dumps(geometry.get("shape")),
                        "spacing": json.dumps(geometry.get("spacing")),
                        "orientation": json.dumps(geometry.get("orientation")),
                        "mask_labels": json.dumps(geometry.get("mask_labels"))})
        if records is not None:
            source = json.loads(row["source_fields_json"])
            mask = records["segmentation"]["path"]
            for modality, file in records.items():
                image_rows.append({
                    "cohort": "UTSW-Glioma", "patient_id": row["patient_id"],
                    "exam_id": row["exam_id"], "source_patient_id": subject.name,
                    "source_exam_id": row["source_exam_id"],
                    "baseline_status": row["baseline_or_followup"],
                    "primary_status": row["primary_or_recurrent"],
                    "modality": modality, "image_path": file["path"], "mask_path": mask,
                    "image_sha256": file["sha256"], "image_size_bytes": file["bytes"],
                    "series_id": "unknown", "scanner_make": source.get("Scanner Make", "unknown"),
                    "scanner_model": source.get("Scanner Model", "unknown"),
                    "scanner_strength_t": source.get("Scanner Strength", "unknown"),
                    "source_metadata_sha256": row["source_sha256"],
                    "source_release": "user_supplied_full_package_release_unverified",
                    "source_file_linkage": "package_path_and_count_match;server_checksum_unverified",
                    "qc_status": status, "split": "unassigned",
                    "prior_debug_exposure": str(subject.name == "BT0008").lower(),
                })
            target_rows.append({"cohort": "UTSW-Glioma", "patient_id": row["patient_id"],
                                "exam_id": row["exam_id"],
                                **{key: row[key] for key in TARGET_FIELDS if key not in ("cohort", "patient_id", "exam_id")}})
        if index % 25 == 0:
            print(f"audited {index}/625; passed {len(target_rows)}", flush=True)
    base = ROOT / "data/manifests"
    write_csv(base / "utsw_full_imaging_inventory.csv", FIELDS, image_rows)
    write_csv(base / "utsw_full_evaluation_targets.csv", TARGET_FIELDS, target_rows)
    write_csv(ROOT / "reports/utsw_full_qc.csv",
              ("source_patient_id", "patient_id", "exam_id", "qc_status", "reason", "shape", "spacing", "orientation", "mask_labels"), qc_rows)
    report = {"status": "automated_audit_complete", "source": str(SOURCE),
              "subjects_found": len(subjects), "subjects_passed": len(target_rows),
              "subjects_failed": len(subjects) - len(target_rows),
              "empty_masks_in_mri_pass_cases": sum(r["qc_status"].startswith("automated_pass_mri;mask_empty") for r in qc_rows),
              "selected_files_hashed": len(image_rows),
              "qc_counts": dict(Counter(r["qc_status"] for r in qc_rows)),
              "expert_review": "not performed for full 625-case release",
              "source_server_checksums": "not supplied",
              "clinical_targets": "separate table; not read by SSL loader"}
    (ROOT / "reports/utsw_full_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    sys.exit(main())
