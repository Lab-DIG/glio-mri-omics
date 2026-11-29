#!/usr/bin/env python3
"""Audit the TCIA processed BraTS-TCGA-LGG package and build versioned SSL inputs."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from imaging.volumes import load_case  # noqa: E402

ARCHIVE = ROOT / "data/PKG - BraTS-TCGA-LGG/BraTS-TCGA-LGG/Pre-operative_TCGA_LGG_NIfTI_and_Segmentations.zip"
EXTRACTED = ROOT / "data/TCGA-LGG/Pre-operative_TCGA_LGG_NIfTI_and_Segmentations"
TCGA_LABELS = ROOT / "data/metadata/tcga_reduced_teacher.csv"
UTSW_INVENTORY = ROOT / "data/manifests/utsw_full_imaging_inventory.csv"
UTSW_SPLIT = ROOT / "splits/utsw_full_v1.csv"
MODALITIES = {"t1": "t1", "t1ce": "t1Gd", "t2": "t2", "flair": "flair"}


def digest(path, algorithm="sha256"):
    value = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def sha256(path):
    return digest(path)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def unique_path(directory, suffix):
    matches = list(directory.glob("*_" + suffix + ".nii.gz"))
    if len(matches) != 1:
        raise ValueError(f"Expected one {suffix} in {directory}, found {len(matches)}")
    return matches[0]


def main():
    if not ARCHIVE.is_file() or not EXTRACTED.is_dir():
        raise ValueError("Archive and extracted directory are required")
    expected_md5 = (ARCHIVE.parent.parent / "BraTS-TCGA-LGG.sums").read_text().split()[0]
    if digest(ARCHIVE, "md5") != expected_md5:
        raise ValueError("Archive MD5 differs from supplied sums file")
    folders = sorted(p for p in EXTRACTED.iterdir() if p.is_dir())
    if len(folders) != 65 or any(not p.name.startswith("TCGA-") for p in folders):
        raise ValueError("Expected 65 TCGA case directories")
    source = {row["patient_id"]: row for row in read_csv(TCGA_LABELS)}
    if len(source) != len(read_csv(TCGA_LABELS)):
        raise ValueError("Repeated TCGA label patient")
    original_inventory = read_csv(UTSW_INVENTORY)
    fieldnames = list(original_inventory[0])
    original_split = read_csv(UTSW_SPLIT)
    if len(original_split) != 625 or Counter(row["split"] for row in original_split) != {"train": 500, "validation": 125}:
        raise ValueError("Unexpected locked UTSW split")
    inventory, labels, cases, split = [], [], [], []
    errors = []
    mask_counts = Counter()
    for folder in folders:
        source_id = folder.name
        patient_id = "TCGA-LGG:" + source_id
        exam_id = patient_id + ":preoperative"
        paths = {modality: unique_path(folder, suffix) for modality, suffix in MODALITIES.items()}
        automatic_mask = unique_path(folder, "GlistrBoost")
        manual_masks = list(folder.glob("*_GlistrBoost_ManuallyCorrected.nii.gz"))
        if len(manual_masks) > 1:
            raise ValueError("Repeated manually corrected masks for " + source_id)
        mask = manual_masks[0] if manual_masks else automatic_mask
        try:
            _, _, qc = load_case({key: str(path) for key, path in paths.items()})
        except (ValueError, OSError) as exc:
            errors.append({"patient_id": source_id, "error": str(exc)})
            continue
        if any(qc["volumes"][modality]["nonzero_voxels"] < 100 for modality in MODALITIES):
            errors.append({"patient_id": source_id, "error": "Too few nonzero MRI voxels"})
            continue
        reference = nib.load(str(paths["t1"]))
        for candidate in [automatic_mask, *manual_masks]:
            image = nib.load(str(candidate))
            array = image.get_fdata(dtype=np.float32)
            values = set(np.unique(array).tolist())
            if (image.shape != reference.shape or
                not np.allclose(image.affine, reference.affine, atol=1e-4, rtol=0) or
                not np.isfinite(array).all() or not values <= {0, 1, 2, 4}):
                errors.append({"patient_id": source_id, "error": "Mask geometry, voxels or labels invalid: " + candidate.name})
            mask_counts["manual" if candidate in manual_masks else "automatic"] += 1
        if errors and errors[-1]["patient_id"] == source_id:
            continue
        mapped = source.get(source_id, {})
        if mapped.get("idh", "") not in ("", "0", "1"):
            raise ValueError("Unexpected IDH code for " + source_id)
        labels.append({"patient_id": patient_id, "source_patient_id": source_id,
                       "age": mapped.get("age", ""), "sex": mapped.get("sex", ""),
                       "idh": mapped.get("idh", ""), "mgmt": mapped.get("mgmt", ""),
                       "label_source": "cbioportal_lgggbm_tcga_pub_local_2026-10-27" if mapped else "not_in_local_table"})
        date = paths["t1"].name.removeprefix(source_id + "_").removesuffix("_t1.nii.gz")
        cases.append({"patient_id": patient_id, "source_patient_id": source_id,
                      "exam_id": exam_id, "source_scan_date": date,
                      "image_shape": "x".join(map(str, qc["volumes"]["t1"]["shape"])),
                      "idh": mapped.get("idh", ""), "qc_status": "automated_pass;expert_unreviewed",
                      "manual_mask_present": bool(manual_masks)})
        relative_mask = str(mask.relative_to(ROOT))
        for modality, path in [*paths.items(), ("segmentation", mask)]:
            row = dict.fromkeys(fieldnames, "")
            row.update({"cohort": "TCGA-LGG", "patient_id": patient_id, "exam_id": exam_id,
                        "source_patient_id": source_id, "source_exam_id": date,
                        "baseline_status": "preoperative", "primary_status": "primary",
                        "modality": modality, "image_path": str(path.relative_to(ROOT)),
                        "mask_path": relative_mask, "image_sha256": sha256(path),
                        "image_size_bytes": path.stat().st_size,
                        "source_release": "tcia_brats_tcga_lgg_2017_processed_training_65",
                        "source_file_linkage": "archive_path_and_case_id;local_md5_matches_sums;server_checksum_unverified",
                        "qc_status": "automated_pass;expert_unreviewed", "split": "unassigned",
                        "prior_debug_exposure": "false"})
            inventory.append(row)
        split.append({"patient_id": patient_id, "exam_id": exam_id, "split": "train"})
    report = {"archive": str(ARCHIVE.relative_to(ROOT)), "archive_sha256": sha256(ARCHIVE),
              "archive_md5": expected_md5, "patients_found": len(folders),
              "patients_automated_pass": len(cases), "modality_files": 4 * len(cases),
              "idh_counts": dict(Counter(row["idh"] or "unknown" for row in cases)),
              "manual_masks_present": sum(row["manual_mask_present"] for row in cases),
              "masks_checked": dict(mask_counts),
              "shape_counts": dict(Counter(row["image_shape"] for row in cases)),
              "label_table_sha256": sha256(TCGA_LABELS),
              "source_label_provenance": "data/metadata/tcga_reduced_teacher.provenance.json",
              "image_qc": "full NIfTI decompression, finite voxels, nonempty channels, valid affine/spacing, four-channel geometry match",
              "visual_review": "pending", "mask_qc": "geometry, finite voxels and allowed labels checked; masks excluded from SSL loss",
              "upstream_pretraining_overlap": "not yet audited per encoder",
              "errors": errors}
    report_path = ROOT / "reports/tcga_lgg_package_qc.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    if errors or len(cases) != 65:
        print(json.dumps(report, indent=2))
        raise ValueError("TCGA-LGG automated QC failed")
    write_csv(ROOT / "data/manifests/tcga_lgg_cases.csv", list(cases[0]), cases)
    write_csv(ROOT / "data/manifests/tcga_lgg_evaluation_targets.csv", list(labels[0]), labels)
    write_csv(ROOT / "data/manifests/tcga_lgg_imaging_inventory.csv", fieldnames, inventory)
    write_csv(ROOT / "data/manifests/utsw_tcga_lgg_imaging_inventory_v1.csv", fieldnames,
              original_inventory + inventory)
    write_csv(ROOT / "splits/utsw_tcga_lgg_v1.csv", list(original_split[0]), original_split + split)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
