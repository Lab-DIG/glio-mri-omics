#!/usr/bin/env python3
"""Freeze a patient-level 80/20 UTSW SSL split from automated-QC cases."""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
DEVELOPMENT_EXPOSED = {"BT0001", "BT0007", "BT0008", "BT0018", "BT0023"}


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    inventory_path = ROOT / "data/manifests/utsw_full_imaging_inventory.csv"
    targets_path = ROOT / "data/manifests/utsw_full_evaluation_targets.csv"
    inventory = rows(inventory_path)
    targets = rows(targets_path)
    patients = {}
    for row in inventory:
        if row["cohort"] != "UTSW-Glioma" or row["qc_status"] not in (
                "automated_pass;expert_unreviewed",
                "automated_pass_mri;mask_empty;expert_unreviewed"):
            raise ValueError("Only automated-pass UTSW cases may enter this split")
        key = row["patient_id"]
        if key in patients and patients[key]["exam_id"] != row["exam_id"]:
            raise ValueError("Repeated patient examinations require one shared split")
        patients[key] = row
    if len(inventory) != 5 * len(patients):
        raise ValueError("Incomplete MRI file inventory")
    target_by_patient = {row["patient_id"]: row for row in targets}
    if len(target_by_patient) != len(targets) or set(target_by_patient) != set(patients):
        raise ValueError("Clinical split strata and imaging patients disagree")
    by_stratum = defaultdict(list)
    for patient, row in patients.items():
        if row["baseline_status"] != "preoperative" or row["primary_status"] != "primary":
            raise ValueError("Non-primary or non-preoperative case in split")
        by_stratum[target_by_patient[patient]["label_harmonized"]].append(patient)
    rng = random.Random(SEED)
    assignment = {}
    strata = {}
    for label, members in sorted(by_stratum.items()):
        members = sorted(members)
        forced_train = [patient for patient in members if patients[patient]["source_patient_id"] in DEVELOPMENT_EXPOSED]
        candidates = [patient for patient in members if patient not in forced_train]
        rng.shuffle(candidates)
        validation_count = round(0.2 * len(members))
        if len(candidates) < validation_count:
            raise ValueError("Not enough unexposed candidates for validation")
        validation = set(candidates[:validation_count])
        for patient in members:
            assignment[patient] = "validation" if patient in validation else "train"
        strata[label] = {"train": len(members) - len(validation),
                         "validation": len(validation), "development_exposed_forced_train": len(forced_train)}
    selected = [{"patient_id": patient, "exam_id": patients[patient]["exam_id"],
                 "split": assignment[patient]} for patient in sorted(patients)]
    if len(selected) != len(patients) or len({r["patient_id"] for r in selected}) != len(selected):
        raise ValueError("Split patient overlap")
    path = ROOT / "splits/utsw_full_v1.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    from io import StringIO
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=("patient_id", "exam_id", "split"))
    writer.writeheader()
    writer.writerows(selected)
    content = buffer.getvalue()
    if path.exists() and path.read_text() != content:
        raise ValueError("Existing frozen split differs; choose a new version rather than overwrite")
    if not path.exists():
        path.write_text(content)
    report = {
        "status": "frozen", "seed": SEED, "patients": len(selected),
        "counts": dict(Counter(r["split"] for r in selected)),
        "strata": strata, "development_exposed_forced_train": sorted(DEVELOPMENT_EXPOSED),
        "selection": "patient-level; 20% validation per clinical stratum; five previously inspected UTSW subjects forced to train",
        "clinical_labels_used_for": "split stratification only; not self-supervised loader or loss",
        "external": "none in this UTSW-only split; UCSF reserved for a later fixed external protocol",
        "expert_review": "new full-release cases have automated QC only",
        "inventory_sha256": digest(inventory_path), "targets_sha256": digest(targets_path),
        "split_sha256": digest(path),
    }
    (ROOT / "reports/utsw_full_split.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
