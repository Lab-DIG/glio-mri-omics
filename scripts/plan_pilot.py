#!/usr/bin/env python3
"""Draw a provisional 90-patient metadata pilot; no splits or transfers."""
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
ALLOCATION = {
    ("UPENN-GBM", "GBM"): 20,
    ("UTSW-Glioma", "historical_LGG"): 20,
    ("UTSW-Glioma", "GBM"): 15,
    ("UCSF-PDGM", "historical_LGG"): 20,
    ("UCSF-PDGM", "GBM"): 15,
}
FIELDS = (
    "cohort", "patient_id", "exam_id", "source_patient_id", "source_exam_id",
    "label_harmonized", "selection_origin", "status", "split",
    "baseline_status", "primary_status", "metadata_structural_complete",
    "local_structural_verified", "source_release_linkage", "expert_review_evidence",
    "prior_debug_exposure", "source_metadata_sha256",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def eligible_metadata(row):
    return (row["baseline_or_followup"] in ("baseline", "preoperative")
            and row["primary_or_recurrent"] == "primary"
            and all(row["has_" + key] == "true" for key in ("t1", "t1ce", "t2", "flair")))


def build():
    examinations = read_csv(ROOT / "data/manifests/examinations.csv")
    technical = read_csv(ROOT / "data/manifests/technical_candidates.csv")
    inventory = read_csv(ROOT / "data/manifests/imaging_inventory.csv")
    report = json.loads((ROOT / "reports/imaging_inventory.json").read_text())
    if len(technical) != 15 or len(inventory) != 75:
        raise ValueError("Technical inventory is incomplete")
    technical_by_patient = {r["patient_id"]: r for r in technical}
    if len(technical_by_patient) != 15:
        raise ValueError("Technical sample has duplicate patients")
    local_by_patient = defaultdict(list)
    for row in inventory:
        local_by_patient[row["patient_id"]].append(row)
    if any(len(v) != 5 for v in local_by_patient.values()):
        raise ValueError("Technical sample has incomplete local files")
    rows_by_stratum = defaultdict(lambda: defaultdict(list))
    for row in examinations:
        if eligible_metadata(row) and (row["dataset"], row["label_harmonized"]) in ALLOCATION:
            rows_by_stratum[(row["dataset"], row["label_harmonized"])][row["patient_id"]].append(row)
    rng = random.Random(SEED)
    selected = []
    availability = {}
    for stratum, quota in ALLOCATION.items():
        by_patient = rows_by_stratum[stratum]
        availability[stratum[0] + "/" + stratum[1]] = len(by_patient)
        mandatory = [technical_by_patient[p] for p in sorted(technical_by_patient)
                     if p in by_patient and (technical_by_patient[p]["dataset"], technical_by_patient[p]["label_harmonized"]) == stratum]
        expected_mandatory = [r for r in technical if (r["dataset"], r["label_harmonized"]) == stratum]
        if len(mandatory) != len(expected_mandatory) or len(mandatory) > quota:
            raise ValueError("Technical cases fail the metadata pilot conditions: " + str(stratum))
        remaining = sorted(set(by_patient) - {r["patient_id"] for r in mandatory})
        if len(remaining) < quota - len(mandatory):
            raise ValueError("Insufficient metadata candidates: " + str(stratum))
        sampled = [sorted(by_patient[p], key=lambda r: r["exam_id"])[0]
                   for p in rng.sample(remaining, quota - len(mandatory))]
        for row in mandatory + sampled:
            local = local_by_patient.get(row["patient_id"], [])
            selected.append({
                "cohort": row["dataset"], "patient_id": row["patient_id"],
                "exam_id": row["exam_id"], "source_patient_id": row["source_patient_id"],
                "source_exam_id": row["source_exam_id"],
                "label_harmonized": row["label_harmonized"],
                "selection_origin": "technical_audit" if local else "seeded_metadata_draw",
                "status": "provisional_metadata_candidate;release_and_QC_pending",
                "split": "unassigned", "baseline_status": row["baseline_or_followup"],
                "primary_status": row["primary_or_recurrent"],
                "metadata_structural_complete": "true",
                "local_structural_verified": str(len(local) == 5).lower(),
                "source_release_linkage": "unverified",
                "expert_review_evidence": (local[0]["qc_status"] if local else "not_reviewed"),
                "prior_debug_exposure": (local[0]["prior_debug_exposure"] if local else "false"),
                "source_metadata_sha256": row["source_sha256"],
            })
    if len(selected) != 90 or len({r["patient_id"] for r in selected}) != 90:
        raise ValueError("Pilot selection failed patient-level uniqueness")
    actual = Counter((r["cohort"], r["label_harmonized"]) for r in selected)
    if dict(actual) != ALLOCATION:
        raise ValueError("Pilot allocation changed")
    compressed = defaultdict(list)
    for patient, files in local_by_patient.items():
        compressed[files[0]["cohort"]].append(sum(int(f["image_size_bytes"]) for f in files))
    mean_bytes = {cohort: sum(values) / len(values) for cohort, values in compressed.items()}
    estimates = {cohort: round(mean_bytes[cohort] * sum(n for (c, _), n in ALLOCATION.items() if c == cohort))
                 for cohort in mean_bytes}
    summary = {
        "status": "provisional_metadata_plan_only", "seed": SEED,
        "allocation": {k[0] + "/" + k[1]: n for k, n in ALLOCATION.items()},
        "metadata_candidate_patients_by_stratum": availability,
        "selected_patients": len(selected), "technical_cases_included": sum(r["selection_origin"] == "technical_audit" for r in selected),
        "locally_verified_cases": sum(r["local_structural_verified"] == "true" for r in selected),
        "expert_review": report["expert_review"],
        "compressed_bytes_estimate_by_cohort": estimates,
        "compressed_bytes_estimate_total": sum(estimates.values()),
        "estimate_basis": "mean observed compressed bytes for the five selected structural+mask files per technical patient in each cohort; not a source package quote",
        "release_linkage": "unverified", "individual_image_QC_for_new_candidates": "pending",
        "split": "unassigned", "download": "none; separate expansion decision required",
    }
    return selected, summary


if __name__ == "__main__":
    rows, report = build()
    write_csv(ROOT / "data/manifests/pilot_candidates.csv", rows)
    (ROOT / "reports/pilot_plan.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
