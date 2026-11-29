#!/usr/bin/env python3
"""Write metadata-only external MRI acquisition lists without scoring outcomes."""
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/external_download_ids"
FIELDS = ("source_patient_id", "source_exam_id", "canonical_patient_id", "brats21_id", "already_local")


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows([{key: row[key] for key in FIELDS} for row in rows])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ucsf_labels = {r["patient_id"]: r for r in read_csv(ROOT / "data/manifests/labels_ucsf.csv")}
    upenn_labels = {r["patient_id"]: r for r in read_csv(ROOT / "data/manifests/labels_upenn.csv")}

    ucsf = []
    for row in read_csv(ROOT / "data/manifests/ucsf-pdgm.csv"):
        if row["baseline_or_followup"] != "preoperative":
            continue
        if row["patient_id"] not in ucsf_labels or any(
            row[f"has_{modality}"] != "true" for modality in ("t1", "t1ce", "t2", "flair")
        ):
            raise ValueError("UCSF baseline case lacks labels or a structural modality")
        source = json.loads(row["source_fields_json"])
        folder = row["source_patient_id"] + "_nifti"
        ucsf.append({
            "source_patient_id": row["source_patient_id"],
            "source_exam_id": row["source_exam_id"],
            "canonical_patient_id": row["patient_id"],
            "brats21_id": source.get("BraTS21 ID", ""),
            "already_local": int((ROOT / "data/UCSF-PDGM" / folder).is_dir()),
        })
    ucsf.sort(key=lambda r: r["source_patient_id"])
    if len(ucsf) != 495 or len({r["canonical_patient_id"] for r in ucsf}) != 495:
        raise ValueError("Expected 495 unique UCSF baseline patients")
    non_brats = [r for r in ucsf if not r["brats21_id"]]
    brats = [r for r in ucsf if r["brats21_id"]]
    if len(non_brats) != 202 or len(brats) != 293:
        raise ValueError("Unexpected UCSF BraTS linkage counts")

    upenn = []
    for row in read_csv(ROOT / "data/manifests/upenn-gbm.csv"):
        if row["baseline_or_followup"] != "preoperative":
            continue
        label = upenn_labels.get(row["patient_id"])
        if label is None or label["mgmt"] not in ("0", "1"):
            continue
        if any(row[f"has_{modality}"] != "true" for modality in ("t1", "t1ce", "t2", "flair")):
            raise ValueError("UPenn MGMT-labelled case lacks a structural modality")
        upenn.append({
            "source_patient_id": row["source_patient_id"],
            "source_exam_id": row["source_exam_id"],
            "canonical_patient_id": row["patient_id"],
            "brats21_id": "",
            "already_local": int((ROOT / "data/UPENN-GBM" / row["source_exam_id"]).is_dir()),
        })
    upenn.sort(key=lambda r: r["source_exam_id"])
    if len(upenn) != 262 or len({r["canonical_patient_id"] for r in upenn}) != 262:
        raise ValueError("Expected 262 unique UPenn MGMT-labelled baseline patients")
    upenn_idhwt = [r for r in upenn if upenn_labels[r["canonical_patient_id"]]["idh"] == "0"]
    if len(upenn_idhwt) != 255:
        raise ValueError("Expected 255 UPenn IDH-wildtype MGMT-labelled patients")

    write_csv("ucsf_baseline_all_495.csv", ucsf)
    write_csv("ucsf_nonbrats_first_202.csv", non_brats)
    write_csv("ucsf_brats_linked_baseline_293.csv", brats)
    write_csv("upenn_mgmt_known_262.csv", upenn)
    write_csv("upenn_idhwt_mgmt_first_255.csv", upenn_idhwt)

    summary = {
        "ucsf_baseline_all": len(ucsf),
        "ucsf_nonbrats_first": len(non_brats),
        "ucsf_brats_linked_baseline": len(brats),
        "ucsf_nonbrats_idh_mutant": sum(ucsf_labels[r["canonical_patient_id"]]["idh"] == "1" for r in non_brats),
        "ucsf_brats_linked_idh_mutant": sum(ucsf_labels[r["canonical_patient_id"]]["idh"] == "1" for r in brats),
        "upenn_mgmt_known": len(upenn),
        "upenn_idhwt_mgmt": len(upenn_idhwt),
        "already_local_ucsf": sum(int(r["already_local"]) for r in ucsf),
        "already_local_upenn_mgmt": sum(int(r["already_local"]) for r in upenn),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "README.md").write_text(
        "# External MRI acquisition IDs\n\n"
        "These lists were generated from local baseline metadata and label availability before any external scoring. "
        "They identify source folders/exams to download, not validated image availability. "
        "Download only T1, T1ce, T2, and FLAIR structural volumes; masks and advanced series are optional.\n\n"
        "| List | Cases | Purpose |\n|---|---:|---|\n"
        "| `ucsf_nonbrats_first_202.csv` | 202 | First UCSF acquisition group, not linked to BraTS21 in local metadata |\n"
        "| `ucsf_brats_linked_baseline_293.csv` | 293 | Remaining UCSF baseline cases; maps to BraTS IDs |\n"
        "| `ucsf_baseline_all_495.csv` | 495 | Complete UCSF baseline cohort; combines the two groups |\n"
        "| `upenn_idhwt_mgmt_first_255.csv` | 255 | First UPenn MGMT group, IDH-wildtype |\n"
        "| `upenn_mgmt_known_262.csv` | 262 | All UPenn baseline cases with a known MGMT label |\n\n"
        "UCSF source folder names are in `source_patient_id` plus `_nifti`; the source exam ID may use fewer zeroes. "
        "UPenn source folders use `source_exam_id` (typically ending `_11`). "
        "`already_local=1` indicates an existing local case folder, not complete four-sequence QC. "
        "The official BraTS21 UCSF source has 298 subjects; local clinical metadata link 293 baseline exams "
        "and five follow-up exams. Follow-ups are excluded here. The small BraTS-linked UCSF group has only "
        "23 IDH-mutant baseline cases versus 80 in the non-BraTS group; do not treat it as a representative "
        "IDH test or use BraT on its prior-exposed patients.\n\n"
        "External images remain held out from self-supervised adaptation and label-based model selection. "
        "If a subset is used as the final external test, lock its inclusion criteria before scoring.\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
