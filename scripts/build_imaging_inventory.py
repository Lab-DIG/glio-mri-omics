#!/usr/bin/env python3
"""Join the 15 technical MRI cases to their metadata and observed file hashes.

Clinical targets are written to a separate file. This script does not assign
training splits or certify expert review or source-release provenance.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from validate_expert_review import audit as audit_expert_review


ROOT = Path(__file__).resolve().parents[1]
MODALITIES = ("t1", "t1ce", "t2", "flair", "segmentation")
COHORTS = {"UPENN-GBM", "UTSW-Glioma", "UCSF-PDGM"}
IMAGE_FIELDS = (
    "cohort", "patient_id", "exam_id", "source_patient_id", "source_exam_id",
    "baseline_status", "primary_status", "modality", "image_path", "mask_path",
    "image_sha256", "image_size_bytes", "series_id", "scanner_make",
    "scanner_model", "scanner_strength_t", "source_metadata_sha256",
    "source_release", "source_file_linkage", "qc_status", "split",
    "prior_debug_exposure", "case_config",
)
TARGET_FIELDS = (
    "cohort", "patient_id", "exam_id", "diagnosis_original", "grade_original",
    "label_harmonized", "label_mapping_version", "idh_status", "mgmt_status",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def within_root(path):
    resolved = (ROOT / path).resolve()
    resolved.relative_to(ROOT)
    return resolved


def build(verify_hashes=True):
    candidates = read_csv(ROOT / "data/manifests/technical_candidates.csv")
    requested = read_csv(ROOT / "data/manifests/requested_files.csv")
    observed = read_csv(ROOT / "data/manifests/files.csv")
    if len(candidates) != 15 or len(requested) != 75:
        raise ValueError("Expected the fixed 15-case/75-file technical sample")
    if {r["dataset"] for r in candidates} != COHORTS:
        raise ValueError("Unexpected imaging cohort")
    keys = [(r["dataset"], r["exam_id"]) for r in candidates]
    patients = [(r["dataset"], r["patient_id"]) for r in candidates]
    if len(set(keys)) != 15 or len(set(patients)) != 15:
        raise ValueError("Repeated exam or patient in technical sample")
    by_exam = defaultdict(list)
    for row in requested:
        by_exam[(row["dataset"], row["exam_id"])].append(row)
    if set(by_exam) != set(keys):
        raise ValueError("Requested files and clinical candidates disagree on exams")
    observed_by_path = {r["local_path"]: r for r in observed}
    if len(observed_by_path) != len(observed):
        raise ValueError("Duplicate observed file paths")
    configs = {}
    for path in sorted((ROOT / "configs").glob("*_case.json")):
        config = json.loads(path.read_text())
        paths = config["paths"]
        marker = paths["t1"]
        if marker in configs:
            raise ValueError("Duplicate case configuration for " + marker)
        configs[marker] = (path, paths)
    if len(configs) != 15:
        raise ValueError("Expected 15 case configurations")
    debug_cases = set()
    attestation_path = ROOT / "reports/expert_review_attestation.json"
    attestation = json.loads(attestation_path.read_text()) if attestation_path.exists() else {}
    reported_pass = (attestation.get("status") == "overall_pass_for_all_15_reported" and
                     attestation.get("review_manifest_sha256") == sha256(ROOT / "outputs/review/manifest.json"))
    review_path = ROOT / "reports/expert_review.json"
    review_status_by_exam = {}
    review_summary = None
    if review_path.exists():
        manifest = json.loads((ROOT / "outputs/review/manifest.json").read_text())
        document = json.loads(review_path.read_text())
        review_summary = audit_expert_review(manifest, document)
        bad = set(review_summary["stale_input_hashes"] + review_summary["invalid"])
        for case in manifest["cases"]:
            case_id = case["id"]
            decision = document.get("reviews", {}).get(case_id, {}).get("decision")
            if case_id in bad:
                status = "expert_record_invalid_or_stale"
            elif decision == "pass":
                status = "expert_pass_validated"
            elif decision in ("needs_review", "exclude"):
                status = "expert_" + decision
            else:
                status = ("expert_pass_reported;per_case_record_pending" if reported_pass
                          else "expert_decision_pending")
            review_status_by_exam[case["exam_id"]] = status
    debug_path = ROOT / "outputs/debug/brat_overfit/run.json"
    if debug_path.exists():
        for path in json.loads(debug_path.read_text()).get("cases", []):
            debug_cases.add(Path(path).resolve())
    image_rows, target_rows = [], []
    used_configs = set()
    seen_hashes = defaultdict(set)
    for candidate in candidates:
        key = (candidate["dataset"], candidate["exam_id"])
        files = by_exam[key]
        modalities = [r["modality"] for r in files]
        if sorted(modalities) != sorted(MODALITIES) or any(r["patient_id"] != candidate["patient_id"] for r in files):
            raise ValueError("Incomplete or mismatched requested files: " + str(key))
        selected = {r["modality"]: r for r in files}
        config_path, paths = configs[selected["t1"]["local_path"]]
        used_configs.add(config_path)
        if any(paths[m] != selected[m]["local_path"] for m in MODALITIES):
            raise ValueError("Case config and selected paths disagree: " + str(key))
        source = json.loads(candidate["source_fields_json"])
        review_status = review_status_by_exam.get(candidate["exam_id"])
        if review_status is None:
            review_status = ("expert_pass_reported;per_case_record_pending" if reported_pass
                             else "expert_review_pending")
        target_rows.append({
            "cohort": candidate["dataset"], "patient_id": candidate["patient_id"],
            "exam_id": candidate["exam_id"],
            **{k: candidate[k] for k in TARGET_FIELDS if k not in ("cohort", "patient_id", "exam_id")},
        })
        for modality in MODALITIES:
            file = selected[modality]
            local = within_root(file["local_path"])
            if not local.is_file() or local.stat().st_size != int(file["download_size_bytes"]):
                raise ValueError("Missing file or size mismatch: " + file["local_path"])
            if verify_hashes and sha256(local) != file["sha256"]:
                raise ValueError("File hash mismatch: " + file["local_path"])
            observed_row = observed_by_path.get(file["local_path"])
            if not observed_row or observed_row["sha256"] != file["sha256"] or observed_row["selected_for_loader"] != "true":
                raise ValueError("File is not the observed loader selection: " + file["local_path"])
            seen_hashes[file["sha256"]].add(candidate["patient_id"])
            image_rows.append({
                "cohort": candidate["dataset"], "patient_id": candidate["patient_id"],
                "exam_id": candidate["exam_id"], "source_patient_id": candidate["source_patient_id"],
                "source_exam_id": candidate["source_exam_id"],
                "baseline_status": candidate["baseline_or_followup"],
                "primary_status": candidate["primary_or_recurrent"],
                "modality": modality, "image_path": file["local_path"],
                "mask_path": selected["segmentation"]["local_path"],
                "image_sha256": file["sha256"], "image_size_bytes": file["download_size_bytes"],
                "series_id": observed_row["series_id"],
                "scanner_make": source.get("Scanner Make", "unknown"),
                "scanner_model": source.get("Scanner Model", "unknown"),
                "scanner_strength_t": source.get("Scanner Strength", "unknown"),
                "source_metadata_sha256": candidate["source_sha256"],
                "source_release": observed_row["source_release"],
                "source_file_linkage": "unverified",
                "qc_status": "loader_passed;" + review_status,
                "split": "unassigned", "prior_debug_exposure": str(config_path.resolve() in debug_cases).lower(),
                "case_config": str(config_path.relative_to(ROOT)),
            })
    if used_configs != {p for p, _ in configs.values()}:
        raise ValueError("Orphan case configuration")
    duplicates = {h: sorted(p) for h, p in seen_hashes.items() if len(p) > 1}
    if duplicates:
        raise ValueError("Identical selected file bytes occur across patients: " + str(duplicates))
    return image_rows, target_rows, {
        "status": "technical_inventory_only", "patients": len(patients),
        "selected_files": len(image_rows), "cohorts": dict(Counter(r["cohort"] for r in target_rows)),
        "hashes_verified": verify_hashes, "identical_file_cross_patient_duplicates": 0,
        "cross_cohort_identity_limit": "Deidentified IDs and file hashes cannot rule out the same patient across cohorts",
        "expert_review": ({**review_summary, "user_reports_all_15_pass": reported_pass,
                           "individual_checklists_attested": False} if review_summary is not None else
                          "overall pass reported by user; per-case decision JSON absent" if reported_pass
                          else "pending"),
        "source_release_linkage": "unverified", "splits": "unassigned",
        "prior_debug_cases": sorted({r["exam_id"] for r in image_rows if r["prior_debug_exposure"] == "true"}),
        "clinical_targets": "separate file; never use in self-supervised loader",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-hashes", action="store_true", help="Only check recorded hashes and file sizes")
    args = parser.parse_args()
    image_rows, target_rows, report = build(verify_hashes=not args.skip_hashes)
    base = ROOT / "data/manifests"
    write_csv(base / "imaging_inventory.csv", IMAGE_FIELDS, image_rows)
    write_csv(base / "evaluation_targets.csv", TARGET_FIELDS, target_rows)
    (ROOT / "reports/imaging_inventory.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
