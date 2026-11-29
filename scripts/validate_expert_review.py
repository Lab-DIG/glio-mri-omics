#!/usr/bin/env python3
"""Check exported expert decisions against the current 15-case image bundle."""
import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CHECKS = ("identity", "all_sequences", "three_planes", "registration", "mask", "artifacts")
DECISIONS = {"pass", "needs_review", "exclude"}


def audit(manifest, document):
    cases = {c["id"]: c for c in manifest["cases"]}
    reviews = document.get("reviews", {})
    if not isinstance(reviews, dict):
        raise ValueError("reviews must be an object")
    missing = sorted(set(cases) - set(reviews))
    unknown = sorted(set(reviews) - set(cases))
    stale = []
    invalid = []
    counts = {key: 0 for key in DECISIONS}
    for case_id in sorted(set(cases) & set(reviews)):
        case, review = cases[case_id], reviews[case_id]
        if not isinstance(review, dict) or review.get("case_id") != case_id or review.get("decision") not in DECISIONS or not str(review.get("reviewer", "")).strip():
            invalid.append(case_id)
            continue
        expected = {k: v["sha256"] for k, v in case["selected_files"].items()}
        if review.get("selected_file_sha256") != expected or review.get("review_asset_sha256") != case["asset_sha256"]:
            stale.append(case_id)
            continue
        check_values = review.get("checks")
        if review["decision"] == "pass" and (not isinstance(check_values, dict) or not all(check_values.get(k) is True for k in CHECKS)):
            invalid.append(case_id)
            continue
        if review["decision"] in {"needs_review", "exclude"} and not str(review.get("notes", "")).strip():
            invalid.append(case_id)
            continue
        counts[review["decision"]] += 1
    complete = not (missing or unknown or stale or invalid)
    return {"case_count": len(cases), "decisions": counts, "missing": missing,
            "unknown": unknown, "stale_input_hashes": stale, "invalid": invalid,
            "review_complete": complete,
            "all_passed": complete and counts["pass"] == len(cases)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", default="reports/expert_review.json")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "outputs/review/manifest.json").read_text())
    path = Path(args.review)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        parser.error("Expert review file not found: " + str(path))
    result = audit(manifest, json.loads(path.read_text()))
    print(json.dumps(result, indent=2))
    return 0 if result["all_passed"] else 2


if __name__ == "__main__":
    sys.exit(main())
