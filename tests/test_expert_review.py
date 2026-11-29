"""Review decisions must be deliberate and tied to the inspected inputs."""
import importlib.util
from pathlib import Path

import pytest


MODULE = Path(__file__).resolve().parents[1] / "scripts/serve_review.py"
SPEC = importlib.util.spec_from_file_location("serve_review", MODULE)
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)
VALIDATOR = Path(__file__).resolve().parents[1] / "scripts/validate_expert_review.py"
VALIDATOR_SPEC = importlib.util.spec_from_file_location("validate_expert_review", VALIDATOR)
validator = importlib.util.module_from_spec(VALIDATOR_SPEC)
VALIDATOR_SPEC.loader.exec_module(validator)


def sample():
    case_id = "cohort:case"
    cases = {case_id: {
        "selected_files": {"t1": {"sha256": "a" * 64}, "segmentation": {"sha256": "b" * 64}},
        "asset_sha256": "c" * 64,
        "mask_variant": "automatic",
    }}
    body = {
        "case_id": case_id,
        "reviewer": "Expert Reviewer",
        "decision": "pass",
        "checks": {key: True for key in review.CHECKS},
        "notes": "Reviewed all planes and sequences.",
    }
    return cases, body


def test_pass_requires_every_check_and_keeps_input_hashes():
    cases, body = sample()
    body["checks"]["mask"] = False
    with pytest.raises(ValueError, match="Complete every review check"):
        review.validate_review(body, cases)
    body["checks"]["mask"] = True
    saved = review.validate_review(body, cases)
    assert saved["decision"] == "pass"
    assert saved["selected_file_sha256"] == {
        name: info["sha256"] for name, info in cases[body["case_id"]]["selected_files"].items()
    }
    assert saved["review_asset_sha256"] == cases[body["case_id"]]["asset_sha256"]


def test_follow_up_requires_reason_and_known_case():
    cases, body = sample()
    body["decision"] = "needs_review"
    body["notes"] = ""
    with pytest.raises(ValueError, match="Explain"):
        review.validate_review(body, cases)
    body["notes"] = "Mask border needs another look."
    assert review.validate_review(body, cases)["decision"] == "needs_review"
    body["case_id"] = "unknown:case"
    with pytest.raises(ValueError, match="Unknown case"):
        review.validate_review(body, cases)


def test_export_gate_rejects_stale_hashes_and_incomplete_pass():
    cases, body = sample()
    saved = review.validate_review(body, cases)
    manifest = {"cases": [dict(id=body["case_id"], **cases[body["case_id"]])]}
    document = {"reviews": {body["case_id"]: saved}}
    assert validator.audit(manifest, document)["all_passed"]
    saved["selected_file_sha256"]["t1"] = "changed"
    result = validator.audit(manifest, document)
    assert not result["all_passed"]
    assert result["stale_input_hashes"] == [body["case_id"]]
