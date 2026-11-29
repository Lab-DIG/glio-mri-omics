#!/usr/bin/env python3
"""Serve the local expert review page and save decisions to reports/.

Run from the repository root: python3 scripts/serve_review.py
Only binds to 127.0.0.1. No source NIfTI bytes are modified.
"""
import argparse
import datetime as dt
import json
import os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "outputs/review"
REVIEWS = ROOT / "reports/expert_review.json"
CHECKS = ("identity", "all_sequences", "three_planes", "registration", "mask", "artifacts")
DECISIONS = {"pass", "needs_review", "exclude"}


def manifest_cases():
    manifest = json.loads((WEB / "manifest.json").read_text())
    return {case["id"]: case for case in manifest["cases"]}


def read_reviews():
    if REVIEWS.exists():
        return json.loads(REVIEWS.read_text())
    return {"schema_version": 1, "reviews": {}}


def validate_review(data, cases):
    if not isinstance(data, dict):
        raise ValueError("Review body must be an object")
    case_id = data.get("case_id")
    if case_id not in cases:
        raise ValueError("Unknown case ID")
    decision = data.get("decision")
    if decision not in DECISIONS:
        raise ValueError("Choose Pass, Needs review, or Exclude")
    reviewer = str(data.get("reviewer", "")).strip()
    if not reviewer or len(reviewer) > 120:
        raise ValueError("Enter your name (up to 120 characters)")
    notes = str(data.get("notes", "")).strip()
    if len(notes) > 4000:
        raise ValueError("Notes are too long")
    if decision in {"needs_review", "exclude"} and not notes:
        raise ValueError("Explain what needs review or why the case is excluded")
    supplied_checks = data.get("checks")
    if not isinstance(supplied_checks, dict):
        raise ValueError("Review checklist is required")
    checks = {key: supplied_checks.get(key) is True for key in CHECKS}
    if decision == "pass" and not all(checks.values()):
        raise ValueError("Complete every review check before marking Pass")
    case = cases[case_id]
    return {
        "case_id": case_id, "decision": decision, "reviewer": reviewer,
        "reviewed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "checks": checks, "notes": notes,
        "selected_file_sha256": {k: v["sha256"] for k, v in case["selected_files"].items()},
        "review_asset_sha256": case["asset_sha256"],
        "mask_variant": case["mask_variant"],
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def _json(self, status, body):
        payload = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if urlparse(self.path).path == "/api/reviews":
            return self._json(200, read_reviews())
        return super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path != "/api/reviews":
            return self._json(404, {"error": "Not found"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size < 1 or size > 32768:
                raise ValueError("Invalid review size")
            data = json.loads(self.rfile.read(size))
            review = validate_review(data, manifest_cases())
            document = read_reviews()
            document["reviews"][review["case_id"]] = review
            REVIEWS.parent.mkdir(parents=True, exist_ok=True)
            temp = REVIEWS.with_suffix(".json.tmp")
            temp.write_text(json.dumps(document, indent=2) + "\n")
            os.replace(temp, REVIEWS)
            self._json(200, {"saved": review})
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            self._json(400, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not (WEB / "manifest.json").exists() or not (WEB / "index.html").exists():
        parser.error("Run python3 scripts/build_review.py first")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print("Review page: http://127.0.0.1:%d/" % args.port, flush=True)
    print("Decisions saved to:", REVIEWS, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
