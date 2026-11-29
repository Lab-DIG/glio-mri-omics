#!/usr/bin/env python3
"""Export frozen brat vision features for the fixed 15-case technical sample.

This is exploratory reference extraction. It never reads clinical targets,
changes weights, or assigns a training split.
"""
import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from brat_smoke import DEFAULT_WEIGHTS, ORDER, ROOT, digest, load_vision, prepare


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/features/brat_reference")
    args = parser.parse_args()
    start = time.perf_counter()
    rows = read_csv(ROOT / "data/manifests/imaging_inventory.csv")
    inventory_report = json.loads((ROOT / "reports/imaging_inventory.json").read_text())
    by_exam = defaultdict(list)
    for row in rows:
        by_exam[row["exam_id"]].append(row)
    if len(rows) != 75 or len(by_exam) != 15:
        raise ValueError("Expected the fixed 15-case technical inventory")
    if len({r["patient_id"] for r in rows}) != 15:
        raise ValueError("Repeated patient in technical inventory")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_vision(args.weights.resolve()).eval()
    samples, globals_, regions = [], [], []
    for exam_id in sorted(by_exam):
        group = by_exam[exam_id]
        indexed = {r["modality"]: r for r in group}
        if len(indexed) != 5 or set(indexed) != set(ORDER) | {"segmentation"}:
            raise ValueError("Incomplete or duplicate modalities: " + exam_id)
        config_path = ROOT / group[0]["case_config"]
        if any(r["case_config"] != group[0]["case_config"] for r in group):
            raise ValueError("Multiple case configs: " + exam_id)
        case = json.loads(config_path.read_text())
        if any(case["paths"][m] != indexed[m]["image_path"] for m in ORDER):
            raise ValueError("Config and inventory paths disagree: " + exam_id)
        for modality in ORDER:
            path = ROOT / indexed[modality]["image_path"]
            if digest(path) != indexed[modality]["image_sha256"]:
                raise ValueError("Changed MRI file: " + str(path))
        with torch.inference_mode():
            feature_map = model.features(prepare(case).unsqueeze(0))
            token = F.leaky_relu(feature_map.mean(dim=2, keepdim=True))
            token = token.flatten(start_dim=2).transpose(1, 2)
            global_ = token.mean(dim=1)
            token = token.squeeze(0).cpu().numpy().astype(np.float32)
            global_ = global_.squeeze(0).cpu().numpy().astype(np.float32)
        if token.shape != (64, 1664) or global_.shape != (1664,) or not (np.isfinite(token).all() and np.isfinite(global_).all()):
            raise ValueError("Invalid brat feature tensor: " + exam_id)
        hashes = [indexed[m]["image_sha256"] for m in ORDER]
        samples.append({
            "row": len(samples), "cohort": group[0]["cohort"],
            "patient_id": group[0]["patient_id"], "exam_id": exam_id,
            "split": group[0]["split"], "qc_status": group[0]["qc_status"],
            "prior_debug_exposure": group[0]["prior_debug_exposure"],
            "case_config": group[0]["case_config"],
            "input_sha256_bundle": hashlib.sha256("\n".join(hashes).encode()).hexdigest(),
        })
        globals_.append(global_)
        regions.append(token)
        print(f"{len(samples):02d}/15 {exam_id}", flush=True)
    global_array = np.stack(globals_)
    region_array = np.stack(regions)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "global_features.npy", global_array)
    np.save(output / "region_features.npy", region_array)
    write_csv(output / "samples.csv", samples, list(samples[0]))
    (output / "regions.json").write_text(json.dumps({
        "count": 64, "order": "row-major 8x8 spatial grid after averaging DenseNet output over depth",
        "region_ids": [f"grid_{row}_{col}" for row in range(8) for col in range(8)],
        "definition": "coarse preprocessed image-grid tokens; not tumor compartments or native-space coordinates",
        "missing_region_policy": "none for complete four-sequence cases; no zero-filled absent channels",
    }, indent=2) + "\n")
    schema = {
        "schema_version": "brat-vision-reference-v0.1", "status": "exploratory_frozen_reference",
        "encoder": "brat 4-channel DenseNet-169 vision backbone, no Q-Former",
        "checkpoint_sha256": digest(args.weights.resolve()),
        "source_commit": "e4d0bc5a7e390ab142f670ecddb594972b2c012e",
        "adapted": False, "modality_order": list(ORDER),
        "preprocessing": "Spacing 1mm; SAR; resize [32,256,256]; channel-wise nonzero normalize; channel-wise scale max 1",
        "preprocessing_implementation": "scripts/brat_smoke.py:prepare",
        "preprocessing_code_sha256": digest(ROOT / "scripts/brat_smoke.py"),
        "global_features": {"file": "global_features.npy", "shape": list(global_array.shape), "dtype": "float32", "method": "mean of 64 spatial tokens"},
        "region_features": {"file": "region_features.npy", "shape": list(region_array.shape), "dtype": "float32", "method": "LeakyReLU DenseNet features averaged over depth"},
        "samples": "samples.csv", "regions": "regions.json",
        "clinical_targets_used": False, "masks_used": False,
        "expert_review": inventory_report["expert_review"],
        "source_release_linkage": inventory_report["source_release_linkage"],
        "splits": inventory_report["splits"],
        "torch": torch.__version__, "monai": __import__("monai").__version__, "device": "cpu",
    }
    (output / "feature_schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    run = {"status": "completed", "case_count": len(samples), "elapsed_seconds": time.perf_counter() - start,
           "global_feature_variance_mean": float(global_array.var(axis=0).mean()),
           "global_feature_norm_min": float(np.linalg.norm(global_array, axis=1).min()),
           "global_feature_norm_max": float(np.linalg.norm(global_array, axis=1).max()),
           "feature_schema": "feature_schema.json"}
    (output / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
