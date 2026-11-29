#!/usr/bin/env python3
"""Export UTSW patient-linked features from frozen or SSL-adapted BraT vision."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from brat_smoke import DEFAULT_WEIGHTS, ORDER, ROOT, digest, load_vision, prepare
from train_brat_ssl import tokens, validate_config

sys.path.insert(0, str(ROOT / "src"))
from imaging.ssl_baselines import select_cases, verify_case_hashes  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/utsw_full_brat_ssl_v1.json")
    parser.add_argument("--split-file", type=Path, default=ROOT / "splits/utsw_full_v1.csv")
    parser.add_argument("--inventory", type=Path, default=ROOT / "data/manifests/utsw_full_imaging_inventory.csv")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--checkpoint", type=Path, help="Adapted BraT latest.pt; omit for frozen original")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-automated-qc", action="store_true")
    parser.add_argument("--include-regions", action="store_true")
    parser.add_argument("--max-patients", type=int, help="For a clearly marked partial smoke export")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    validate_config(config)
    if args.max_patients is not None and args.max_patients < 1:
        parser.error("--max-patients must be positive")
    cases = select_cases(args.inventory, args.split_file, allow_automated_qc=args.allow_automated_qc)
    if args.max_patients is not None:
        cases = cases[:args.max_patients]
    verify_case_hashes(cases)
    checkpoint = None
    if args.checkpoint is not None:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        expected = {
            "config_sha256": digest(args.config), "split_sha256": digest(args.split_file),
            "inventory_sha256": digest(args.inventory), "pretrained_weights_sha256": digest(args.weights),
            "preprocessing_sha256": digest(ROOT / "scripts/brat_smoke.py"),
        }
        if checkpoint.get("model_name") != config["model"] or any(checkpoint.get(k) != v for k, v in expected.items()):
            raise ValueError("BraT adapted checkpoint does not match config, split, inventory, weights, or preprocessing")
        if checkpoint.get("allow_automated_qc") != args.allow_automated_qc:
            raise ValueError("BraT checkpoint QC policy differs from export")
        source = "adapted_student"
    else:
        source = "frozen_pretrained_reference"
    device_name = "cuda" if config["device"] == "auto" and torch.cuda.is_available() else "cpu" if config["device"] == "auto" else config["device"]
    device = torch.device(device_name)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_vision(args.weights.resolve())
    if checkpoint is not None:
        model.features.load_state_dict(checkpoint["encoder_state_dict"], strict=True)
    model = model.to(device).eval()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sample_fields = ("row", "cohort", "patient_id", "exam_id", "split", "qc_status", "prior_debug_exposure")
    samples, globals_, regions = [], [], []
    started = time.perf_counter()
    with torch.inference_mode():
        for index, case in enumerate(cases):
            image = prepare(case).unsqueeze(0).to(device)
            token = tokens(model.features(image)).float().cpu().squeeze(0)
            if token.shape != (64, 1664) or not torch.isfinite(token).all():
                raise ValueError("Invalid BraT feature tensor: " + case["exam_id"])
            global_feature = token.mean(dim=0).numpy().astype(np.float32)
            globals_.append(global_feature)
            if args.include_regions:
                regions.append(token.numpy().astype(np.float32))
            samples.append({"row": index, **{key: case[key] for key in sample_fields if key != "row"}})
            if (index + 1) % 10 == 0 or index + 1 == len(cases):
                print(f"BraT {source}: {index + 1}/{len(cases)} patients", flush=True)
    globals_array = np.stack(globals_)
    np.save(output / "global_features.npy", globals_array)
    with (output / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sample_fields)
        writer.writeheader()
        writer.writerows(samples)
    if args.include_regions:
        regions_array = np.stack(regions)
        np.save(output / "region_features.npy", regions_array)
        (output / "regions.json").write_text(json.dumps({
            "region_ids": [f"grid_{row}_{col}" for row in range(8) for col in range(8)],
            "definition": "8x8 grid after depth averaging of final DenseNet feature map",
            "native_space_mapping": "not established; these are not tumor compartments",
        }, indent=2) + "\n")
    schema = {
        "schema_version": "brat-utsw-ssl-v1", "source": source,
        "checkpoint_sha256": digest(args.checkpoint) if args.checkpoint else None,
        "checkpoint_epoch": checkpoint["epoch"] + 1 if checkpoint else None,
        "pretrained_weights_sha256": digest(args.weights),
        "config_sha256": digest(args.config), "split_sha256": digest(args.split_file),
        "inventory_sha256": digest(args.inventory),
        "modality_order": list(ORDER), "input_size": config["input_size"],
        "preprocessing": "scripts/brat_smoke.py:prepare; 1 mm spacing, SAR, 32x256x256 resize, channel-wise intensity processing",
        "preprocessing_sha256": digest(ROOT / "scripts/brat_smoke.py"),
        "global_features": {"file": "global_features.npy", "shape": list(globals_array.shape),
                            "dtype": "float32", "method": "mean of 64 BraT visual tokens"},
        "region_features": {"file": "region_features.npy", "shape": list(regions_array.shape),
                            "dtype": "float32"} if args.include_regions else None,
        "samples": "samples.csv", "partial_export": args.max_patients is not None,
        "train_patient_ids": checkpoint["train_patient_ids"] if checkpoint else None,
        "clinical_targets_used_in_local_adaptation": False, "masks_used_in_local_adaptation": False,
        "pretraining_patient_overlap_with_UTSW": "unverified",
        "automated_qc_without_expert_review_allowed": args.allow_automated_qc,
    }
    (output / "feature_schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    result = {"status": "complete", "source": source, "patients": len(cases),
              "global_shape": list(globals_array.shape), "elapsed_seconds": time.perf_counter() - started}
    (output / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
