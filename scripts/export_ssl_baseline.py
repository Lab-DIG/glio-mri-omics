#!/usr/bin/env python3
"""Export global and coarse spatial features from a trained SSL baseline."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from imaging.ssl_baselines import MRIDataset, make_model, select_cases, verify_case_hashes
from train_ssl_baseline import validate_config


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, default=ROOT / "data/manifests/imaging_inventory.csv")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-automated-qc", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    validate_config(config)
    cases = select_cases(args.inventory, args.split_file, allow_automated_qc=args.allow_automated_qc)
    verify_case_hashes(cases)
    fingerprint = {"config_sha256": digest(args.config), "split_sha256": digest(args.split_file),
                   "inventory_sha256": digest(args.inventory),
                   "ssl_implementation_sha256": digest(ROOT / "src/imaging/ssl_baselines.py"),
                   "training_implementation_sha256": digest(ROOT / "scripts/train_ssl_baseline.py"),
                   "allow_automated_qc": args.allow_automated_qc}
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("model_name") != config["model"] or any(checkpoint.get(k) != v for k, v in fingerprint.items()):
        raise ValueError("Checkpoint does not match model, config, split or inventory")
    model = make_model(config["model"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    loader = DataLoader(MRIDataset(cases, config["input_size"]), batch_size=1, shuffle=False, num_workers=0)
    globals_, regions = [], []
    with torch.inference_mode():
        for image in loader:
            global_feature, spatial = model.encode(image)
            region = F.adaptive_avg_pool3d(spatial, (2, 2, 2)).flatten(start_dim=2).transpose(1, 2)
            globals_.append(global_feature.squeeze(0).numpy().astype(np.float32))
            regions.append(region.squeeze(0).numpy().astype(np.float32))
    global_array, region_array = np.stack(globals_), np.stack(regions)
    if not np.isfinite(global_array).all() or not np.isfinite(region_array).all():
        raise ValueError("Nonfinite exported embeddings")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "global_features.npy", global_array)
    np.save(output / "region_features.npy", region_array)
    sample_fields = ("row", "cohort", "patient_id", "exam_id", "split", "qc_status", "prior_debug_exposure")
    with (output / "samples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sample_fields)
        writer.writeheader()
        for index, case in enumerate(cases):
            writer.writerow({"row": index, **{key: case[key] for key in sample_fields if key != "row"}})
    (output / "regions.json").write_text(json.dumps({
        "region_ids": [f"grid_{i}_{j}_{k}" for i in range(2) for j in range(2) for k in range(2)],
        "definition": "adaptive 2x2x2 pooling of final encoder feature map in resized MRI coordinates",
        "native_space_mapping": "not established; coarse grid is not a tumor compartment",
        "missing_region_policy": "none for complete four-sequence cases",
    }, indent=2) + "\n")
    schema = {
        "schema_version": "ssl-baseline-v0.1", "model": config["model"],
        "checkpoint_sha256": digest(args.checkpoint), "checkpoint_epoch": checkpoint["epoch"] + 1,
        "trained": True, "pretrained_foundation_weights": False,
        "input_size": config["input_size"], "modality_order": ["t1", "t1ce", "t2", "flair"],
        "preprocessing": checkpoint["preprocessing"],
        "preprocessing_code_sha256": digest(ROOT / "src/imaging/ssl_baselines.py"),
        "global_features": {"file": "global_features.npy", "shape": list(global_array.shape), "dtype": "float32", "method": "mean pool final encoder map"},
        "region_features": {"file": "region_features.npy", "shape": list(region_array.shape), "dtype": "float32", "method": "adaptive 2x2x2 pool final encoder map"},
        "samples": "samples.csv", "regions": "regions.json", "fingerprints": fingerprint,
        "train_patient_ids": checkpoint["train_patient_ids"],
        "clinical_targets_used": False, "masks_used": False,
    }
    (output / "feature_schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    print(json.dumps({"status": "complete", "model": config["model"],
                      "patients": len(cases), "global_shape": list(global_array.shape),
                      "region_shape": list(region_array.shape)}, indent=2))


if __name__ == "__main__":
    main()
