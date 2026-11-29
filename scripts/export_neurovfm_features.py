#!/usr/bin/env python3
"""Export frozen or adapted NeuroVFM MRI and four-series patient features."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from imaging.ssl_baselines import select_cases, verify_case_hashes  # noqa: E402
from imaging.neurovfm_ssl import MODALITIES, MaskedJEPA, load_encoder, preprocess, sha256  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/utsw_full_neurovfm_ssl_v1.json")
    parser.add_argument("--split-file", type=Path, default=ROOT / "splits/utsw_full_v1.csv")
    parser.add_argument("--inventory", type=Path, default=ROOT / "data/manifests/utsw_full_imaging_inventory.csv")
    parser.add_argument("--weights", type=Path, default=ROOT / "external_models/full/neurovfm/pytorch_model.bin")
    parser.add_argument("--checkpoint", type=Path, help="Adapted latest.pt; omit for frozen reference")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-automated-qc", action="store_true")
    parser.add_argument("--max-patients", type=int, help="Limit output for an implementation smoke check")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    cases = select_cases(args.inventory, args.split_file, allow_automated_qc=args.allow_automated_qc)
    verify_case_hashes(cases)
    if args.max_patients is not None:
        if args.max_patients < 1:
            parser.error("--max-patients must be positive")
        cases = cases[:args.max_patients]
    device = torch.device("cuda" if config["device"] == "auto" and torch.cuda.is_available() else
                          "cpu" if config["device"] == "auto" else config["device"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        expected = {"config_sha256": sha256(args.config), "split_sha256": sha256(args.split_file),
                    "inventory_sha256": sha256(args.inventory), "encoder_sha256": sha256(args.weights)}
        if saved.get("checkpoint_type") != "neurovfm_masked_jepa_v1" or any(saved["fingerprints"].get(k) != v for k, v in expected.items()):
            raise ValueError("Checkpoint provenance does not match export inputs")
        if saved["fingerprints"]["allow_automated_qc"] != args.allow_automated_qc:
            raise ValueError("QC policy differs from training checkpoint")
        wrapper = MaskedJEPA(load_encoder(args.weights), config["trainable_blocks"])
        wrapper.load_state_dict(saved["model"], strict=True)
        encoder = wrapper.student.to(device).eval()
        source = "adapted_student"
    else:
        encoder = load_encoder(args.weights).to(device).eval()
        source = "frozen_reference"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    series_file = output / "series.jsonl"
    patient_file = output / "patients.jsonl"
    with series_file.open("w") as sf, patient_file.open("w") as pf, torch.inference_mode():
        for case in cases:
            vectors = []
            for modality in MODALITIES:
                tokens, coords = preprocess(case["paths"][modality], config["spacing"], config["max_shape"])
                feature = encoder(tokens.to(device), coords.to(device)).float().mean(0).cpu().numpy()
                if not np.isfinite(feature).all():
                    raise ValueError("Nonfinite feature: " + case["patient_id"] + "/" + modality)
                vectors.append(feature)
                sf.write(json.dumps({"patient_id": case["patient_id"], "exam_id": case["exam_id"],
                    "split": case["split"], "modality": modality, "image_sha256": case["hashes"][modality],
                    "feature": feature.tolist(), "token_count": len(tokens)}) + "\n")
            patient_vector = np.concatenate(vectors)
            pf.write(json.dumps({"patient_id": case["patient_id"], "exam_id": case["exam_id"],
                "split": case["split"], "feature": patient_vector.tolist()}) + "\n")
    provenance = {"schema_version": "neurovfm_features_v1", "source": source,
                  "encoder_weights_sha256": sha256(args.weights),
                  "checkpoint_sha256": sha256(args.checkpoint) if args.checkpoint else None,
                  "config_sha256": sha256(args.config), "split_sha256": sha256(args.split_file),
                  "inventory_sha256": sha256(args.inventory),
                  "series_dimension": 768, "patient_dimension": 3072,
                  "modality_order": list(MODALITIES),
                  "aggregation": "mean pool foreground patch tokens per series; concatenate four series",
                  "preprocessing": {"orientation": "RPI", "spacing_mm": config["spacing"],
                      "max_shape": config["max_shape"], "intensity": "0.5-99.5 percentile then NeuroVFM MRI mean/std",
                      "patch_foreground_fraction": 0.5},
                  "patients": len(cases), "partial_export": args.max_patients is not None,
                  "clinical_targets_used": False, "masks_used": False,
                  "automated_qc_without_expert_review_allowed": args.allow_automated_qc}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"patients": len(cases), "series": 4 * len(cases), "output": str(output), "source": source}))


if __name__ == "__main__":
    main()
