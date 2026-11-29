#!/usr/bin/env python3
"""Run NeuroVFM encoder inference from a standalone model handoff."""
import argparse
import json
from pathlib import Path

import torch

from neurovfm_ssl import MODALITIES, load_encoder, preprocess, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="One MRI series; returns a 768-dimensional vector")
    for modality in MODALITIES:
        parser.add_argument("--" + modality, type=Path, help="Four-series patient input")
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parent / "model/pytorch_model.bin")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "preprocessing.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, help="JSON result path; prints to stdout if omitted")
    args = parser.parse_args()
    provided = {m: getattr(args, m) for m in MODALITIES}
    if (args.image is None) == all(p is None for p in provided.values()):
        parser.error("Provide --image or all four of --t1, --t1ce, --t2, --flair")
    if args.image is not None and any(provided.values()):
        parser.error("Use either --image or all four series")
    if args.image is None and not all(provided.values()):
        parser.error("A patient feature needs all four series")
    config = json.loads(args.config.read_text())
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = load_encoder(args.weights).to(device).eval()
    paths = {"image": args.image} if args.image else provided
    features, token_counts = {}, {}
    with torch.inference_mode():
        for name, path in paths.items():
            tokens, coords = preprocess(path, config["spacing"], config["max_shape"])
            vector = model(tokens.to(device), coords.to(device)).float().mean(0).cpu()
            if not torch.isfinite(vector).all():
                raise ValueError(f"Nonfinite embedding: {path}")
            features[name] = vector.tolist()
            token_counts[name] = len(tokens)
    feature = features["image"] if args.image else sum((features[m] for m in MODALITIES), [])
    result = {"schema_version": "neurovfm_inference_v1", "dimension": len(feature),
              "feature": feature, "token_counts": token_counts,
              "modality_order": list(MODALITIES) if args.image is None else None,
              "weights_sha256": sha256(args.weights), "preprocessing": config}
    output = json.dumps(result) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
        print(json.dumps({"output": str(args.output), "dimension": len(feature), "token_counts": token_counts}))
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
