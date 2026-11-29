#!/usr/bin/env python3
"""Extract one exploratory brat vision-backbone embedding from four MRI volumes.

Run with a Python environment containing torch, MONAI, nibabel and numpy.
This uses brat's published four-modality preprocessing and its DenseNet-169
vision weights. It does not load the Q-Former or adapt/train the encoder.
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from monai.networks.nets import DenseNet169
from monai.transforms import (
    Compose, ConcatItemsd, EnsureChannelFirstd, LoadImaged,
    NormalizeIntensityd, Orientationd, Resized, ScaleIntensityd, Spacingd,
)


ROOT = Path(__file__).resolve().parents[1]
ORDER = ("t1ce", "t1", "t2", "flair")
DEFAULT_WEIGHTS = ROOT / "external_models/full/brat/brat_4m_densenet169.bin"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_vision(weights):
    # weights_only prevents arbitrary checkpoint objects from being unpickled.
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("Expected a brat state dictionary")
    first = state.get("visual_encoder.densenet.features.conv0.weight")
    if first is None or tuple(first.shape) != (64, 4, 7, 7, 7):
        raise ValueError("Checkpoint is not the four-channel brat DenseNet-169 model")
    visual = {key.removeprefix("visual_encoder.densenet."): value
              for key, value in state.items()
              if key.startswith("visual_encoder.densenet.")}
    model = DenseNet169(spatial_dims=3, in_channels=4, out_channels=1)
    model.load_state_dict(visual, strict=True)
    model.eval()
    del state, visual
    return model


def prepare(case):
    paths = case["paths"]
    if any(k not in paths for k in ORDER):
        raise ValueError("Case must contain T1ce, T1, T2 and FLAIR")
    inputs = {key: str((ROOT / paths[key]).resolve()) for key in ORDER}
    for path in inputs.values():
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    reference = nib.load(inputs[ORDER[0]])
    for key in ORDER[1:]:
        other = nib.load(inputs[key])
        if other.shape != reference.shape or not np.allclose(
            other.affine, reference.affine, atol=1e-4, rtol=0
        ):
            raise ValueError(f"Sequence geometry mismatch: {key}")
    # Match the transform order in the upstream brat README. The four input
    # channels are kept separate until spatial transforms have completed.
    transforms = Compose([
        LoadImaged(keys=ORDER),
        EnsureChannelFirstd(keys=ORDER, channel_dim="no_channel"),
        Spacingd(keys=ORDER, pixdim=(1, 1, 1), mode="bilinear"),
        Orientationd(keys=ORDER, axcodes="SAR"),
        Resized(keys=ORDER, spatial_size=(32, 256, 256)),
        ConcatItemsd(keys=ORDER, name="image", dim=0),
        NormalizeIntensityd(keys="image", channel_wise=True, nonzero=True),
        ScaleIntensityd(keys="image", channel_wise=True, maxv=1.0),
    ])
    image = transforms(inputs)["image"]
    image = torch.as_tensor(np.asarray(image), dtype=torch.float32)
    if image.shape != (4, 32, 256, 256) or not torch.isfinite(image).all():
        raise ValueError(f"Unexpected preprocessed image: {tuple(image.shape)}")
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="Case JSON with four structural paths")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/features/brat_smoke")
    parser.add_argument("--preflight", action="store_true", help="Validate weights without MRI inference")
    args = parser.parse_args()
    case_path = Path(args.case).resolve()
    weights = args.weights.resolve()
    start = time.perf_counter()
    model = load_vision(weights)
    report = {
        "status": "checkpoint_validated", "checkpoint_sha256": digest(weights),
        "checkpoint_path": str(weights), "source_commit": "e4d0bc5a7e390ab142f670ecddb594972b2c012e",
        "model": "brat multimodal DenseNet-169 vision backbone", "feature_method": "mean over depth, flatten spatial tokens, mean pool tokens",
        "modality_order": list(ORDER), "input_shape": [1, 4, 32, 256, 256],
        "preprocessing": "upstream brat README: spacing 1mm, SAR, resize 32x256x256, per-channel nonzero normalize, per-channel scale to max 1",
        "case": str(case_path), "torch": torch.__version__,
        "monai": __import__("monai").__version__, "device": "cpu",
        "expert_review_status": "pending; exploratory output only",
    }
    if args.preflight:
        print(json.dumps(report, indent=2))
        return
    case = json.loads(case_path.read_text())
    image = prepare(case)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with torch.inference_mode():
        features = model.features(image.unsqueeze(0))
        features = F.leaky_relu(features.mean(dim=2, keepdim=True))
        tokens = features.flatten(start_dim=2).transpose(1, 2)
        pooled = tokens.mean(dim=1).cpu().numpy().astype(np.float32)
    if not np.isfinite(pooled).all():
        raise ValueError("Nonfinite brat features")
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "global_feature.npy", pooled)
    report.update(status="completed", global_shape=list(pooled.shape),
                  token_shape=list(tokens.shape), elapsed_seconds=time.perf_counter() - start,
                  global_feature_file="global_feature.npy")
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    sys.exit(main())
