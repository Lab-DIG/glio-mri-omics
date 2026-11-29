#!/usr/bin/env python3
"""Refresh the ResNet handoff with epoch 5 and a seed-42 random reference."""
import json
import re
from pathlib import Path

import torch

from package_encoder_handoff import BASELINE_CODE, OUTPUT, ROOT, SPLIT, archive, baseline, make_model, sha256


def untrained_reference():
    config = ROOT / "configs/utsw_full_resnet18_vicreg_v1.json"
    seed = json.loads(config.read_text())["seed"]
    torch.manual_seed(seed)
    model = make_model("resnet18_vicreg")
    state = {key: value.cpu() for key, value in model.encoder.state_dict().items()}
    make_model("resnet18_vicreg").encoder.load_state_dict(state, strict=True)
    name = "resnet18_vicreg_untrained_seed42"
    metadata = {
        "title": "ResNet-18 VICReg untrained seed-42 reference",
        "status": "UNTRAINED random initialization; negative control",
        "interpretation": "The encoder is freshly initialized from the same seed and constructor "
                          "used before the UTSW VICReg training run. It has never seen MRI data. "
                          "Evaluate it on the same patient split as a random-feature control; "
                          "do not describe it as pretrained or adapted.",
        "model": "resnet18_vicreg", "checkpoint_epoch": 0, "embedding_dimension": 512,
        "random_seed": seed, "input_shape": [4, 64, 64, 48],
        "modality_order": ["t1", "t1ce", "t2", "flair"],
        "feature_method": "model.encode(x)[0], global mean over encoder feature map",
        "config_sha256": sha256(config), "split_sha256": sha256(SPLIT),
        "MRI_training_patients": 0, "clinical_targets_used_in_encoder_training": False,
        "masks_used_in_encoder_training": False, "pretrained_foundation_weights": False,
    }
    example = (
        "import sys, torch\n"
        "sys.path.insert(0, 'src')\n"
        "from imaging.ssl_baselines import make_model, preprocess\n"
        "model = make_model('resnet18_vicreg')\n"
        "model.encoder.load_state_dict(torch.load('encoder.pt', map_location='cpu', weights_only=True), strict=True)\n"
        "model.eval()\n"
        "paths = {'t1': 'T1.nii.gz', 't1ce': 'T1ce.nii.gz', 't2': 'T2.nii.gz', 'flair': 'FLAIR.nii.gz'}\n"
        "with torch.inference_mode():\n"
        "    feature, _ = model.encode(preprocess(paths, [64, 64, 48]).unsqueeze(0))\n"
        "assert feature.shape == (1, 512)"
    )
    return archive(name, state, metadata, BASELINE_CODE + [config, SPLIT], example)


def main():
    trained = baseline(
        "utsw_resnet18_vicreg_epoch5", "resnet18_vicreg", 5, 512,
        ROOT / "configs/utsw_full_resnet18_vicreg_v1.json",
        ROOT / "outputs/models/utsw_resnet18_vicreg_gpu_v1/latest.pt",
        ROOT / "outputs/models/utsw_resnet18_vicreg_gpu_v1/history.json",
    )
    untrained = untrained_reference()
    old = OUTPUT / "utsw_resnet18_vicreg_epoch3.zip"
    if old.exists():
        old.unlink()
    index = OUTPUT / "INDEX.md"
    content = index.read_text()
    content = re.sub(
        r"^\| `(?:utsw_resnet18_vicreg_epoch\d+|resnet18_vicreg_untrained_seed42)\.zip` \|.*\n",
        "", content, flags=re.MULTILINE,
    )
    marker = "|---|---|\n"
    if marker not in content:
        raise ValueError("Handoff index table header is missing")
    rows = (
        "| `utsw_resnet18_vicreg_epoch5.zip` | Full UTSW VICReg baseline, 500 train / 125 validation, epoch 5 |\n"
        "| `resnet18_vicreg_untrained_seed42.zip` | Seed-42 random initialization; no MRI training |\n"
    )
    content = content.replace(marker, marker + rows, 1)
    temporary = index.with_suffix(".md.tmp")
    temporary.write_text(content)
    temporary.replace(index)
    checksums = OUTPUT / "SHA256SUMS.txt"
    lines = [f"{sha256(path)}  {path.name}\n" for path in sorted(OUTPUT.glob("*.zip"))]
    temporary = checksums.with_suffix(".txt.tmp")
    temporary.write_text("".join(lines))
    temporary.replace(checksums)
    print(f"Updated ResNet ZIPs: {trained.name}, {untrained.name}", flush=True)


if __name__ == "__main__":
    main()
