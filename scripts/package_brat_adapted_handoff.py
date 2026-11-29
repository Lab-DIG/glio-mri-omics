#!/usr/bin/env python3
"""Package the completed five-epoch BraT UTSW visual encoder for inference."""
import json

import torch

from brat_smoke import load_vision
from package_encoder_handoff import OUTPUT, ROOT, SPLIT, archive, sha256


def main():
    config_path = ROOT / "configs/utsw_full_brat_ssl_v1.json"
    history_path = ROOT / "outputs/models/utsw_brat_ssl_v1/history.json"
    checkpoint_path = ROOT / "outputs/models/utsw_brat_ssl_v1/latest.pt"
    pretrained_path = ROOT / "external_models/full/brat/brat_4m_densenet169.bin"
    inventory_path = ROOT / "data/manifests/utsw_full_imaging_inventory.csv"
    preprocessing_path = ROOT / "scripts/brat_smoke.py"
    training_path = ROOT / "scripts/train_brat_ssl.py"
    selection_path = ROOT / "src/imaging/ssl_baselines.py"

    config = json.loads(config_path.read_text())
    history = json.loads(history_path.read_text())
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    expected = {
        "config_sha256": sha256(config_path),
        "split_sha256": sha256(SPLIT),
        "inventory_sha256": sha256(inventory_path),
        "pretrained_weights_sha256": sha256(pretrained_path),
        "preprocessing_sha256": sha256(preprocessing_path),
        "training_implementation_sha256": sha256(training_path),
        "selection_implementation_sha256": sha256(selection_path),
    }
    if checkpoint.get("model_name") != config["model"] or any(
        checkpoint.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("BraT checkpoint does not match its source files")
    if checkpoint.get("epoch") != 4 or checkpoint.get("experimental_smoke") is not False:
        raise ValueError("Expected the full five-epoch BraT checkpoint")
    if checkpoint.get("execution_device") != "cuda" or not checkpoint.get("allow_automated_qc"):
        raise ValueError("Unexpected BraT execution or QC policy")
    if len(checkpoint["train_patient_ids"]) != 500 or len(checkpoint["validation_patient_ids"]) != 125:
        raise ValueError("Unexpected BraT patient counts")
    if (history.get("status") != "complete" or history.get("experimental_smoke") is not False
            or history.get("train_patients") != 500 or history.get("validation_patients") != 125
            or len(history.get("epochs", [])) != 5 or history["epochs"] != checkpoint["history"]):
        raise ValueError("BraT history is incomplete or does not match the checkpoint")

    model = load_vision(pretrained_path)
    original_tail = {
        key: value.clone() for key, value in model.features.state_dict().items()
        if key.startswith(("denseblock4.", "norm5."))
    }
    model.features.load_state_dict(checkpoint["encoder_state_dict"], strict=True)
    if not any(
        not torch.equal(value, model.features.state_dict()[key])
        for key, value in original_tail.items()
    ):
        raise ValueError("Adapted BraT tail is identical to the pretrained reference")
    state = {key: value.cpu() for key, value in model.state_dict().items()}
    metadata = {
        "title": "BraT UTSW adapted visual encoder, epoch 5",
        "status": "full UTSW image-only self-supervised adaptation",
        "interpretation": "The released BraT DenseNet-169 visual encoder was adapted on 500 UTSW "
                          "training patients using a frozen clean-view teacher and an augmented student. "
                          "Validation used 125 held-out UTSW patients. Genetic alignment and downstream "
                          "prediction have not yet been evaluated. Upstream CC BY-NC-SA 4.0 license applies.",
        "model": config["model"],
        "checkpoint_epoch": 5,
        "embedding_dimension": 1664,
        "input_shape": [4, *config["input_size"]],
        "modality_order": config["modality_order"],
        "feature_method": "mean depth, leaky ReLU, then mean over 64 spatial tokens",
        "preprocessing": checkpoint["preprocessing"],
        "objective": checkpoint["objective"],
        "trainable_scope": checkpoint["trainable_scope"],
        "source_checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "source_checkpoint_sha256": sha256(checkpoint_path),
        "source_pretrained_weights_sha256": expected["pretrained_weights_sha256"],
        "source_history": str(history_path.relative_to(ROOT)),
        "validation_loss_history": [
            {"epoch": row["epoch"], "loss": row["validation_loss"]}
            for row in history["epochs"]
        ],
        "epoch_5_validation_feature_std_mean": history["epochs"][-1]["feature_std_mean"],
        "epoch_5_validation_pairwise_cosine_mean": history["epochs"][-1]["pairwise_cosine_mean"],
        "train_patients": 500,
        "validation_patients": 125,
        "split_sha256": expected["split_sha256"],
        "inventory_sha256": expected["inventory_sha256"],
        "automated_qc_without_individual_expert_review": True,
        "clinical_targets_used_in_local_adaptation": False,
        "masks_used_in_local_adaptation": False,
        "pretraining_patient_overlap_with_UTSW": "unverified",
    }
    example = (
        "import torch\n"
        "import torch.nn.functional as F\n"
        "from monai.networks.nets import DenseNet169\n"
        "from scripts.brat_smoke import prepare\n"
        "model = DenseNet169(spatial_dims=3, in_channels=4, out_channels=1)\n"
        "model.load_state_dict(torch.load('encoder.pt', map_location='cpu', weights_only=True), strict=True)\n"
        "model.eval()\n"
        "case = {'paths': {'t1ce': 'T1ce.nii.gz', 't1': 'T1.nii.gz', 't2': 'T2.nii.gz', 'flair': 'FLAIR.nii.gz'}}\n"
        "image = prepare(case)\n"
        "with torch.inference_mode():\n"
        "    features = F.leaky_relu(model.features(image.unsqueeze(0)).mean(dim=2, keepdim=True))\n"
        "    embedding = features.flatten(start_dim=2).mean(dim=2)\n"
        "assert embedding.shape == (1, 1664)"
    )
    files = [
        preprocessing_path, training_path, selection_path,
        ROOT / "src/imaging/__init__.py", ROOT / "src/imaging/volumes.py",
        config_path, history_path, SPLIT,
        ROOT / "external_models/full/brat/LICENSE",
        ROOT / "external_models/full/brat/README.md",
        ROOT / "external_models/full/brat/model.py",
    ]
    result = archive("utsw_brat_adapted_epoch5", state, metadata, files, example)
    checksums = OUTPUT / "SHA256SUMS.txt"
    temporary = checksums.with_suffix(".txt.tmp")
    temporary.write_text("".join(
        f"{sha256(path)}  {path.name}\n" for path in sorted(OUTPUT.glob("*.zip"))
    ))
    temporary.replace(checksums)
    print(f"Updated {checksums} for {result.name}", flush=True)


if __name__ == "__main__":
    main()
