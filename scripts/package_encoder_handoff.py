#!/usr/bin/env python3
"""Build separate, inference-ready ZIPs for local trained MRI encoders."""
import hashlib
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from imaging.ssl_baselines import make_model  # noqa: E402
from imaging.neurovfm_ssl import Encoder  # noqa: E402

OUTPUT = ROOT / "handoff/encoders"
SPLIT = ROOT / "splits/utsw_full_v1.csv"
BASELINE_CODE = [
    ROOT / "src/imaging/__init__.py",
    ROOT / "src/imaging/ssl_baselines.py",
    ROOT / "src/imaging/volumes.py",
]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def archive(name, state, metadata, source_files, example):
    """Write an archive atomically, with weights and source code but no MRI data."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    metadata = dict(metadata)
    metadata["dependencies_tested"] = {
        "python": sys.version.split()[0], "torch": torch.__version__,
        "monai": __import__("monai").__version__,
        "numpy": __import__("numpy").__version__,
        "nibabel": __import__("nibabel").__version__,
    }
    metadata["included_source_sha256"] = {str(p.relative_to(ROOT)): sha256(p) for p in source_files}
    with tempfile.TemporaryDirectory(dir=OUTPUT) as staging:
        weights = Path(staging) / "encoder.pt"
        torch.save(state, weights)
        metadata["encoder_sha256"] = sha256(weights)
        metadata["encoder_bytes"] = weights.stat().st_size
        readme = (
            f"# {metadata['title']}\n\n"
            f"Status: **{metadata['status']}**.\n\n"
            "This ZIP contains encoder weights only, with no optimizer, raw MRI, "
            "clinical targets, or genetic data. The split file contains pseudonymous patient IDs.\n\n"
            f"{metadata['interpretation']}\n\n"
            "## Load the encoder\n\n"
            "Extract the ZIP, change into its top-level directory, then run:\n\n"
            f"```python\n{example}\n```\n\n"
            "Use the bundled metadata and preprocessing code for MRI inference. "
            "The weights alone are not patient embeddings; MRI data must be processed separately.\n"
        )
        destination = OUTPUT / f"{name}.zip"
        temporary = OUTPUT / f".{name}.zip.tmp"
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=1, allowZip64=True) as handle:
            prefix = name + "/"
            handle.write(weights, prefix + "encoder.pt")
            handle.writestr(prefix + "metadata.json", json.dumps(metadata, indent=2) + "\n")
            handle.writestr(prefix + "README.md", readme)
            for path in source_files:
                handle.write(path, prefix + str(path.relative_to(ROOT)))
        temporary.replace(destination)
    with zipfile.ZipFile(destination) as handle:
        bad = handle.testzip()
        if bad:
            raise RuntimeError(f"Archive CRC failed for {bad}")
    print(f"{destination.name}: {destination.stat().st_size / 1024**2:.1f} MiB, SHA256 {sha256(destination)}", flush=True)
    return destination


def baseline(name, model_name, epoch, dim, config_path, checkpoint_path, history_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    history = json.loads(history_path.read_text())
    if checkpoint["model_name"] != model_name or checkpoint["epoch"] + 1 != epoch:
        raise ValueError(f"Unexpected checkpoint model or epoch: {checkpoint_path}")
    if history.get("status") != "complete" or history["epochs"][-1]["epoch"] != epoch:
        raise ValueError(f"Incomplete or mismatched history: {history_path}")
    if checkpoint["config_sha256"] != sha256(config_path) or checkpoint["split_sha256"] != sha256(SPLIT):
        raise ValueError(f"Changed config or patient split: {checkpoint_path}")
    for key, path in (("ssl_implementation_sha256", ROOT / "src/imaging/ssl_baselines.py"),
                      ("training_implementation_sha256", ROOT / "scripts/train_ssl_baseline.py")):
        if checkpoint[key] != sha256(path):
            raise ValueError(f"Changed training implementation: {path}")
    state = {key.removeprefix("encoder."): value.cpu()
             for key, value in checkpoint["model_state_dict"].items()
             if key.startswith("encoder.")}
    model = make_model(model_name)
    model.encoder.load_state_dict(state, strict=True)
    if len(checkpoint["train_patient_ids"]) != 500 or len(checkpoint["validation_patient_ids"]) != 125:
        raise ValueError("Unexpected UTSW patient counts")
    metadata = {
        "title": name.replace("_", " "), "status": "full UTSW image-only baseline",
        "interpretation": "Trained on 500 UTSW patients and monitored on 125 held-out UTSW patients. "
                          "It has not yet been evaluated for genetic alignment or downstream clinical prediction.",
        "model": model_name, "checkpoint_epoch": epoch, "embedding_dimension": dim,
        "input_shape": [4, 64, 64, 48], "modality_order": ["t1", "t1ce", "t2", "flair"],
        "feature_method": "model.encode(x)[0], global mean over encoder feature map",
        "source_checkpoint": str(checkpoint_path.relative_to(ROOT)),
        "source_checkpoint_sha256": sha256(checkpoint_path),
        "source_history": str(history_path.relative_to(ROOT)),
        "validation_loss_history": [{"epoch": row["epoch"], "loss": row["validation_loss"]}
                                    for row in history["epochs"]],
        "train_patients": 500, "validation_patients": 125,
        "split_sha256": checkpoint["split_sha256"],
        "inventory_sha256": checkpoint["inventory_sha256"],
        "preprocessing": checkpoint["preprocessing"],
        "automated_qc_without_individual_expert_review": checkpoint["allow_automated_qc"],
        "clinical_targets_used_in_encoder_training": False, "masks_used_in_encoder_training": False,
        "pretrained_foundation_weights": False,
    }
    example = (
        "import sys, torch\n"
        "sys.path.insert(0, 'src')\n"
        "from imaging.ssl_baselines import make_model, preprocess\n"
        f"model = make_model('{model_name}')\n"
        "model.encoder.load_state_dict(torch.load('encoder.pt', map_location='cpu', weights_only=True), strict=True)\n"
        "model.eval()\n"
        "paths = {'t1': 'T1.nii.gz', 't1ce': 'T1ce.nii.gz', 't2': 'T2.nii.gz', 'flair': 'FLAIR.nii.gz'}\n"
        "with torch.inference_mode():\n"
        "    feature, _ = model.encode(preprocess(paths, [64, 64, 48]).unsqueeze(0))\n"
        f"assert feature.shape == (1, {dim})"
    )
    files = BASELINE_CODE + [config_path, history_path, SPLIT]
    return archive(name, state, metadata, files, example)


def neurovfm_smoke():
    source = ROOT / "outputs/debug/neurovfm_smoke_v3/latest.pt"
    # This local checkpoint was written by scripts/train_neurovfm_ssl.py.
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if checkpoint.get("checkpoint_type") != "neurovfm_masked_jepa_v1":
        raise ValueError("Unexpected NeuroVFM checkpoint type")
    state = {key.removeprefix("student."): value.cpu()
             for key, value in checkpoint["model"].items() if key.startswith("student.")}
    Encoder().load_state_dict(state, strict=True)
    name = "experimental_neurovfm_two_step_smoke"
    metadata = {
        "title": "NeuroVFM two-step smoke", "status": "EXPERIMENTAL: implementation smoke only",
        "interpretation": "Only two optimizer steps were run on real UTSW MRI. "
                          "This checkpoint demonstrates that adaptation and export work; "
                          "it is not a full-cohort or scientifically selected encoder.",
        "model": "neurovfm_masked_jepa_student", "optimizer_steps": checkpoint["global_step"],
        "embedding_dimension_per_series": 768, "patient_dimension_if_four_series_concatenated": 3072,
        "source_checkpoint": str(source.relative_to(ROOT)), "source_checkpoint_sha256": sha256(source),
        "fingerprints": checkpoint["fingerprints"],
        "upstream_weight_access": "NeuroVFM README says released weights require access approval with an institutional email",
        "clinical_targets_used_in_encoder_training": False, "masks_used_in_encoder_training": False,
    }
    example = (
        "import sys, torch\n"
        "sys.path.insert(0, 'src')\n"
        "from imaging.neurovfm_ssl import Encoder, preprocess\n"
        "model = Encoder()\n"
        "model.load_state_dict(torch.load('encoder.pt', map_location='cpu', weights_only=True), strict=True)\n"
        "model.eval()\n"
        "tokens, coords = preprocess('T1.nii.gz')\n"
        "with torch.inference_mode():\n"
        "    feature = model(tokens, coords).mean(0)\n"
        "assert feature.shape == (768,)"
    )
    files = [ROOT / "src/imaging/__init__.py", ROOT / "src/imaging/neurovfm_ssl.py",
             ROOT / "configs/utsw_full_neurovfm_ssl_v1.json", ROOT / "scripts/train_neurovfm_ssl.py",
             ROOT / "external_models/full/neurovfm/LICENSE", SPLIT]
    return archive(name, state, metadata, files, example)


def brat_pretrained():
    source = ROOT / "external_models/full/brat/brat_4m_densenet169.bin"
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    state = {key.removeprefix("visual_encoder.densenet."): value.cpu()
             for key, value in checkpoint.items()
             if key.startswith("visual_encoder.densenet.")}
    from monai.networks.nets import DenseNet169
    DenseNet169(spatial_dims=3, in_channels=4, out_channels=1).load_state_dict(state, strict=True)
    name = "brat_pretrained_frozen_visual_baseline"
    metadata = {
        "title": "BraT pretrained frozen visual baseline", "status": "frozen original pretrained reference",
        "interpretation": "This is the released BraT DenseNet-169 visual encoder, extracted from the "
                          "original four-modality checkpoint. It has not been adapted on the UTSW cohort. "
                          "Its upstream CC BY-NC-SA 4.0 license is bundled. Compare it on matched patient splits.",
        "model": "brat_densenet169_visual_encoder", "local_training_steps": 0,
        "embedding_dimension": 1664, "modality_order": ["t1ce", "t1", "t2", "flair"],
        "source_checkpoint": str(source.relative_to(ROOT)), "source_checkpoint_sha256": sha256(source),
        "source_commit": "e4d0bc5a7e390ab142f670ecddb594972b2c012e",
        "preprocessing": "Spacing 1 mm; SAR orientation; resize to 32x256x256; four-channel nonzero normalization and scaling",
        "feature_method": "Mean over depth, leaky ReLU, then mean over flattened spatial tokens",
        "upstream_training_label_status": "Refer to original BraT documentation; not assessed in this local handoff",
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
    files = [ROOT / "scripts/brat_smoke.py", ROOT / "outputs/features/brat_smoke/run.json",
             ROOT / "external_models/full/brat/LICENSE", ROOT / "external_models/full/brat/README.md",
             ROOT / "external_models/full/brat/model.py"]
    return archive(name, state, metadata, files, example)


def main():
    archives = [
        baseline("utsw_resnet18_vicreg_epoch3", "resnet18_vicreg", 3, 512,
                 ROOT / "configs/utsw_full_resnet18_vicreg_v1.json",
                 ROOT / "outputs/models/utsw_resnet18_vicreg_gpu_v1/latest.pt",
                 ROOT / "outputs/models/utsw_resnet18_vicreg_gpu_v1/history.json"),
        baseline("utsw_conv_autoencoder_epoch5", "conv_autoencoder", 5, 256,
                 ROOT / "configs/utsw_full_conv_autoencoder_v1.json",
                 ROOT / "outputs/models/utsw_conv_autoencoder_gpu_v1/latest.pt",
                 ROOT / "outputs/models/utsw_conv_autoencoder_gpu_v1/history.json"),
        neurovfm_smoke(),
        brat_pretrained(),
    ]
    (OUTPUT / "SHA256SUMS.txt").write_text("".join(
        f"{sha256(path)}  {path.name}\n" for path in archives))
    (OUTPUT / "INDEX.md").write_text(
        "# Encoder handoff\n\n"
        "Each ZIP is independent and contains inference-ready encoder weights, "
        "source code, a load example, and provenance. No MRI volumes or genetic data are included.\n\n"
        "| Archive | Scope |\n|---|---|\n"
        "| `utsw_resnet18_vicreg_epoch3.zip` | Full UTSW baseline, 500 train / 125 validation |\n"
        "| `utsw_conv_autoencoder_epoch5.zip` | Full UTSW baseline, 500 train / 125 validation |\n"
        "| `experimental_neurovfm_two_step_smoke.zip` | Two-step technical smoke only |\n"
        "| `brat_pretrained_frozen_visual_baseline.zip` | Original pretrained BraT visual encoder, frozen UTSW reference |\n\n"
        "The full baselines were trained without clinical or molecular targets, "
        "and with automated MRI QC; individual expert review of all full-release cases remains incomplete. "
        "The NeuroVFM smoke archive is provided for completeness, not scientific model selection. "
        "The NeuroVFM smoke encoder derives from released weights whose upstream README requires access approval; "
        "the frozen BraT archive includes its upstream noncommercial license. "
        "No paired genetic evaluation or patient embeddings are in these ZIPs.\n"
    )
    print(f"Handoff index: {OUTPUT / 'INDEX.md'}", flush=True)


if __name__ == "__main__":
    main()
