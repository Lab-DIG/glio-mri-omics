#!/usr/bin/env python3
"""Adapt the pretrained BraT visual encoder on UTSW MRI without labels or masks."""
import argparse
import copy
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from brat_smoke import DEFAULT_WEIGHTS, ORDER, ROOT, digest, load_vision, prepare

sys.path.insert(0, str(ROOT / "src"))
from imaging.ssl_baselines import select_cases, verify_case_hashes  # noqa: E402


class BratDataset(Dataset):
    def __init__(self, cases):
        self.cases = cases

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        return prepare(self.cases[index])


def validate_config(config):
    expected = {"model": "brat_densenet169_frozen_teacher",
                "input_size": [32, 256, 256], "modality_order": list(ORDER),
                "trainable_scope": "denseblock4_norm5"}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"BraT checkpoint requires {key}={value}")
    for key in ("batch_size", "epochs", "seed", "validation_view_seed", "progress_every_batches"):
        if not isinstance(config.get(key), int) or config[key] < (0 if key in ("seed", "validation_view_seed") else 1):
            raise ValueError(f"{key} must be a valid integer")
    for key in ("learning_rate", "weight_decay", "noise_std"):
        if not isinstance(config.get(key), (int, float)) or config[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    if config["learning_rate"] == 0 or config.get("device") not in ("auto", "cpu", "cuda"):
        raise ValueError("Invalid learning rate or device")


def split_backbone(model):
    modules = list(model.features._modules)
    if modules[-2:] != ["denseblock4", "norm5"]:
        raise ValueError("Unexpected BraT DenseNet feature layout")
    split = modules.index("denseblock4")
    early = nn.Sequential(*list(model.features.children())[:split]).eval()
    tail = nn.Sequential(*list(model.features.children())[split:]).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in tail.parameters():
        parameter.requires_grad_(True)
    teacher_tail = copy.deepcopy(tail).eval()
    for parameter in teacher_tail.parameters():
        parameter.requires_grad_(False)
    return early, tail, teacher_tail


def tokens(feature_map):
    # Match the frozen BraT reference export exactly.
    return F.leaky_relu(feature_map.mean(dim=2, keepdim=True)).flatten(start_dim=2).transpose(1, 2)


def augment(image, noise_std):
    support = (image != 0).float()
    shape = (image.shape[0], image.shape[1], 1, 1, 1)
    gain = 0.9 + 0.2 * torch.rand(shape, device=image.device)
    bias = 0.04 * (torch.rand(shape, device=image.device) - 0.5)
    noise = torch.randn_like(image) * noise_std
    return ((image * gain + bias + noise) * support).clamp(0, 1)


def batch_loss(early, tail, teacher_tail, image, noise_std, include_clean_feature=False):
    with torch.no_grad():
        clean_early = early(image)
        target = F.normalize(tokens(teacher_tail(clean_early)).float(), dim=-1)
        augmented_early = early(augment(image, noise_std))
    predicted = F.normalize(tokens(tail(augmented_early)).float(), dim=-1)
    loss = (1 - (predicted * target).sum(dim=-1)).mean()
    feature = None
    if include_clean_feature:
        with torch.no_grad():
            feature = tokens(tail(clean_early)).mean(dim=1).float().cpu()
    return loss, feature


def write_progress(output, epoch, phase, done, total, loss_sum, patients, started, device):
    elapsed = time.perf_counter() - started
    eta = elapsed / done * (total - done) if done else None
    status = {
        "status": "phase_complete" if done == total else "running",
        "epoch": epoch, "phase": phase, "batches_done": done, "batches_total": total,
        "patients_done": patients, "running_loss": loss_sum / patients if patients else None,
        "elapsed_seconds": elapsed, "eta_seconds": eta,
        "gpu_memory_allocated_bytes": torch.cuda.memory_allocated(device) if device.type == "cuda" else 0,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    temporary = output / "progress.json.tmp"
    temporary.write_text(json.dumps(status, indent=2) + "\n")
    temporary.replace(output / "progress.json")
    loss_text = f"{status['running_loss']:.5f}" if patients else "pending"
    eta_text = f"{eta / 60:.1f}m" if eta is not None else "pending"
    print(f"epoch {epoch} {phase}: {done}/{total} batches, "
          f"loss={loss_text}, elapsed={elapsed / 60:.1f}m, eta={eta_text}", flush=True)


def run_epoch(early, tail, teacher_tail, cases, config, device, output, epoch,
              optimizer=None):
    training = optimizer is not None
    phase = "train" if training else "validation"
    loader = DataLoader(BratDataset(cases), batch_size=config["batch_size"],
                        shuffle=training, num_workers=0,
                        generator=torch.Generator().manual_seed(config["seed"] + epoch))
    if not len(loader):
        raise ValueError("No complete batch")
    early.eval()
    tail.eval()  # Update tail weights while keeping pretrained batch-normalization statistics fixed.
    teacher_tail.eval()
    started = time.perf_counter()
    loss_sum, patients, features = 0.0, 0, []
    write_progress(output, epoch + 1, phase, 0, len(loader), 0.0, 0, started, device)
    for index, image in enumerate(loader, 1):
        image = image.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            loss, feature = batch_loss(early, tail, teacher_tail, image,
                                       config["noise_std"], include_clean_feature=not training)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite BraT training or validation loss")
            if training:
                loss.backward()
                if not all(parameter.grad is None or torch.isfinite(parameter.grad).all()
                           for parameter in tail.parameters()):
                    raise ValueError("Nonfinite BraT gradient")
                optimizer.step()
        size = image.shape[0]
        loss_sum += float(loss.detach().cpu()) * size
        patients += size
        if feature is not None:
            features.append(feature)
        if index == 1 or index % config["progress_every_batches"] == 0 or index == len(loader):
            write_progress(output, epoch + 1, phase, index, len(loader),
                           loss_sum, patients, started, device)
    statistics = {}
    if features:
        vectors = torch.cat(features)
        normalized = F.normalize(vectors, dim=1)
        similarity = normalized @ normalized.T
        off_diagonal = (similarity.sum() - similarity.diagonal().sum()) / max(1, len(vectors) * (len(vectors) - 1))
        statistics = {"feature_std_mean": float(vectors.std(dim=0, unbiased=False).mean()),
                      "pairwise_cosine_mean": float(off_diagonal), "feature_patients": len(vectors)}
    return loss_sum / patients, statistics


def fingerprints(args, automated_qc):
    return {
        "config_sha256": digest(args.config), "split_sha256": digest(args.split_file),
        "inventory_sha256": digest(args.inventory), "pretrained_weights_sha256": digest(args.weights),
        "preprocessing_sha256": digest(ROOT / "scripts/brat_smoke.py"),
        "training_implementation_sha256": digest(Path(__file__)),
        "selection_implementation_sha256": digest(ROOT / "src/imaging/ssl_baselines.py"),
        "allow_automated_qc": automated_qc,
        "smoke_train_patients": args.smoke_train_patients,
        "smoke_validation_patients": args.smoke_validation_patients,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/utsw_full_brat_ssl_v1.json")
    parser.add_argument("--split-file", type=Path, default=ROOT / "splits/utsw_full_v1.csv")
    parser.add_argument("--inventory", type=Path, default=ROOT / "data/manifests/utsw_full_imaging_inventory.csv")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/models/utsw_brat_ssl_v1")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--allow-automated-qc", action="store_true")
    parser.add_argument("--max-epochs-this-run", type=int)
    parser.add_argument("--smoke-train-patients", type=int, help="Debug only: use the first N training patients")
    parser.add_argument("--smoke-validation-patients", type=int, help="Debug only: use the first N validation patients")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    validate_config(config)
    if args.max_epochs_this_run is not None and args.max_epochs_this_run < 1:
        parser.error("--max-epochs-this-run must be positive")
    smoke = args.smoke_train_patients is not None or args.smoke_validation_patients is not None
    if smoke and (args.smoke_train_patients is None or args.smoke_validation_patients is None or
                  min(args.smoke_train_patients, args.smoke_validation_patients) < 2):
        parser.error("Smoke mode requires at least two train and two validation patients")
    device_name = "cuda" if config["device"] == "auto" and torch.cuda.is_available() else "cpu" if config["device"] == "auto" else config["device"]
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cases = select_cases(args.inventory, args.split_file, allow_automated_qc=args.allow_automated_qc)
    train = [case for case in cases if case["split"] == "train"]
    validation = [case for case in cases if case["split"] == "validation"]
    if smoke:
        smoke_output = args.output.resolve()
        if not (smoke_output.is_relative_to(ROOT / "outputs/debug") or smoke_output.is_relative_to("/tmp")):
            raise ValueError("Smoke checkpoints must be written under outputs/debug or /tmp")
        train = train[:args.smoke_train_patients]
        validation = validation[:args.smoke_validation_patients]
        if len(train) != args.smoke_train_patients or len(validation) != args.smoke_validation_patients:
            raise ValueError("Insufficient patients for the requested smoke subset")
    elif len(train) != 500 or len(validation) != 125:
        raise ValueError("Full UTSW protocol requires 500 train and 125 validation patients")
    verify_case_hashes(train + validation)
    fp = fingerprints(args, args.allow_automated_qc)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.resume is None and (output / "latest.pt").exists():
        raise ValueError("Output already has a checkpoint; use --resume")
    if args.resume is not None and args.resume.resolve() != (output / "latest.pt").resolve():
        raise ValueError("Resume from this output directory's latest.pt to avoid overwriting a later epoch")
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    model = load_vision(args.weights.resolve()).to(device).eval()
    early, tail, teacher_tail = split_backbone(model)
    optimizer = torch.optim.AdamW(tail.parameters(), lr=config["learning_rate"],
                                   weight_decay=config["weight_decay"])
    history, start_epoch = [], 0
    if args.resume is not None:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if saved.get("model_name") != config["model"] or any(saved.get(k) != value for k, value in fp.items()):
            raise ValueError("BraT checkpoint model, data, config, or code fingerprint differs")
        if saved.get("train_patient_ids") != [case["patient_id"] for case in train] or \
           saved.get("validation_patient_ids") != [case["patient_id"] for case in validation]:
            raise ValueError("BraT checkpoint patient lists differ")
        model.features.load_state_dict(saved["encoder_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        torch.set_rng_state(saved["torch_rng_state"])
        if device.type == "cuda" and saved.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng_state"])
        history, start_epoch = list(saved["history"]), saved["epoch"] + 1
        previous = output / f"epoch_{start_epoch}.pt"
        if not previous.exists() and args.resume.resolve() == (output / "latest.pt").resolve():
            os.link(args.resume, previous)
    if start_epoch >= config["epochs"]:
        print(f"BraT training already complete at epoch {start_epoch}")
        return
    final_epoch = min(config["epochs"], start_epoch + (args.max_epochs_this_run or config["epochs"]))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for epoch in range(start_epoch, final_epoch):
        train_loss, _ = run_epoch(early, tail, teacher_tail, train, config,
                                  device, output, epoch, optimizer)
        with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
            torch.manual_seed(config["validation_view_seed"])
            if device.type == "cuda":
                torch.cuda.manual_seed_all(config["validation_view_seed"])
            validation_loss, stats = run_epoch(early, tail, teacher_tail, validation, config,
                                                device, output, epoch)
        history.append({"epoch": epoch + 1, "train_loss": train_loss,
                        "validation_loss": validation_loss, **stats, "device": str(device)})
        checkpoint = {
            "model_name": config["model"], "encoder_state_dict": model.features.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch, "history": history,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "train_patient_ids": [case["patient_id"] for case in train],
            "validation_patient_ids": [case["patient_id"] for case in validation],
            "preprocessing": "BraT 4-channel native protocol; 1 mm spacing, SAR orientation, 32x256x256 resize",
            "objective": "cosine distance between augmented student and frozen clean-view pretrained teacher tokens",
            "trainable_scope": "denseblock4 and norm5; earlier features and BN statistics frozen",
            "clinical_targets_used": False, "masks_used": False,
            "pretraining_patient_overlap_with_UTSW": "unverified",
            "experimental_smoke": smoke,
            "execution_device": str(device), **fp,
        }
        temporary = output / "latest.pt.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(output / "latest.pt")
        snapshot = output / f"epoch_{epoch + 1}.pt"
        if not snapshot.exists():
            os.link(output / "latest.pt", snapshot)
        result = {
            "status": "complete" if epoch + 1 == config["epochs"] else "in_progress",
            "model": config["model"], "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "train_patients": len(train), "validation_patients": len(validation),
            "automated_qc_without_expert_review_allowed": args.allow_automated_qc,
            "experimental_smoke": smoke,
            "elapsed_seconds_this_run": time.perf_counter() - started,
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            "epochs": history,
        }
        (output / "history.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(history[-1]), flush=True)


if __name__ == "__main__":
    main()
