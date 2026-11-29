#!/usr/bin/env python3
"""Train a split-guarded image-only VICReg or 3D autoencoder baseline."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from imaging.ssl_baselines import (MRIDataset, augment_intensity, make_model,
                                   reconstruction_loss, select_cases, verify_case_hashes, vicreg_loss)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_config(config):
    if config.get("model") not in ("resnet18_vicreg", "conv_autoencoder"):
        raise ValueError("Unknown model in config")
    size = config.get("input_size")
    if not isinstance(size, list) or len(size) != 3 or any(not isinstance(s, int) or s < 32 or s % 16 for s in size):
        raise ValueError("input_size must contain three multiples of 16, each >= 32")
    if not isinstance(config.get("batch_size"), int) or config["batch_size"] < 2:
        raise ValueError("batch_size must be >= 2")
    if not isinstance(config.get("epochs"), int) or config["epochs"] < 1:
        raise ValueError("epochs must be positive")
    for key in ("learning_rate", "weight_decay", "noise_std"):
        if not isinstance(config.get(key), (int, float)) or config[key] < 0:
            raise ValueError(key + " must be nonnegative")
    if config["learning_rate"] == 0:
        raise ValueError("learning_rate must be positive")
    if not isinstance(config.get("seed"), int) or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    if config.get("device") not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu or cuda")
    if config["model"] == "resnet18_vicreg":
        for key in ("invariance_weight", "variance_weight", "covariance_weight"):
            if not isinstance(config.get(key), (int, float)) or config[key] < 0:
                raise ValueError(key + " must be nonnegative")


def batch_loss(model, batch, config, train):
    if config["model"] == "resnet18_vicreg":
        if batch.shape[0] < 2:
            raise ValueError("VICReg requires at least two patients per batch")
        view1 = augment_intensity(batch, config["noise_std"])
        view2 = augment_intensity(batch, config["noise_std"])
        return vicreg_loss(model(view1), model(view2),
                           config["invariance_weight"], config["variance_weight"],
                           config["covariance_weight"])
    support = (batch != 0).float()
    view = batch + torch.randn_like(batch) * config["noise_std"] * support if train else batch
    predicted = model(view)
    return reconstruction_loss(predicted, batch), {}


def run_epoch(model, cases, config, device, optimizer=None, epoch=0):
    training = optimizer is not None
    model.train(training)
    batch_size = config["batch_size"]
    if not training and config["model"] == "resnet18_vicreg":
        while len(cases) % batch_size == 1:
            batch_size += 1
    loader = DataLoader(MRIDataset(cases, config["input_size"]),
                        batch_size=batch_size, shuffle=training,
                        drop_last=training and config["model"] == "resnet18_vicreg", num_workers=0,
                        generator=torch.Generator().manual_seed(config["seed"] + epoch))
    losses, embeddings = [], []
    for batch in loader:
        batch = batch.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            loss, _ = batch_loss(model, batch, config, training)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training or validation loss")
            if training:
                loss.backward()
                if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                    raise ValueError("Nonfinite gradient")
                optimizer.step()
            else:
                embedding, _ = model.encode(batch)
                embeddings.append(embedding.detach().cpu())
        losses.append(float(loss.detach().cpu()))
    if not losses:
        raise ValueError("No complete batch; increase patients or reduce batch size")
    statistics = {}
    if embeddings:
        features = torch.cat(embeddings)
        normalized = torch.nn.functional.normalize(features, dim=1)
        similarity = normalized @ normalized.T
        off_diagonal = (similarity.sum() - similarity.diagonal().sum()) / max(1, features.shape[0] * (features.shape[0] - 1))
        statistics = {"feature_std_mean": float(features.std(dim=0, unbiased=False).mean()),
                      "pairwise_cosine_mean": float(off_diagonal), "feature_patients": features.shape[0]}
    return sum(losses) / len(losses), statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, default=ROOT / "data/manifests/imaging_inventory.csv")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--allow-automated-qc", action="store_true",
                        help="Allow automated-pass MRI without individual expert review; recorded in the checkpoint")
    parser.add_argument("--max-epochs-this-run", type=int, help="Limit this invocation without changing the saved total-epoch config")
    args = parser.parse_args()
    if args.max_epochs_this_run is not None and args.max_epochs_this_run < 1:
        parser.error("--max-epochs-this-run must be positive")
    config = json.loads(args.config.read_text())
    validate_config(config)
    cases = select_cases(args.inventory, args.split_file, allow_automated_qc=args.allow_automated_qc)
    train_cases = [case for case in cases if case["split"] == "train"]
    validation_cases = [case for case in cases if case["split"] == "validation"]
    if len(validation_cases) < 2:
        raise ValueError("At least two validation patients are required for label-free monitoring")
    if len(train_cases) < config["batch_size"]:
        raise ValueError("Not enough training patients for one complete batch")
    if validation_cases and len(validation_cases) < config["batch_size"] and config["model"] == "resnet18_vicreg":
        raise ValueError("VICReg validation needs at least one complete batch")
    verify_case_hashes(train_cases + validation_cases)
    torch.manual_seed(config["seed"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if config.get("device") == "auto" and torch.cuda.is_available()
                          else config.get("device", "cpu") if config.get("device") != "auto" else "cpu")
    model = make_model(config["model"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                   weight_decay=config["weight_decay"])
    fingerprints = {"config_sha256": digest(args.config), "split_sha256": digest(args.split_file),
                    "inventory_sha256": digest(args.inventory),
                    "ssl_implementation_sha256": digest(ROOT / "src/imaging/ssl_baselines.py"),
                    "training_implementation_sha256": digest(ROOT / "scripts/train_ssl_baseline.py")}
    fingerprints["allow_automated_qc"] = args.allow_automated_qc
    start_epoch = 0
    history = []
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if any(saved.get(key) != value for key, value in fingerprints.items()) or saved.get("model_name") != config["model"]:
            raise ValueError("Resume checkpoint does not match config, split, inventory or architecture")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        torch.set_rng_state(saved["torch_rng_state"])
        if device.type == "cuda" and "cuda_rng_state" in saved:
            torch.cuda.set_rng_state_all(saved["cuda_rng_state"])
        start_epoch = saved["epoch"] + 1
        history = saved["history"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    stop_epoch = min(config["epochs"], start_epoch + args.max_epochs_this_run) if args.max_epochs_this_run else config["epochs"]
    for epoch in range(start_epoch, stop_epoch):
        train_loss, _ = run_epoch(model, train_cases, config, device, optimizer, epoch)
        validation_loss = None
        validation_stats = {}
        if validation_cases:
            with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
                torch.manual_seed(config["seed"] + 10000 + epoch)
                validation_loss, validation_stats = run_epoch(model, validation_cases, config, device, epoch=epoch)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "validation_loss": validation_loss,
                        **validation_stats})
        checkpoint = {
            "model_name": config["model"], "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(), "epoch": epoch,
            "history": history, "torch_rng_state": torch.get_rng_state(),
            **fingerprints, "train_patient_ids": [c["patient_id"] for c in train_cases],
            "validation_patient_ids": [c["patient_id"] for c in validation_cases],
            "preprocessing": "RAS, four-channel nonzero z-score/clamp, trilinear resize; no mask input",
            "automated_qc_without_expert_review_allowed": args.allow_automated_qc,
        }
        if device.type == "cuda":
            checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
        temp = output / "latest.pt.tmp"
        torch.save(checkpoint, temp)
        temp.replace(output / "latest.pt")
        (output / "history.json").write_text(json.dumps({
            "status": "complete" if epoch + 1 == config["epochs"] else "in_progress", "model": config["model"],
            "train_patients": len(train_cases), "validation_patients": len(validation_cases),
            "external_patients_unread": sum(c["split"] == "external" for c in cases),
            "device": str(device), "fingerprints": fingerprints, "epochs": history,
            "elapsed_seconds_this_run": time.perf_counter() - start,
            "clinical_targets_used": False, "masks_used": False,
            "automated_qc_without_expert_review_allowed": args.allow_automated_qc,
            "model_selection": "fixed epoch count; validation loss logged only",
        }, indent=2) + "\n")
        print(json.dumps(history[-1]), flush=True)


if __name__ == "__main__":
    main()
