#!/usr/bin/env python3
"""Adapt the released NeuroVFM encoder on UTSW MRI with masked feature prediction."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from imaging.ssl_baselines import select_cases, verify_case_hashes  # noqa: E402
from imaging.neurovfm_ssl import MODALITIES, MaskedJEPA, load_encoder, preprocess, sha256  # noqa: E402


def fingerprint(config_path, split_path, inventory_path, weights_path, qc):
    return {"config_sha256": sha256(config_path), "split_sha256": sha256(split_path),
            "inventory_sha256": sha256(inventory_path), "encoder_sha256": sha256(weights_path),
            "implementation_sha256": sha256(ROOT / "src/imaging/neurovfm_ssl.py"),
            "training_script_sha256": sha256(Path(__file__)), "allow_automated_qc": qc}


def save_checkpoint(path, model, optimizer, epoch, position, step, history, epoch_losses, fp, train, validation):
    record = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
              "epoch": epoch, "position": position, "global_step": step, "history": history,
              "epoch_losses": epoch_losses,
              "fingerprints": fp, "train_patient_ids": [c["patient_id"] for c in train],
              "validation_patient_ids": [c["patient_id"] for c in validation],
              "torch_rng_state": torch.get_rng_state(), "numpy_rng_state": np.random.get_state(),
              "python_rng_state": random.getstate(), "clinical_targets_used": False,
              "masks_used": False, "checkpoint_type": "neurovfm_masked_jepa_v1"}
    if torch.cuda.is_available():
        record["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    temp = path.with_suffix(".tmp")
    torch.save(record, temp)
    temp.replace(path)


def evaluate(model, cases, config, device, epoch):
    model.eval()
    losses, features = [], []
    count = min(config["validation_patients"], len(cases))
    with torch.no_grad():
        for case in cases[:count]:
            modality = MODALITIES[epoch % 4]
            tokens, coords = preprocess(case["paths"][modality], config["spacing"], config["max_shape"])
            tokens, coords = tokens.to(device), coords.to(device)
            loss, feature = model(tokens, coords, config["mask_ratio"])
            losses.append(float(loss))
            features.append(feature.cpu())
    features = torch.stack(features)
    normalized = torch.nn.functional.normalize(features, dim=1)
    similarity = normalized @ normalized.T
    return {"validation_loss": sum(losses) / len(losses),
            "feature_std_mean": float(features.std(0, unbiased=False).mean()),
            "pairwise_cosine_mean": float((similarity.sum() - similarity.diagonal().sum()) / (count * (count - 1))),
            "validation_patients_seen": count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/utsw_full_neurovfm_ssl_v1.json")
    parser.add_argument("--split-file", type=Path, default=ROOT / "splits/utsw_full_v1.csv")
    parser.add_argument("--inventory", type=Path, default=ROOT / "data/manifests/utsw_full_imaging_inventory.csv")
    parser.add_argument("--weights", type=Path, default=ROOT / "external_models/full/neurovfm/pytorch_model.bin")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/models/utsw_neurovfm_ssl_v1")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--allow-automated-qc", action="store_true")
    parser.add_argument("--max-steps-this-run", type=int)
    parser.add_argument("--skip-hash-verification", action="store_true", help="Only for quick local smoke checks")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.max_steps_this_run is not None and args.max_steps_this_run < 1:
        parser.error("--max-steps-this-run must be positive")
    if not 0 < config["mask_ratio"] < 0.8 or not 1 <= config["trainable_blocks"] <= 12:
        parser.error("Invalid mask ratio or trainable blocks")
    cases = select_cases(args.inventory, args.split_file, allow_automated_qc=args.allow_automated_qc)
    train = [c for c in cases if c["split"] == "train"]
    validation = [c for c in cases if c["split"] == "validation"]
    if len(validation) < 2:
        raise ValueError("At least two validation patients are required")
    if not args.skip_hash_verification:
        verify_case_hashes(train + validation)
    fp = fingerprint(args.config, args.split_file, args.inventory, args.weights, args.allow_automated_qc)
    fp["hash_verification_skipped"] = args.skip_hash_verification
    device = torch.device("cuda" if config["device"] == "auto" and torch.cuda.is_available() else
                          "cpu" if config["device"] == "auto" else config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    model = MaskedJEPA(load_encoder(args.weights), config["trainable_blocks"]).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=config["learning_rate"], weight_decay=config["weight_decay"])
    epoch, position, step, history, epoch_losses = 0, 0, 0, [], []
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=False)
        if saved.get("fingerprints") != fp or saved.get("checkpoint_type") != "neurovfm_masked_jepa_v1":
            raise ValueError("Resume checkpoint does not match config, data, weights or implementation")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        epoch, position, step, history = saved["epoch"], saved["position"], saved["global_step"], saved["history"]
        epoch_losses = saved["epoch_losses"]
        torch.set_rng_state(saved["torch_rng_state"])
        np.random.set_state(saved["numpy_rng_state"])
        random.setstate(saved["python_rng_state"])
        if device.type == "cuda" and "cuda_rng_state" in saved:
            torch.cuda.set_rng_state_all(saved["cuda_rng_state"])
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    steps_this_run = 0
    started = time.perf_counter()
    while epoch < config["epochs"]:
        order = sorted(train, key=lambda c: c["patient_id"])
        random.Random(config["seed"] + epoch).shuffle(order)
        for index in range(position, len(order)):
            case = order[index]
            modality = MODALITIES[(epoch + index) % 4]
            tokens, coords = preprocess(case["paths"][modality], config["spacing"], config["max_shape"])
            tokens, coords = tokens.to(device), coords.to(device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model(tokens, coords, config["mask_ratio"])
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss: {case['patient_id']}/{modality}")
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError("Nonfinite gradient")
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), config["gradient_clip_norm"])
            optimizer.step()
            momentum = config["ema_start"] + (config["ema_end"] - config["ema_start"]) * min(1, step / max(1, config["epochs"] * len(order) - 1))
            model.update_teacher(momentum)
            step += 1
            steps_this_run += 1
            position = index + 1
            epoch_losses.append(float(loss.detach()))
            if step % config["checkpoint_every_steps"] == 0 or (args.max_steps_this_run and steps_this_run >= args.max_steps_this_run):
                save_checkpoint(output / "latest.pt", model, optimizer, epoch, position, step, history, epoch_losses, fp, train, validation)
                print(json.dumps({"epoch": epoch + 1, "position": position, "step": step, "recent_train_loss": float(loss), "device": str(device)}), flush=True)
            if args.max_steps_this_run and steps_this_run >= args.max_steps_this_run:
                return
        metrics = evaluate(model, validation, config, device, epoch)
        metrics.update({"epoch": epoch + 1, "train_loss": sum(epoch_losses) / len(epoch_losses), "global_step": step})
        history.append(metrics)
        epoch += 1
        position = 0
        epoch_losses = []
        save_checkpoint(output / "latest.pt", model, optimizer, epoch, position, step, history, epoch_losses, fp, train, validation)
        (output / "history.json").write_text(json.dumps({"history": history, "fingerprints": fp,
            "train_patients": len(train), "validation_patients": len(validation),
            "clinical_targets_used": False, "masks_used": False,
            "model_selection": "fixed epoch count", "elapsed_seconds_this_run": time.perf_counter() - started}, indent=2) + "\n")
        print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
