#!/usr/bin/env python3
"""Continue a completed CPU SSL checkpoint on CUDA without changing its split."""
import argparse
from datetime import datetime, timezone
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from imaging.ssl_baselines import MRIDataset, make_model, select_cases, verify_case_hashes
from train_ssl_baseline import batch_loss, digest, validate_config


def run_epoch_with_status(model, cases, config, device, output, optimizer=None, epoch=0, report_every=10):
    """Match the baseline epoch loop, reporting completed batches and running loss."""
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
    phase = "train" if training else "validation"
    losses, embeddings = [], []
    started = time.perf_counter()

    def report(completed):
        elapsed = time.perf_counter() - started
        remaining = elapsed / completed * (len(loader) - completed) if completed else None
        status = {
            "status": "running" if completed < len(loader) else "phase_complete",
            "epoch": epoch + 1, "phase": phase,
            "batches_done": completed, "batches_total": len(loader),
            "running_loss": sum(losses) / len(losses) if losses else None,
            "elapsed_seconds": elapsed, "eta_seconds": remaining,
            "gpu_memory_allocated_bytes": torch.cuda.memory_allocated(device) if device.type == "cuda" else 0,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        temporary = output / "progress.json.tmp"
        temporary.write_text(json.dumps(status, indent=2) + "\n")
        temporary.replace(output / "progress.json")
        loss_text = f"loss={status['running_loss']:.5f}" if losses else "loss=pending"
        eta_text = f"eta={remaining / 60:.1f}m" if remaining is not None else "eta=pending"
        print(f"epoch {epoch + 1} {phase}: {completed}/{len(loader)} batches "
              f"({completed / len(loader):.0%}), {loss_text}, "
              f"elapsed={elapsed / 60:.1f}m, {eta_text}", flush=True)

    if not len(loader):
        raise ValueError("No complete batch; increase patients or reduce batch size")
    report(0)
    for completed, batch in enumerate(loader, 1):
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
        if completed == 1 or completed % report_every == 0 or completed == len(loader):
            report(completed)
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
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extra-epochs", type=int, default=1)
    parser.add_argument("--allow-automated-qc", action="store_true")
    args = parser.parse_args()
    if args.extra_epochs < 1:
        parser.error("--extra-epochs must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this environment; no GPU training was started. Check nvidia-smi and /dev/nvidia* outside the sandbox.")
    config = json.loads(args.config.read_text())
    validate_config(config)
    cases = select_cases(args.inventory, args.split_file, allow_automated_qc=args.allow_automated_qc)
    train_cases = [case for case in cases if case["split"] == "train"]
    validation_cases = [case for case in cases if case["split"] == "validation"]
    if len(train_cases) < config["batch_size"] or len(validation_cases) < config["batch_size"]:
        raise ValueError("Insufficient train or validation patients")
    verify_case_hashes(train_cases + validation_cases)
    fingerprints = {
        "config_sha256": digest(args.config),
        "split_sha256": digest(args.split_file),
        "inventory_sha256": digest(args.inventory),
        "ssl_implementation_sha256": digest(ROOT / "src/imaging/ssl_baselines.py"),
        "training_implementation_sha256": digest(ROOT / "scripts/train_ssl_baseline.py"),
        "allow_automated_qc": args.allow_automated_qc,
    }
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if saved.get("model_name") != config["model"] or any(saved.get(k) != value for k, value in fingerprints.items()):
        raise ValueError("Checkpoint architecture or data/config/code fingerprints differ")
    if saved.get("train_patient_ids") != [case["patient_id"] for case in train_cases]:
        raise ValueError("Checkpoint training-patient list differs")
    if saved.get("validation_patient_ids") != [case["patient_id"] for case in validation_cases]:
        raise ValueError("Checkpoint validation-patient list differs")
    output = args.output.resolve()
    same_output = output == args.checkpoint.resolve().parent
    stop_file = output / "stop_at_epoch.txt"
    if stop_file.is_file():
        stop_epoch = int(stop_file.read_text().strip())
        if stop_epoch < 1:
            raise ValueError("stop_at_epoch.txt must contain a positive epoch number")
        if saved["epoch"] + 1 >= stop_epoch:
            raise SystemExit(f"Stopped at requested epoch {stop_epoch}; no further training started")
    if same_output and saved.get("execution_device") != "cuda:0":
        raise ValueError("First GPU continuation must preserve the original CPU checkpoint in a separate output")
    if not same_output and (output / "latest.pt").exists():
        raise ValueError("Output already has a checkpoint; resume that checkpoint instead of overwriting it")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda:0")
    model = make_model(config["model"]).to(device)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                   weight_decay=config["weight_decay"])
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    torch.set_rng_state(saved["torch_rng_state"])
    start_epoch = saved["epoch"] + 1
    if "cuda_rng_state" in saved:
        torch.cuda.set_rng_state_all(saved["cuda_rng_state"])
    else:
        torch.cuda.manual_seed_all(config["seed"] + start_epoch)
    history = list(saved["history"])
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for epoch in range(start_epoch, start_epoch + args.extra_epochs):
        train_loss, _ = run_epoch_with_status(model, train_cases, config, device, output, optimizer, epoch)
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(config["seed"] + 10000 + epoch)
            validation_loss, validation_stats = run_epoch_with_status(
                model, validation_cases, config, device, output, epoch=epoch)
        history.append({"epoch": epoch + 1, "train_loss": train_loss,
                        "validation_loss": validation_loss, **validation_stats,
                        "device": "cuda:0"})
        checkpoint = {**saved, **fingerprints,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch, "history": history,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all(),
            "execution_device": "cuda:0",
            "gpu_continuation_source": str(args.checkpoint.resolve()),
            "cuda_rng_note": "seeded from config seed plus starting epoch when CPU checkpoint had no CUDA RNG state",
        }
        temporary = output / "latest.pt.tmp"
        torch.save(checkpoint, temporary)
        temporary.replace(output / "latest.pt")
        result = {
            "status": "complete" if epoch + 1 == start_epoch + args.extra_epochs else "in_progress",
            "model": config["model"], "device": "cuda:0",
            "gpu_name": torch.cuda.get_device_name(0),
            "source_checkpoint": str(args.checkpoint.resolve()),
            "split_sha256": fingerprints["split_sha256"],
            "inventory_sha256": fingerprints["inventory_sha256"],
            "train_patients": len(train_cases), "validation_patients": len(validation_cases),
            "automated_qc_without_expert_review_allowed": args.allow_automated_qc,
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device),
            "elapsed_seconds_this_run": time.perf_counter() - start,
            "epochs": history,
        }
        (output / "history.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(history[-1]), flush=True)


if __name__ == "__main__":
    main()
