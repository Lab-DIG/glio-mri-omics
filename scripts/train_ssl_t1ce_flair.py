#!/usr/bin/env python3
"""Label-free SSL on T1ce + FLAIR for the MGMT phase (ssl.md; reports/mgmt_plan.md version 2).

    python scripts/train_ssl_t1ce_flair.py --config configs/mgmt_t1ce_flair_resnet18_vicreg.json \
        --output outputs/models/mgmt_t1ce_flair_resnet18_vicreg
    python scripts/train_ssl_t1ce_flair.py --config configs/mgmt_t1ce_flair_neurovfm.json \
        --output outputs/models/mgmt_t1ce_flair_neurovfm

Training uses the images of the train split of splits/mgmt_dev_split_v1.csv
(UTSW + UPenn, every patient, labels never read); the validation split is used
only for loss and feature monitoring; test-split images are never loaded.
ResNet18-VICReg trains the full 2-channel encoder plus a projection head.
NeuroVFM starts from the pretrained weights and adapts only the last two blocks,
the final normalization and a masked-feature predictor against an EMA teacher;
each step uses one series, alternating T1ce / FLAIR.
"""
import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from export_external_embeddings import image_paths  # noqa: E402  (unchanged; path resolution only)
from imaging.neurovfm_ssl import MaskedJEPA, load_encoder  # noqa: E402
from imaging.neurovfm_ssl import preprocess as neurovfm_preprocess  # noqa: E402
from imaging.ssl_baselines import augment_intensity, vicreg_loss  # noqa: E402
from imaging.ssl_t1ce_flair import SEQUENCES, PairDataset, ResNet18VICRegPair  # noqa: E402

SPLIT = ROOT / "splits/mgmt_dev_split_v1.csv"
NEUROVFM_WEIGHTS = ROOT / "external_models/full/neurovfm/pytorch_model.bin"
CODE = ["scripts/train_ssl_t1ce_flair.py", "src/imaging/ssl_t1ce_flair.py", "src/imaging/ssl_baselines.py",
        "src/imaging/neurovfm_ssl.py", "src/imaging/volumes.py"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_cases(split_name, limit=None):
    """Cases (patient id + T1ce/FLAIR paths) for one split; no label column is read."""
    with SPLIT.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == split_name]
    cases = []
    for r in rows:
        paths = image_paths(r["cohort"], r["patient_id"])
        if paths is None:
            raise ValueError(f"Missing images for {r['patient_id']}")
        cases.append({"patient_id": r["patient_id"], "cohort": r["cohort"], "paths": {s: paths[s] for s in SEQUENCES}})
    cases.sort(key=lambda c: c["patient_id"])
    return cases[:limit] if limit else cases


def feature_stats(features):
    features = torch.stack(features) if isinstance(features, list) else features
    normalized = torch.nn.functional.normalize(features, dim=1)
    similarity = normalized @ normalized.T
    n = features.shape[0]
    return {"feature_std_mean": float(features.std(0, unbiased=False).mean()),
            "pairwise_cosine_mean": float((similarity.sum() - similarity.diagonal().sum()) / max(1, n * (n - 1))),
            "feature_patients": n}


def save(path, record):
    temp = path.with_suffix(".tmp")
    torch.save(record, temp)
    temp.replace(path)


# ---------------------------------------------------------------- ResNet18-VICReg

def train_resnet(config, train, validation, output, fp, resume, device):
    torch.manual_seed(config["seed"])
    model = ResNet18VICRegPair().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    start_epoch, history = 0, []
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved.get("fingerprints") != fp:
            raise ValueError("Resume checkpoint does not match config, split or code")
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        torch.set_rng_state(saved["torch_rng_state"])
        start_epoch, history = saved["epoch"] + 1, saved["history"]
    weights = (config["invariance_weight"], config["variance_weight"], config["covariance_weight"])
    for epoch in range(start_epoch, config["epochs"]):
        started = time.perf_counter()
        model.train()
        loader = DataLoader(PairDataset(train, config["input_size"]), batch_size=config["batch_size"], shuffle=True,
                            drop_last=True, num_workers=config["workers"],
                            generator=torch.Generator().manual_seed(config["seed"] + epoch))
        losses = []
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss, _ = vicreg_loss(model(augment_intensity(batch, config["noise_std"])),
                                  model(augment_intensity(batch, config["noise_std"])), *weights)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        val_losses, features = [], []
        batch_size = config["batch_size"] + (1 if len(validation) % config["batch_size"] == 1 else 0)
        with torch.no_grad():
            for batch in DataLoader(PairDataset(validation, config["input_size"]), batch_size=batch_size,
                                    num_workers=config["workers"]):
                batch = batch.to(device)
                loss, _ = vicreg_loss(model(augment_intensity(batch, config["noise_std"])),
                                      model(augment_intensity(batch, config["noise_std"])), *weights)
                val_losses.append(float(loss))
                features.append(model.encode(batch)[0].cpu())
        entry = {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "validation_loss": float(np.mean(val_losses)),
                 **feature_stats(torch.cat(features)), "seconds": time.perf_counter() - started}
        history.append(entry)
        record = {"model_state_dict": model.state_dict(), "encoder_state_dict": model.encoder.state_dict(),
                  "optimizer_state_dict": optimizer.state_dict(), "torch_rng_state": torch.get_rng_state(),
                  "epoch": epoch, "history": history, "fingerprints": fp, "config": config,
                  "train_patient_ids": [c["patient_id"] for c in train]}
        save(output / "latest.pt", record)
        torch.save(model.encoder.state_dict(), output / f"encoder_epoch{epoch + 1}.pt")
        (output / "history.json").write_text(json.dumps({"history": history, "fingerprints": fp, "train_patients": len(train),
                                                          "validation_patients": len(validation), "labels_used": False},
                                                         indent=2) + "\n")
        print(json.dumps(entry), flush=True)
    if not history or history[-1]["epoch"] != config["epochs"]:
        return
    torch.save(model.encoder.state_dict(), output / "encoder_final.pt")


def untrained_resnet(config, output):
    """Seed-matched untrained 2-channel encoder: the comparison floor."""
    torch.manual_seed(config["seed"])
    model = ResNet18VICRegPair()
    torch.save(model.encoder.state_dict(), output / "encoder_untrained_seed42.pt")


# ----------------------------------------------------------------------- NeuroVFM

def evaluate_neurovfm(model, cases, config, device, epoch):
    model.eval()
    losses, features = [], []
    with torch.no_grad():
        for case in cases[:config["validation_patients"]]:
            tokens, coords = neurovfm_preprocess(case["paths"][SEQUENCES[epoch % 2]], config["spacing"], config["max_shape"])
            loss, feature = model(tokens.to(device), coords.to(device), config["mask_ratio"])
            losses.append(float(loss))
            features.append(feature.cpu())
    return {"validation_loss": float(np.mean(losses)), **feature_stats(features)}


def train_neurovfm(config, train, validation, output, fp, resume, device, max_steps):
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    model = MaskedJEPA(load_encoder(NEUROVFM_WEIGHTS), config["trainable_blocks"]).to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=config["learning_rate"], weight_decay=config["weight_decay"])
    epoch, position, step, history, epoch_losses = 0, 0, 0, [], []
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if saved.get("fingerprints") != fp:
            raise ValueError("Resume checkpoint does not match config, split or code")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        epoch, position, step, history, epoch_losses = (saved[k] for k in ("epoch", "position", "step", "history", "epoch_losses"))
        torch.set_rng_state(saved["torch_rng_state"])
    total_steps = config["epochs"] * len(train)
    steps_this_run, started = 0, time.perf_counter()

    def checkpoint():
        save(output / "latest.pt", {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
                                    "position": position, "step": step, "history": history, "epoch_losses": epoch_losses,
                                    "torch_rng_state": torch.get_rng_state(), "fingerprints": fp, "config": config,
                                    "checkpoint_type": "neurovfm_masked_jepa_t1ce_flair_v1"})

    while epoch < config["epochs"]:
        order = list(train)
        random.Random(config["seed"] + epoch).shuffle(order)
        for index in range(position, len(order)):
            sequence = SEQUENCES[(epoch + index) % 2]
            tokens, coords = neurovfm_preprocess(order[index]["paths"][sequence], config["spacing"], config["max_shape"])
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model(tokens.to(device), coords.to(device), config["mask_ratio"])
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss: {order[index]['patient_id']}/{sequence}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), config["gradient_clip_norm"])
            optimizer.step()
            model.update_teacher(config["ema_start"] + (config["ema_end"] - config["ema_start"]) * min(1, step / max(1, total_steps - 1)))
            step, steps_this_run, position = step + 1, steps_this_run + 1, index + 1
            epoch_losses.append(float(loss.detach()))
            if step % config["checkpoint_every_steps"] == 0:
                checkpoint()
                print(json.dumps({"epoch": epoch + 1, "position": position, "step": step,
                                  "recent_loss": float(np.mean(epoch_losses[-50:]))}), flush=True)
            if max_steps and steps_this_run >= max_steps:
                checkpoint()
                return
        entry = {"epoch": epoch + 1, "train_loss": float(np.mean(epoch_losses)), "step": step,
                 **evaluate_neurovfm(model, validation, config, device, epoch), "seconds": time.perf_counter() - started}
        history.append(entry)
        epoch, position, epoch_losses = epoch + 1, 0, []
        checkpoint()
        torch.save(model.student.state_dict(), output / f"student_epoch{epoch}.bin")
        (output / "history.json").write_text(json.dumps({"history": history, "fingerprints": fp, "train_patients": len(train),
                                                          "validation_patients": len(validation), "labels_used": False},
                                                         indent=2) + "\n")
        print(json.dumps(entry), flush=True)
    torch.save(model.student.state_dict(), output / "student_final.bin")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--limit-patients", type=int, help="Smoke check only")
    parser.add_argument("--max-steps", type=int, help="NeuroVFM smoke check only")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if tuple(config["sequences"]) != SEQUENCES:
        raise ValueError("This pipeline is T1ce + FLAIR only")
    train = split_cases("train", args.limit_patients)
    validation = split_cases("validation", args.limit_patients)
    fp = {"config_sha256": sha256(args.config), "split_sha256": sha256(SPLIT),
          **{f"code:{p}": sha256(ROOT / p) for p in CODE}, "limit_patients": args.limit_patients}
    if config["backbone"] == "neurovfm":
        fp["neurovfm_weights_sha256"] = sha256(NEUROVFM_WEIGHTS)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(json.dumps({"backbone": config["backbone"], "train_patients": len(train), "validation_patients": len(validation),
                      "device": str(device)}), flush=True)
    if config["backbone"] == "resnet18_vicreg":
        untrained_resnet(config, output)
        train_resnet(config, train, validation, output, fp, args.resume, device)
    elif config["backbone"] == "neurovfm":
        train_neurovfm(config, train, validation, output, fp, args.resume, device, args.max_steps)
    else:
        raise ValueError("Unknown backbone")


if __name__ == "__main__":
    main()
