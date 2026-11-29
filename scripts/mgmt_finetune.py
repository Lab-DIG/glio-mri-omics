#!/usr/bin/env python3
"""Supervised MGMT fine-tuning on T1ce + FLAIR (reports/mgmt_plan.md version 3).

    python scripts/mgmt_finetune.py --run finetune_v1

Data: the 604 MGMT-labelled patients of splits/mgmt_dev_split_v2.csv (UTSW,
UPenn, TCGA-LGG). Model: 2-channel ResNet18 (64x64x48) + dropout + linear head.
Grid: initialization (version-2 SSL weights, untrained) x trainable depth (head,
last stage, full) x training population (all labelled; IDH-mutant excluded) x
seeds. Loss: BCE weighted so each class counts equally within each cohort.
Augmentation: left-right flip, small axial rotation/scale, intensity jitter.
Early stopping on validation AUROC. Test-split logits are computed at the best
epoch of every run but written only to a sealed file and never summarized here;
finalists are opened separately. IDH never enters the model; UCSF is not touched.
"""
import argparse
import csv
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from export_external_embeddings import image_paths  # noqa: E402  (unchanged; UTSW/UPenn paths)
from imaging.ssl_baselines import augment_intensity  # noqa: E402
from imaging.ssl_t1ce_flair import ResNet18VICRegPair, preprocess_pair  # noqa: E402

SPLIT = ROOT / "splits/mgmt_dev_split_v2.csv"
LABELS = {"utsw": ROOT / "data/manifests/labels_utsw.csv", "upenn": ROOT / "data/manifests/labels_upenn.csv",
          "tcga_lgg": ROOT / "data/manifests/labels_tcga_lgg.csv"}
TCGA_ROOT = ROOT / "data/TCGA-LGG/Pre-operative_TCGA_LGG_NIfTI_and_Segmentations"
WEIGHTS = {"ssl": ROOT / "outputs/models/mgmt_t1ce_flair_resnet18_vicreg/encoder_final.pt",
           "untrained": ROOT / "outputs/models/mgmt_t1ce_flair_resnet18_vicreg/encoder_untrained_seed42.pt"}
SIZE = (64, 64, 48)  # --size overrides; the cache file name follows the size
OUT = ROOT / "outputs/mgmt_dev"
BATCH, LR_HEAD, LR_ENCODER, WEIGHT_DECAY, MAX_EPOCHS, PATIENCE, DROPOUT = 8, 1e-3, 1e-4, 1e-4, 60, 12, 0.3
ACCUMULATE, AMP = 1, False  # --accumulate / --amp; effective batch = BATCH x ACCUMULATE


def cache_path():
    return ROOT / f"outputs/mgmt_dev/cache/t1ce_flair_{'x'.join(map(str, SIZE))}_v2.npz"


# ------------------------------------------------------------------ data

def paths_for(cohort, patient_id):
    if cohort == "tcga_lgg":
        folder = TCGA_ROOT / patient_id.split(":", 1)[1]
        found = {s: glob.glob(str(folder / f"*_{n}.nii.gz")) for s, n in (("t1ce", "t1Gd"), ("flair", "flair"))}
        if any(len(v) != 1 for v in found.values()):
            raise ValueError(f"Expected one T1Gd and one FLAIR for {patient_id}")
        return {s: v[0] for s, v in found.items()}
    paths = image_paths(cohort, patient_id)
    if paths is None:
        raise ValueError(f"Missing images for {patient_id}")
    return {"t1ce": paths["t1ce"], "flair": paths["flair"]}


def labelled_rows():
    tables = {c: {r["patient_id"]: r for r in csv.DictReader(p.open(newline=""))} for c, p in LABELS.items()}
    rows = []
    for r in csv.DictReader(SPLIT.open(newline="")):
        if r["mgmt"] == "":
            continue
        label = tables[r["cohort"]][r["patient_id"]]
        rows.append({"patient_id": r["patient_id"], "cohort": r["cohort"], "split": r["split"], "mgmt": int(r["mgmt"]),
                     "idh": label["idh"]})
    return rows


class Preprocess(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return i, preprocess_pair(paths_for(r["cohort"], r["patient_id"]), SIZE)


def load_cache(rows, workers):
    ids = [r["patient_id"] for r in rows]
    CACHE = cache_path()
    if CACHE.exists():
        cached = np.load(CACHE, allow_pickle=False)
        if cached["ids"].tolist() == ids:
            return torch.from_numpy(cached["x"].astype(np.float32))
    x = np.zeros((len(rows), 2, *SIZE), np.float16)
    for i, volume in DataLoader(Preprocess(rows), batch_size=None, num_workers=workers):
        x[i] = volume.numpy().astype(np.float16)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, x=x, ids=np.array(ids))
    return torch.from_numpy(x.astype(np.float32))


# ----------------------------------------------------------------- model

class Classifier(nn.Module):
    def __init__(self, init, depth):
        super().__init__()
        base = ResNet18VICRegPair()
        base.encoder.load_state_dict(torch.load(WEIGHTS[init], map_location="cpu", weights_only=True), strict=True)
        self.base, self.depth = base, depth
        self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(512, 1))
        trainable = {"head": [], "last": [base.encoder.layer4], "full": [base.encoder]}[depth]
        for p in base.parameters():
            p.requires_grad_(False)
        for module in trainable:
            for p in module.parameters():
                p.requires_grad_(True)
        self.trainable_modules = trainable

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()  # frozen parts keep their BatchNorm statistics
        for module in self.trainable_modules:
            module.train(mode)
        return self

    def forward(self, x):
        return self.head(self.base.encode(x)[0]).squeeze(1)


def augment(x, generator):
    b = x.shape[0]
    flip = torch.rand(b, generator=generator, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None, None], x.flip(2), x)
    angle = (torch.rand(b, generator=generator, device=x.device) - 0.5) * 2 * math.radians(10)
    scale = 1 + (torch.rand(b, generator=generator, device=x.device) - 0.5) * 0.2
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.zeros(b, 3, 4, device=x.device)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 1, 0], theta[:, 1, 1], theta[:, 2, 2] = cos, -sin, sin, cos, 1 / scale
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return augment_intensity(x, 0.02)


def class_weights(y, cohort):
    """Each class weighs 0.5 within each cohort, so cohort identity can't stand in for methylation."""
    w = np.zeros(len(y), np.float32)
    for c in np.unique(cohort):
        for k in (0, 1):
            m = (cohort == c) & (y == k)
            if m.any():
                w[m] = 0.5 * (cohort == c).sum() / m.sum()
    return w / w.mean()


def predict(model, x, device):
    model.eval()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=AMP):
        return torch.cat([model(x[i:i + 16].to(device)).float().cpu() for i in range(0, len(x), 16)]).numpy()


def run_one(x, y, cohort, idh_mut, split, init, depth, population, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    train = split == "train"
    if population == "idh_wildtype":
        train &= ~idh_mut
    val, test = split == "validation", split == "test"
    model = Classifier(init, depth).to(device)
    groups = [{"params": model.head.parameters(), "lr": LR_HEAD}]
    if depth != "head":
        groups.append({"params": [p for m in model.trainable_modules for p in m.parameters()], "lr": LR_ENCODER})
    optimizer = torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)
    tr_idx = np.flatnonzero(train)
    w = torch.tensor(class_weights(y[tr_idx], cohort[tr_idx]))
    yt = torch.tensor(y[tr_idx], dtype=torch.float32)
    generator = torch.Generator(device=device).manual_seed(seed)
    scaler = torch.cuda.amp.GradScaler(enabled=AMP)
    best = (-1.0, 0, None, None)
    wait = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = np.random.permutation(len(tr_idx))
        optimizer.zero_grad(set_to_none=True)
        for step, start in enumerate(range(0, len(order), BATCH), 1):
            b = order[start:start + BATCH]
            if len(b) < 2:
                continue
            xb = augment(x[tr_idx[b]].to(device), generator)
            with torch.autocast(device.type, dtype=torch.float16, enabled=AMP):
                logits = model(xb)
            loss = (F.binary_cross_entropy_with_logits(logits.float(), yt[b].to(device), reduction="none")
                    * w[b].to(device)).mean() / ACCUMULATE
            scaler.scale(loss).backward()
            if step % ACCUMULATE == 0 or start + BATCH >= len(order):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        z_val = predict(model, x[val], device)
        auc = roc_auc_score(y[val], z_val)
        if auc > best[0] + 1e-4:
            best, wait = (auc, epoch, z_val, predict(model, x[test], device)), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    return {"best_val_auroc": best[0], "best_epoch": best[1], "epochs_run": epoch, "val_logits": best[2],
            "test_logits": best[3], "n_train": int(train.sum())}


def main():
    global MAX_EPOCHS, SIZE, BATCH, ACCUMULATE, AMP
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="finetune_v1")
    parser.add_argument("--inits", nargs="+", default=["ssl", "untrained"])
    parser.add_argument("--depths", nargs="+", default=["head", "last", "full"])
    parser.add_argument("--populations", nargs="+", default=["all", "idh_wildtype"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-epochs", type=int, help="Smoke check only")
    parser.add_argument("--size", nargs=3, type=int, default=list(SIZE), help="Input size, e.g. 128 128 96")
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--accumulate", type=int, default=ACCUMULATE)
    parser.add_argument("--amp", action="store_true", help="Mixed precision (float16 autocast)")
    args = parser.parse_args()
    if args.max_epochs:
        MAX_EPOCHS = args.max_epochs
    SIZE, BATCH, ACCUMULATE, AMP = tuple(args.size), args.batch, args.accumulate, args.amp
    out = OUT / args.run
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} exists; use a new --run name")
    out.mkdir(parents=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = labelled_rows()
    t0 = time.perf_counter()
    x = load_cache(rows, args.workers)
    print(f"cache: {tuple(x.shape)} in {time.perf_counter() - t0:.0f}s", flush=True)
    y = np.array([r["mgmt"] for r in rows])
    cohort = np.array([r["cohort"] for r in rows])
    split = np.array([r["split"] for r in rows])
    idh_mut = np.array([r["idh"] == "1" for r in rows])
    idh_wt = np.array([r["idh"] == "0" for r in rows])
    val = split == "validation"
    results, sealed = [], {}
    for init in args.inits:
        for depth in args.depths:
            for population in args.populations:
                val_logits = []
                for seed in args.seeds:
                    t = time.perf_counter()
                    r = run_one(x, y, cohort, idh_mut, split, init, depth, population, seed, device)
                    key = f"{init}|{depth}|{population}|{seed}"
                    sealed[key] = r["test_logits"]
                    val_logits.append(r["val_logits"])
                    results.append({"init": init, "depth": depth, "population": population, "seed": seed,
                                    "best_val_auroc": r["best_val_auroc"], "best_epoch": r["best_epoch"],
                                    "epochs_run": r["epochs_run"], "n_train": r["n_train"],
                                    "seconds": round(time.perf_counter() - t)})
                    print(f"{key:36} val {r['best_val_auroc']:.3f} (epoch {r['best_epoch']}/{r['epochs_run']}, "
                          f"{time.perf_counter() - t:.0f}s)", flush=True)
                z = np.mean(val_logits, axis=0)
                ens = {"init": init, "depth": depth, "population": population, "seed": "ensemble",
                       "best_val_auroc": roc_auc_score(y[val], z)}
                m = val & idh_wt
                ens["val_auroc_idh_wildtype"] = roc_auc_score(y[m], z[m[val]]) if m.any() else float("nan")
                for c in ("utsw", "upenn", "tcga_lgg"):
                    mc = cohort[val] == c
                    ens[f"val_auroc_{c}"] = roc_auc_score(y[val][mc], z[mc]) if len(set(y[val][mc])) == 2 else float("nan")
                results.append(ens)
                print(f"  -> {init}|{depth}|{population} seed-ensemble val {ens['best_val_auroc']:.3f} "
                      f"(IDH-wt {ens['val_auroc_idh_wildtype']:.3f})", flush=True)
    fields = sorted({k for r in results for k in r}, key=lambda k: (k not in ("init", "depth", "population", "seed"), k))
    with (out / "validation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    np.savez(out / "test_logits_SEALED.npz", ids=np.array([r["patient_id"] for r in rows]),
             test_mask=split == "test", **{k.replace("|", "__"): v for k, v in sealed.items()})
    (out / "config.json").write_text(json.dumps({
        "split": str(SPLIT.relative_to(ROOT)), "size": SIZE, "batch": BATCH, "accumulate": ACCUMULATE, "amp": AMP, "lr_head": LR_HEAD, "lr_encoder": LR_ENCODER,
        "weight_decay": WEIGHT_DECAY, "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "dropout": DROPOUT,
        "grid": {"inits": args.inits, "depths": args.depths, "populations": args.populations, "seeds": args.seeds},
        "labelled_patients": len(rows), "test_logits": "sealed; open only for finalists", "ucsf_used": False,
        "idh_used": "training-population selection only"}, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
