#!/usr/bin/env python3
"""Freeze the MGMT candidate and write sealed logits (next_steps.md step 6; reports/ucsf_preregistration.md).

    python scripts/mgmt_freeze_candidate.py ucsf-cache     # preprocess UCSF T1c + FLAIR (no labels read)
    python scripts/mgmt_freeze_candidate.py train          # train, save weights, write sealed logits

Models (pre-registered): SSL ResNet18 frozen encoder + head, and its untrained-encoder
counterpart; 64x64x48 T1ce + FLAIR; trained on the train + validation patients of
splits/mgmt_dev_split_v2.csv with MGMT known and IDH not mutant (405); 25 epochs;
seeds 1000-1004, logits averaged over seeds. The training loop is
scripts/mgmt_cv.py:train_checkpoints, unchanged, so every hyperparameter matches the
5x5 CV. Development-test (121) and UCSF logits are written to *_SEALED.npz files and
hashed in seal_manifest.json; no development-test or UCSF label is read here.
"""
import argparse
import copy
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mgmt_cv  # noqa: E402
import mgmt_finetune as ft  # noqa: E402
from export_external_embeddings import image_paths  # noqa: E402

ROOT = ft.ROOT
OUT = ROOT / "outputs/mgmt_frozen_candidate_v1"
UCSF_CACHE = ROOT / "outputs/mgmt_dev/cache/ucsf_t1ce_flair_64x64x48_v1.npz"
MODELS = {"ssl_head": ("ssl", "head"), "untrained_head": ("untrained", "head")}
EPOCHS, SEEDS = 25, (1000, 1001, 1002, 1003, 1004)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ucsf_ids():
    """Patient list from the image folders only (the metadata table is not opened)."""
    return sorted(f"UCSF-PDGM:{p.name[:-len('_nifti')]}" for p in (ROOT / "data/UCSF-PDGM").glob("*_nifti"))


class UcsfPreprocess(Dataset):
    def __init__(self, ids):
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        paths = image_paths("ucsf", self.ids[i])
        if paths is None:
            return i, None
        return i, ft.preprocess_pair({"t1ce": paths["t1ce"], "flair": paths["flair"]}, ft.SIZE)


def ucsf_cache(workers):
    ids = ucsf_ids()
    x = np.zeros((len(ids), 2, *ft.SIZE), np.float16)
    ok = np.zeros(len(ids), bool)
    for i, volume in DataLoader(UcsfPreprocess(ids), batch_size=None, num_workers=workers, collate_fn=lambda b: b):
        if volume is not None:
            x[i], ok[i] = volume.numpy().astype(np.float16), True
    np.savez(UCSF_CACHE, x=x[ok], ids=np.array(ids)[ok])
    print(json.dumps({"ucsf_folders": len(ids), "preprocessed": int(ok.sum()), "missing": np.array(ids)[~ok].tolist(),
                      "cache": str(UCSF_CACHE.relative_to(ROOT))}))


def train(workers):
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"{OUT} exists; the candidate is frozen once")
    OUT.mkdir(parents=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = ft.labelled_rows()
    x = ft.load_cache(rows, workers)
    split = np.array([r["split"] for r in rows])
    cohort = np.array([r["cohort"] for r in rows])
    idh_mut = np.array([r["idh"] == "1" for r in rows])
    dev = np.isin(split, ("train", "validation"))
    train_idx = np.flatnonzero(dev & ~idh_mut)
    test_idx = np.flatnonzero(split == "test")
    # Development labels only; test-row labels are passed to nothing (train_checkpoints indexes y by train_idx).
    y = np.array([r["mgmt"] if d else -1 for r, d in zip(rows, dev)])
    ucsf = np.load(UCSF_CACHE, allow_pickle=False)
    x_ucsf = torch.from_numpy(ucsf["x"].astype(np.float32))
    captured = {}
    original_predict = ft.predict

    def predict_and_capture(model, xv, dev_):
        captured["model"] = copy.deepcopy(model).cpu()
        return original_predict(model, xv, dev_)

    ft.predict = predict_and_capture
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "script": "scripts/mgmt_freeze_candidate.py",
                "script_sha256": sha256(__file__), "epochs": EPOCHS, "seeds": list(SEEDS), "size": ft.SIZE,
                "n_train": int(len(train_idx)), "n_train_methylated": int(y[train_idx].sum()),
                "train_ids_sha256": hashlib.sha256("\n".join(rows[i]["patient_id"] for i in train_idx).encode()).hexdigest(),
                "dev_test_n": int(len(test_idx)), "ucsf_n": int(len(ucsf["ids"])),
                "labels_read": "development train + validation only; no development-test or UCSF label",
                "models": {}}
    for name, (init, depth) in MODELS.items():
        z_test, z_ucsf, weights = [], [], []
        for seed in SEEDS:
            t = time.perf_counter()
            preds = mgmt_cv.train_checkpoints(x, y, cohort, train_idx, test_idx, init, depth, seed, [EPOCHS], device)
            model = captured.pop("model").to(device)
            z_test.append(preds[EPOCHS])
            z_ucsf.append(original_predict(model, x_ucsf, device))
            path = OUT / f"{name}_seed{seed}.pt"
            torch.save(model.cpu().state_dict(), path)
            weights.append({"file": path.name, "sha256": sha256(path)})
            print(f"{name} seed {seed}: {time.perf_counter() - t:.0f}s", flush=True)
        for target, ids, z in (("dev_test", [rows[i]["patient_id"] for i in test_idx], z_test),
                               ("ucsf", ucsf["ids"].tolist(), z_ucsf)):
            path = OUT / f"{name}_{target}_logits_SEALED.npz"
            np.savez(path, ids=np.array(ids), logits_by_seed=np.array(z), logits=np.mean(z, axis=0))
            manifest["models"].setdefault(name, {"init": init, "depth": depth, "weights": weights})[f"{target}_sealed"] = {
                "file": path.name, "sha256": sha256(path), "n": len(ids),
                "finite": bool(np.isfinite(z).all())}
    for target in ("dev_test", "ucsf"):
        a, b = (np.load(OUT / f"{n}_{target}_logits_SEALED.npz")["logits"] for n in MODELS)
        manifest[f"{target}_ssl_vs_untrained_logit_correlation"] = float(np.corrcoef(a, b)[0, 1])  # label-free QC
    (OUT / "seal_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "models"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("ucsf-cache", "train"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    ucsf_cache(args.workers) if args.command == "ucsf-cache" else train(args.workers)


if __name__ == "__main__":
    sys.exit(main())
