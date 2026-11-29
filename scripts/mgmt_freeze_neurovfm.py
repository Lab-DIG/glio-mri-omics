#!/usr/bin/env python3
"""Freeze M4, the NeuroVFM-pretrained embedding student, and write sealed logits (amendment 2 of
reports/ucsf_preregistration.md).

    python scripts/mgmt_freeze_neurovfm.py train     # choose epochs, fit 3 seeds, seal dev-test + UCSF logits
    python scripts/mgmt_freeze_neurovfm.py qc        # label-free checks of the sealed logits

M4 = config C005 of configs/tmonet_mri_distill_grid.json (S0, population all) with the student, loss
and hyperparameters of scripts/train_mri_distillation.py:fit_predict, unchanged. Training set: the 483
development patients. Epochs: inner 3-fold CV on all 483 (inner_folds(..., r=0, k=0), seed 0), best
mean within-cohort AUROC over EPOCH_CHOICES, ties to fewer epochs; then seeds 0, 1, 2 on all 483,
logits averaged. M5 = age + sex fitted on the same 483 (scored in score_neurovfm_amendment.py).
Reads development train + validation labels only; no development-test or UCSF label is read here.
"""
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mgmt_finetune as ft  # noqa: E402
import train_mri_distillation as tm  # noqa: E402

ROOT = ft.ROOT
OUT = ROOT / "outputs/mgmt_frozen_neurovfm_v1"
BACKBONE = "neurovfm_pretrained"
SEALED_M1 = ROOT / "outputs/mgmt_frozen_candidate_v1"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ucsf_embeddings():
    folder = tm.FEATURES / BACKBONE / "ucsf"
    x = np.load(folder / "global_features.npy")
    with (folder / "samples.csv").open(newline="") as handle:
        ids = [r["patient_id"] for r in csv.DictReader(handle)]
    return ids, x.astype(np.float32)


def train():
    manifest_path = OUT / "seal_manifest.json"
    if manifest_path.exists():
        raise SystemExit(f"{manifest_path} exists; M4 is frozen once")
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")  # as the CV runs
    rows = tm.development_rows()
    test_rows = [r for r in ft.labelled_rows() if r["split"] == "test"]
    ucsf_ids, x_ucsf = ucsf_embeddings()
    dev_ids, test_ids = [r["patient_id"] for r in rows], [r["patient_id"] for r in test_rows]
    n, n_test = len(rows), len(test_rows)
    x = np.vstack([tm.embeddings(BACKBONE, dev_ids), tm.embeddings(BACKBONE, test_ids), x_ucsf])
    # Labels of the 483 only; the other rows are never indexed by fit_predict's training arguments.
    y = np.concatenate([[r["mgmt"] for r in rows], np.full(n_test + len(ucsf_ids), -1)])
    cohort = np.concatenate([[r["cohort"] for r in rows], np.full(n_test + len(ucsf_ids), "none")])
    train_idx = np.arange(n)

    inner = {e: np.full(n, np.nan) for e in tm.EPOCH_CHOICES}
    folds = tm.inner_folds(train_idx, y, cohort, 0, 0)
    for itr, iva in folds:
        preds = tm.fit_predict(x, y, cohort, itr, iva, np.full(len(itr), np.nan, np.float32), None, 0.0, 0.0, 2.0,
                               max(tm.EPOCH_CHOICES), tm.STUDENT_SEEDS[0], device)
        for e, v in preds.items():
            inner[e][iva] = v
    scores = {e: tm.primary(y[:n], v, cohort[:n]) for e, v in inner.items()}
    epochs = max(scores, key=lambda e: (scores[e], -e))
    print(f"inner CV primary by epochs {scores} -> {epochs}", flush=True)

    captured = []

    class Capture(tm.Student):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            captured.append(self)

    tm.Student = Capture
    eval_idx = np.arange(n, len(x))
    z, weights = [], []
    for seed in tm.STUDENT_SEEDS:
        z.append(tm.fit_predict(x, y, cohort, train_idx, eval_idx, np.full(n, np.nan, np.float32), None, 0.0, 0.0, 2.0,
                                epochs, seed, device)[epochs])
        path = OUT / f"student_seed{seed}.pt"
        torch.save(captured.pop().state_dict(), path)
        weights.append({"file": path.name, "sha256": sha256(path)})
    z = np.array(z)
    mean, std = x[train_idx].mean(0), x[train_idx].std(0) + 1e-6
    np.savez(OUT / "standardisation.npz", mean=mean, std=std)
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "script": "scripts/mgmt_freeze_neurovfm.py",
        "script_sha256": sha256(__file__), "trainer_sha256": sha256(tm.__file__), "config": "C005",
        "backbone": BACKBONE, "n_train": n, "n_train_methylated": int(y[:n].sum()),
        "train_ids_sha256": hashlib.sha256("\n".join(dev_ids).encode()).hexdigest(),
        "inner_cv_primary_by_epochs": scores, "epochs": int(epochs), "student_seeds": list(tm.STUDENT_SEEDS),
        "hyperparameters": {"lr": tm.LR, "weight_decay": tm.WEIGHT_DECAY, "dropout": tm.DROPOUT},
        "embeddings": {c: {"file": str((tm.FEATURES / BACKBONE / c / "global_features.npy").relative_to(ROOT)),
                           "sha256": sha256(tm.FEATURES / BACKBONE / c / "global_features.npy")}
                       for c in ("utsw", "upenn", "tcga_lgg", "ucsf")},
        "standardisation": {"file": "standardisation.npz", "sha256": sha256(OUT / "standardisation.npz")},
        "weights": weights, "labels_read": "development train + validation only; no development-test or UCSF label",
        "preregistration_sha256": json.loads((ROOT / "reports/ucsf_preregistration.sha256.json").read_text())["sha256"],
    }
    for target, ids, part in (("dev_test", test_ids, z[:, :n_test]), ("ucsf", ucsf_ids, z[:, n_test:])):
        path = OUT / f"neurovfm_student_{target}_logits_SEALED.npz"
        np.savez(path, ids=np.array(ids), logits_by_seed=part, logits=part.mean(0))
        manifest[f"{target}_sealed"] = {"file": path.name, "sha256": sha256(path), "n": len(ids),
                                        "finite": bool(np.isfinite(part).all())}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("embeddings", "weights")}, indent=2))


def qc():
    manifest = json.loads((OUT / "seal_manifest.json").read_text())
    out = {"epochs": manifest["epochs"]}
    for target in ("dev_test", "ucsf"):
        d = np.load(OUT / manifest[f"{target}_sealed"]["file"], allow_pickle=False)
        m1 = np.load(SEALED_M1 / f"ssl_head_{target}_logits_SEALED.npz", allow_pickle=False)
        m1 = dict(zip(m1["ids"].tolist(), m1["logits"].tolist()))
        z, ids = d["logits"], d["ids"].tolist()
        common = [i for i in ids if i in m1]
        a = np.array([z[ids.index(i)] for i in common])
        out[target] = {"n": len(z), "finite": bool(np.isfinite(d["logits_by_seed"]).all()),
                       "mean_sd": [float(z.mean()), float(z.std())],
                       "seed_correlations": np.corrcoef(d["logits_by_seed"])[np.triu_indices(3, 1)].round(3).tolist(),
                       "n_shared_with_M1": len(common),
                       "M1_correlation": float(np.corrcoef(a, [m1[i] for i in common])[0, 1])}
    print(json.dumps(out, indent=2))
    (OUT / "qc.json").write_text(json.dumps(out, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("train", "qc"))
    {"train": train, "qc": qc}[parser.parse_args().command]()


if __name__ == "__main__":
    sys.exit(main())
