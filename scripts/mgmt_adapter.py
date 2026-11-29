#!/usr/bin/env python3
"""Frozen backbone + small adapter + MGMT classifier (ssl.md downstream; reports/mgmt_plan.md version 2).

    python scripts/mgmt_adapter.py --run t1ce_flair_adapter_v1

Same locked split as version 1 (splits/mgmt_dev_split_v1.csv). For each T1ce +
FLAIR backbone: standardize embeddings on train; adapter = Linear(d, 64) -> GELU ->
Dropout -> Linear(64, 1); AdamW, BCE; early stopping on validation AUROC; settings
(weight decay x dropout) chosen on validation; each setting is a 5-seed ensemble.
All four backbones are then scored once on the development test split (the
pre-declared comparisons are SSL vs untrained ResNet and adapted vs pretrained
NeuroVFM), with an age + sex logistic baseline and a logistic probe on the same
embeddings for reference. UCSF is not touched.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_arms import ROOT, paired_delta, sha256, to_float  # noqa: E402
from mgmt_multisite import DEV, OUT, SPLIT, auroc_ci, labels, load_split  # noqa: E402
from reexperiment import base_logit, fit_base_model  # noqa: E402

FEATURES = ROOT / "outputs/features/mgmt_t1ce_flair"
BACKBONES = ("resnet_ssl", "resnet_untrained", "neurovfm_adapted", "neurovfm_pretrained")
COMPARISONS = (("resnet_ssl", "resnet_untrained"), ("neurovfm_adapted", "neurovfm_pretrained"))
GRID = [{"weight_decay": wd, "dropout": p} for wd in (1e-4, 1e-2, 1e-1) for p in (0.2, 0.5)]
SEEDS = (0, 1, 2, 3, 4)
HIDDEN, LR, MAX_EPOCHS, PATIENCE = 64, 1e-3, 300, 30


def load(backbone, split):
    ids, X, y, site, part = [], [], [], [], []
    for cohort in DEV:
        folder = FEATURES / backbone / cohort
        with (folder / "samples.csv").open(newline="") as handle:
            cohort_ids = [r["patient_id"] for r in csv.DictReader(handle)]
        table = labels(cohort)
        X.append(np.load(folder / "global_features.npy").astype(np.float32))
        ids += cohort_ids
        y += [to_float(table[p]["mgmt"]) for p in cohort_ids]
        site += [cohort] * len(cohort_ids)
        part += [split[p] for p in cohort_ids]
    return ids, np.vstack(X), np.array(y), np.array(site), np.array(part)


def train_adapter(X_tr, y_tr, X_va, y_va, setting, seed):
    """Returns the early-stopped model (best validation AUROC) and that AUROC."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(X_tr.shape[1], HIDDEN), nn.GELU(), nn.Dropout(setting["dropout"]), nn.Linear(HIDDEN, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=setting["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    Xt, yt, Xv = torch.tensor(X_tr), torch.tensor(y_tr, dtype=torch.float32), torch.tensor(X_va)
    best, best_state, wait = -1.0, None, 0
    for _ in range(MAX_EPOCHS):
        model.train()
        optimizer.zero_grad()
        loss_fn(model(Xt).squeeze(1), yt).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            auc = roc_auc_score(y_va, model(Xv).squeeze(1).numpy())
        if auc > best + 1e-4:
            best, best_state, wait = auc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model.eval(), best


def ensemble_logits(models, X):
    with torch.no_grad():
        return np.mean([m(torch.tensor(X)).squeeze(1).numpy() for m in models], axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="t1ce_flair_adapter_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = OUT / args.run
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} exists; use a new --run name")
    out.mkdir(parents=True)
    torch.use_deterministic_algorithms(True)
    split = load_split(args.seed)
    rng = np.random.default_rng(args.seed)
    validation_rows, test_logits, results = [], {}, {}
    for backbone in BACKBONES:
        ids, X, y, site, part = load(backbone, split)
        tr, va, te = [(part == p) & np.isfinite(y) for p in ("train", "validation", "test")]
        mean, std = X[tr].mean(0), X[tr].std(0)
        Xs = (X - mean) / np.where(std < 1e-8, 1.0, std)
        best = None
        for setting in GRID:
            models = [train_adapter(Xs[tr], y[tr], Xs[va], y[va], setting, s)[0] for s in SEEDS]
            val_auc = roc_auc_score(y[va], ensemble_logits(models, Xs[va]))
            validation_rows.append({"backbone": backbone, **setting, "validation_auroc": val_auc})
            print(f"{backbone:20} wd={setting['weight_decay']:<7} dropout={setting['dropout']:<4} validation AUROC {val_auc:.3f}",
                  flush=True)
            if best is None or val_auc > best[0] + 1e-9:
                best = (val_auc, setting, models)
        z = ensemble_logits(best[2], Xs)
        probe = fit_base_model(X[tr], y[tr], args.seed)  # logistic reference on the same embeddings
        z_probe = base_logit(probe, X)
        test_logits[backbone] = z
        results[backbone] = {"selected_setting": best[1], "validation_auroc": best[0],
                             "test_adapter": auroc_ci(y[te], z[te], rng),
                             "test_adapter_by_site": {c: auroc_ci(y[te & (site == c)], z[te & (site == c)], rng) for c in DEV},
                             "test_logistic_probe": auroc_ci(y[te], z_probe[te], rng), "dimension": int(X.shape[1])}
        r = results[backbone]
        print(f"[test] {backbone:20} adapter {r['test_adapter']['auroc']:.3f} [{r['test_adapter']['ci_low']:.3f}, "
              f"{r['test_adapter']['ci_high']:.3f}] | logistic {r['test_logistic_probe']['auroc']:.3f}", flush=True)
        y_ref, te_ref, site_ref, ids_ref = y, te, site, ids

    # Age + sex baseline (same split, train only) and paired comparisons on the test split.
    tables = {c: labels(c) for c in DEV}
    clin = np.array([[to_float(tables[s][p]["age"]), to_float(tables[s][p]["sex"])] for p, s in zip(ids_ref, site_ref)])
    tr = (np.array([split[p] for p in ids_ref]) == "train") & np.isfinite(y_ref)
    z_as = base_logit(fit_base_model(clin[tr], y_ref[tr], args.seed), clin)
    results["age_sex"] = {"test": auroc_ci(y_ref[te_ref], z_as[te_ref], rng)}
    paired = {}
    for new, ref in [*COMPARISONS, *[(b, "age_sex") for b in BACKBONES]]:
        z_ref = z_as if ref == "age_sex" else test_logits[ref]
        delta, low, high, n, n_pos, p = paired_delta(y_ref[te_ref], z_ref[te_ref], test_logits[new][te_ref], rng)
        paired[f"{new} - {ref}"] = {"delta_auroc": delta, "ci_low": low, "ci_high": high, "p": p}
    results["paired_test"] = paired

    with (out / "validation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(validation_rows[0]))
        writer.writeheader()
        writer.writerows(validation_rows)
    with (out / "test_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["patient_id", "site", "mgmt", *BACKBONES, "age_sex"])
        for i in np.flatnonzero(te_ref):
            writer.writerow([ids_ref[i], site_ref[i], int(y_ref[i]), *[float(test_logits[b][i]) for b in BACKBONES], float(z_as[i])])
    results.update({"split_sha256": sha256(SPLIT), "grid": GRID, "seeds": SEEDS, "hidden": HIDDEN, "lr": LR,
                    "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "ucsf_used": False, "inputs": "T1ce + FLAIR only"})
    (out / "result.json").write_text(json.dumps(results, indent=2, default=float) + "\n")
    print(f"[test] age+sex {results['age_sex']['test']['auroc']:.3f}")
    for k, v in paired.items():
        print(f"  {k:42} delta {v['delta_auroc']:+.3f} [{v['ci_low']:+.3f}, {v['ci_high']:+.3f}]")


if __name__ == "__main__":
    sys.exit(main())
