#!/usr/bin/env python3
"""Repeated cross-validation for MGMT fine-tuning protocols (reports/mgmt_plan.md, decisions 2026-10-30).

    python scripts/mgmt_cv.py --run cv_shortlist_v1 --protocols ssl:last:idh_wildtype ssl:last:all

Patients: the train + validation splits of splits/mgmt_dev_split_v2.csv with MGMT
known (483). The development test split is never predicted here. Folds: K-fold x R
repeats, stratified by cohort x MGMT. A protocol is init:depth:population (see
scripts/mgmt_finetune.py), trained with the same model, augmentation and
cohort-wise class-balanced loss, for a fixed number of epochs; out-of-fold logits
are saved at several epoch checkpoints and the epoch count is chosen by CV.

Primary metric: mean of the within-cohort AUROCs of UTSW and UPenn, computed on each
repeat's pooled out-of-fold logits, averaged over repeats. Secondary: IDH-wildtype
AUROC, pooled AUROC, TCGA-LGG AUROC (few unmethylated patients). Age + sex
(logistic regression) is scored on the same folds as the baseline.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mgmt_finetune as ft  # noqa: E402
from compare_arms import to_float  # noqa: E402
from reexperiment import base_logit, fit_base_model  # noqa: E402

OUT = ft.ROOT / "outputs/mgmt_cv"
PRIMARY_COHORTS = ("utsw", "upenn")
BOOTSTRAPS = 1000


def train_checkpoints(x, y, cohort, train_idx, val_idx, init, depth, seed, checkpoints, device):
    """Train for max(checkpoints) epochs; return {epoch: validation-fold logits}."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ft.Classifier(init, depth).to(device)
    groups = [{"params": model.head.parameters(), "lr": ft.LR_HEAD}]
    if depth != "head":
        groups.append({"params": [p for m in model.trainable_modules for p in m.parameters()], "lr": ft.LR_ENCODER})
    optimizer = torch.optim.AdamW(groups, weight_decay=ft.WEIGHT_DECAY)
    w = torch.tensor(ft.class_weights(y[train_idx], cohort[train_idx]))
    yt = torch.tensor(y[train_idx], dtype=torch.float32)
    generator = torch.Generator(device=device).manual_seed(seed)
    scaler = torch.cuda.amp.GradScaler(enabled=ft.AMP)
    out = {}
    for epoch in range(1, max(checkpoints) + 1):
        model.train()
        order = np.random.permutation(len(train_idx))
        optimizer.zero_grad(set_to_none=True)
        for step, start in enumerate(range(0, len(order), ft.BATCH), 1):
            b = order[start:start + ft.BATCH]
            if len(b) < 2:
                continue
            xb = ft.augment(x[train_idx[b]].to(device), generator)
            with torch.autocast(device.type, dtype=torch.float16, enabled=ft.AMP):
                logits = model(xb)
            loss = (F.binary_cross_entropy_with_logits(logits.float(), yt[b].to(device), reduction="none")
                    * w[b].to(device)).mean() / ft.ACCUMULATE
            scaler.scale(loss).backward()
            if step % ft.ACCUMULATE == 0 or start + ft.BATCH >= len(order):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        if epoch in checkpoints:
            out[epoch] = ft.predict(model, x[val_idx], device)
    return out


def metrics(y, z, cohort, idh_wt):
    m = {}
    for c in ("utsw", "upenn", "tcga_lgg"):
        k = cohort == c
        m[f"auroc_{c}"] = roc_auc_score(y[k], z[k]) if len(set(y[k])) == 2 else float("nan")
    m["primary_mean_within_cohort"] = float(np.mean([m[f"auroc_{c}"] for c in PRIMARY_COHORTS]))
    m["auroc_idh_wildtype"] = roc_auc_score(y[idh_wt], z[idh_wt])
    m["auroc_pooled"] = roc_auc_score(y, z)
    return m


def bootstrap_primary(y, z, cohort, rng):
    """Patient-bootstrap CI of the primary metric on repeat-averaged logits (resampling within cohort)."""
    draws = []
    idx = {c: np.flatnonzero(cohort == c) for c in PRIMARY_COHORTS}
    for _ in range(BOOTSTRAPS):
        values = []
        for c, i in idx.items():
            s = rng.choice(i, len(i))
            if len(set(y[s])) == 2:
                values.append(roc_auc_score(y[s], z[s]))
        if len(values) == len(idx):
            draws.append(np.mean(values))
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))], np.array(draws)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--protocols", nargs="+", required=True, help="init:depth:population, e.g. ssl:last:idh_wildtype")
    parser.add_argument("--checkpoints", nargs="+", type=int, default=[5, 10, 15, 20, 25, 30])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", nargs=3, type=int, default=list(ft.SIZE))
    parser.add_argument("--batch", type=int, default=ft.BATCH)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    ft.SIZE, ft.BATCH, ft.ACCUMULATE, ft.AMP = tuple(args.size), args.batch, args.accumulate, args.amp
    out = OUT / args.run
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} exists; use a new --run name")
    out.mkdir(parents=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = ft.labelled_rows()
    x_all = ft.load_cache(rows, args.workers)
    dev = np.array([r["split"] in ("train", "validation") for r in rows])
    rows = [r for r, d in zip(rows, dev) if d]
    x = x_all[torch.from_numpy(np.flatnonzero(dev))]
    del x_all
    y = np.array([r["mgmt"] for r in rows])
    cohort = np.array([r["cohort"] for r in rows])
    idh_mut = np.array([r["idh"] == "1" for r in rows])
    idh_wt = np.array([r["idh"] == "0" for r in rows])
    strata = np.array([f"{c}:{t}" for c, t in zip(cohort, y)])
    tables = {c: {r["patient_id"]: r for r in csv.DictReader(p.open(newline=""))} for c, p in ft.LABELS.items()}
    clinical = np.array([[to_float(tables[r["cohort"]][r["patient_id"]]["age"]), to_float(tables[r["cohort"]][r["patient_id"]]["sex"])]
                         for r in rows])
    clinical_ok = np.isfinite(clinical).all(1)
    print(f"development patients: {len(rows)} ({int(y.sum())} methylated); protocols: {args.protocols}", flush=True)

    folds = [list(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed + r).split(np.zeros(len(y)), strata))
             for r in range(args.repeats)]
    oof = {}
    # Age + sex baseline on the same folds (patients without age/sex are dropped from its training only).
    z_as = np.full((args.repeats, len(y)), np.nan)
    for r, split in enumerate(folds):
        for tr, va in split:
            tr = tr[clinical_ok[tr]]
            model = fit_base_model(clinical[tr], y[tr], args.seed)
            z_as[r, va] = base_logit(model, np.nan_to_num(clinical[va], nan=np.nanmedian(clinical[tr], axis=0)))
    oof["age_sex"] = {0: z_as}

    for protocol in args.protocols:
        init, depth, population = protocol.split(":")
        z = {e: np.full((args.repeats, len(y)), np.nan) for e in args.checkpoints}
        for r, split in enumerate(folds):
            for k, (tr, va) in enumerate(split):
                t = time.perf_counter()
                if population == "idh_wildtype":
                    tr = tr[~idh_mut[tr]]
                preds = train_checkpoints(x, y, cohort, tr, va, init, depth, args.seed + 100 * r + k, args.checkpoints, device)
                for e, v in preds.items():
                    z[e][r, va] = v
                print(f"{protocol} repeat {r + 1}/{args.repeats} fold {k + 1}/{args.folds}: {time.perf_counter() - t:.0f}s", flush=True)
        oof[protocol] = z

    rng = np.random.default_rng(args.seed)
    summary, per_repeat = {}, []
    for name, by_epoch in oof.items():
        best = None
        for e, z in by_epoch.items():
            reps = [metrics(y, z[r], cohort, idh_wt) for r in range(args.repeats)]
            mean = {k: float(np.nanmean([m[k] for m in reps])) for k in reps[0]}
            sd = float(np.std([m["primary_mean_within_cohort"] for m in reps]))
            for r, m in enumerate(reps):
                per_repeat.append({"protocol": name, "epochs": e, "repeat": r, **m})
            if best is None or mean["primary_mean_within_cohort"] > best[1]["primary_mean_within_cohort"]:
                best = (e, mean, sd)
        e, mean, sd = best
        z_avg = by_epoch[e].mean(0)
        ci, _ = bootstrap_primary(y, z_avg, cohort, rng)
        summary[name] = {"chosen_epochs": e, **mean, "primary_sd_over_repeats": sd, "primary_ci_repeat_averaged": ci}
    reference = summary["age_sex"]
    for name in summary:
        if name == "age_sex":
            continue
        e = summary[name]["chosen_epochs"]
        diff = [m["primary_mean_within_cohort"] - n["primary_mean_within_cohort"]
                for m, n in zip([x_ for x_ in per_repeat if x_["protocol"] == name and x_["epochs"] == e],
                                [x_ for x_ in per_repeat if x_["protocol"] == "age_sex"])]
        summary[name]["delta_vs_age_sex_mean"] = float(np.mean(diff))
        summary[name]["delta_vs_age_sex_repeats_positive"] = int(np.sum(np.array(diff) > 0))
    np.savez(out / "oof.npz", y=y, cohort=cohort, idh_wt=idh_wt, ids=np.array([r["patient_id"] for r in rows]),
             **{f"{n.replace(':', '__')}__e{e}": z for n, d in oof.items() for e, z in d.items()})
    with (out / "per_repeat.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_repeat[0]))
        writer.writeheader()
        writer.writerows(per_repeat)
    (out / "summary.json").write_text(json.dumps({
        "summary": summary, "folds": args.folds, "repeats": args.repeats, "checkpoints": args.checkpoints,
        "size": ft.SIZE, "batch": ft.BATCH, "accumulate": ft.ACCUMULATE, "amp": ft.AMP, "seed": args.seed,
        "patients": len(y), "methylated": int(y.sum()), "test_split_used": False, "ucsf_used": False,
        "primary": "mean within-cohort AUROC (UTSW, UPenn) on pooled out-of-fold logits, averaged over repeats",
        "note": "chosen_epochs is selected by the same CV (mild optimism); CI is a patient bootstrap of the "
                "repeat-averaged logits"}, indent=2, default=float) + "\n")
    print(f"\n{'protocol':32} {'epochs':>6} {'primary (SD)':>15} {'95% CI':>17} {'IDH-wt':>7} {'pooled':>7} {'TCGA':>6} {'vs age+sex':>11}")
    for name, s in summary.items():
        delta = f"{s['delta_vs_age_sex_mean']:+.3f}" if "delta_vs_age_sex_mean" in s else ""
        print(f"{name:32} {s['chosen_epochs']:>6} {s['primary_mean_within_cohort']:.3f} ({s['primary_sd_over_repeats']:.3f})"
              f"  [{s['primary_ci_repeat_averaged'][0]:.3f}, {s['primary_ci_repeat_averaged'][1]:.3f}] "
              f"{s['auroc_idh_wildtype']:7.3f} {s['auroc_pooled']:7.3f} {s['auroc_tcga_lgg']:6.3f} {delta:>11}")


if __name__ == "__main__":
    sys.exit(main())
