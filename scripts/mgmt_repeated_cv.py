#!/usr/bin/env python3
"""Repeated cross-validation for MGMT on the development train + validation patients.

    python scripts/mgmt_repeated_cv.py --run neurovfm_seq_v1 --sequences t1ce,flair t1,t1ce,t2,flair

Uses the locked split (splits/mgmt_dev_split_v1.csv) and only its train and
validation patients; the development test split and UCSF are not touched. Each
configuration (encoder x sequence set, MRI only) and an age + sex baseline are
evaluated on the same folds: stratified (site x MGMT) K-fold, repeated R times,
with the nested probe learner (C by inner AUROC, temperature scaling).

NeuroVFM patient vectors are four 768-value series blocks in T1, T1ce, T2, FLAIR
order (scripts/export_external_embeddings.py), so a sequence set is a column slice.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_arms import ROOT, sha256, to_float  # noqa: E402
from mgmt_multisite import DEV, OUT, SPLIT, assemble, labels, load_split  # noqa: E402
from reexperiment import base_logit, fit_base_model  # noqa: E402

SERIES = ("t1", "t1ce", "t2", "flair")
SERIES_DIM = 768
BOOTSTRAPS = 1000


def sequence_columns(sequences):
    return np.concatenate([np.arange(SERIES.index(s) * SERIES_DIM, (SERIES.index(s) + 1) * SERIES_DIM) for s in sequences])


def oof_logits(X, y, strata, folds, seed):
    out = np.full(len(y), np.nan)
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, strata):
        out[test] = base_logit(fit_base_model(X[train], y[train], seed), X[test])
    return out


def bootstrap_ci(y, z, rng):
    draws = [roc_auc_score(y[i], z[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(BOOTSTRAPS))
             if len(np.unique(y[i])) == 2]
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--encoders", nargs="+", default=["neurovfm_pretrained_model_v1", "neurovfm_adapted_5epoch_model_v1"])
    parser.add_argument("--sequences", nargs="+", default=["t1ce,flair", "t1,t1ce,t2,flair"],
                        help="Comma-separated sequence sets; the first is the configuration of interest")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = OUT / args.run
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} exists; use a new --run name")
    out.mkdir(parents=True)
    split = load_split(args.seed)
    rng = np.random.default_rng(args.seed)

    # Development rows: train + validation, MGMT labelled.
    configs, data = [], {}
    for encoder in args.encoders:
        X, y, site, part, ids = assemble(encoder, "raw", split)
        keep = np.isin(part, ["train", "validation"]) & np.isfinite(y)
        if X.shape[1] != len(SERIES) * SERIES_DIM:
            raise ValueError(f"{encoder}: expected {len(SERIES) * SERIES_DIM}-d NeuroVFM vectors")
        for seq in args.sequences:
            sequences = seq.split(",")
            data[(encoder, seq)] = X[keep][:, sequence_columns(sequences)]
            configs.append((encoder, seq))
        y_dev, site_dev, ids_dev = y[keep], site[keep], [p for p, k in zip(ids, keep) if k]
    tables = {c: labels(c) for c in DEV}
    clinical = np.array([[to_float(tables[s][p]["age"]), to_float(tables[s][p]["sex"])] for p, s in zip(ids_dev, site_dev)])
    data[("age_sex", "-")] = clinical
    configs.append(("age_sex", "-"))
    strata = np.array([f"{s}:{int(t)}" for s, t in zip(site_dev, y_dev)])

    per_repeat, mean_logit = [], {c: np.zeros(len(y_dev)) for c in configs}
    for r in range(args.repeats):
        row = {"repeat": r}
        for config in configs:
            z = oof_logits(data[config], y_dev, strata, args.folds, args.seed + r)
            mean_logit[config] += z / args.repeats
            row[f"{config[0]}|{config[1]}"] = roc_auc_score(y_dev, z)
            for s in DEV:
                m = site_dev == s
                row[f"{config[0]}|{config[1]}|{s}"] = roc_auc_score(y_dev[m], z[m])
        per_repeat.append(row)
        print(f"repeat {r + 1}/{args.repeats}: " + ", ".join(f"{k.split('|')[0][:13]}|{k.split('|')[1]} {v:.3f}"
                                                            for k, v in row.items() if k.count("|") == 1), flush=True)

    summary = []
    for config in configs:
        key = f"{config[0]}|{config[1]}"
        values = np.array([r[key] for r in per_repeat])
        low, high = bootstrap_ci(y_dev, mean_logit[config], rng)
        entry = {"encoder": config[0], "sequences": config[1], "mean_auroc": float(values.mean()),
                 "sd_over_repeats": float(values.std()), "min": float(values.min()), "max": float(values.max()),
                 "repeat_averaged_auroc": float(roc_auc_score(y_dev, mean_logit[config])),
                 "repeat_averaged_ci": [low, high],
                 **{f"mean_auroc_{s}": float(np.mean([r[f'{key}|{s}'] for r in per_repeat])) for s in DEV}}
        if config[0] != "age_sex":
            base = np.array([r["age_sex|-"] for r in per_repeat])
            entry["delta_vs_age_sex_mean"] = float((values - base).mean())
            entry["delta_vs_age_sex_repeats_positive"] = int(((values - base) > 0).sum())
            ref = f"{config[0]}|{args.sequences[-1]}"
            if key != ref:
                diff = values - np.array([r[ref] for r in per_repeat])
                entry[f"delta_vs_{args.sequences[-1]}_mean"] = float(diff.mean())
                entry[f"delta_vs_{args.sequences[-1]}_repeats_positive"] = int((diff > 0).sum())
        summary.append(entry)

    with (out / "repeated_cv.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_repeat[0]))
        writer.writeheader()
        writer.writerows(per_repeat)
    (out / "summary.json").write_text(json.dumps({
        "configs": summary, "folds": args.folds, "repeats": args.repeats, "seed": args.seed,
        "patients": int(len(y_dev)), "methylated": int(y_dev.sum()), "split_file": str(SPLIT.relative_to(ROOT)),
        "split_sha256": sha256(SPLIT), "development_test_used": False, "ucsf_used": False,
        "note": "SD over repeats reflects fold assignment, not sampling uncertainty; the bootstrap CI is on the "
                "repeat-averaged out-of-fold logit"}, indent=2) + "\n")
    print("\n" + f"{'configuration':48} {'mean AUROC (SD)':>18} {'repeat-avg [95% CI]':>24} {'UTSW':>6} {'UPenn':>6}")
    for e in summary:
        name = f"{e['encoder']} | {e['sequences']}"
        print(f"{name:48} {e['mean_auroc']:.3f} ({e['sd_over_repeats']:.3f})      "
              f"{e['repeat_averaged_auroc']:.3f} [{e['repeat_averaged_ci'][0]:.3f}, {e['repeat_averaged_ci'][1]:.3f}] "
              f"{e['mean_auroc_utsw']:6.3f} {e['mean_auroc_upenn']:6.3f}")


if __name__ == "__main__":
    sys.exit(main())
