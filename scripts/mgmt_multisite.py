#!/usr/bin/env python3
"""MGMT experiments on the development cohorts (reports/mgmt_plan.md, "Current scope").

    python scripts/mgmt_multisite.py --run neurovfm_v1

UTSW + UPenn are split once, patient-level, into train / validation / test
(stratified by site x MGMT status; locked in splits/mgmt_dev_split_v1.csv).
Candidates are fitted on train and compared on validation; the single selected
candidate is refitted on train + validation and scored once on the development
test split. UCSF is not touched: it stays the external test set.

Version 1 inputs: MRI-only whole-brain NeuroVFM embeddings (pretrained and
5-epoch UTSW-adapted), raw or per-cohort standardized (label-free). No IDH, age,
sex or masks. Age + sex is fitted the same way as a baseline only.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_arms import ROOT, paired_delta, sha256, to_float  # noqa: E402
from reexperiment import base_logit, fit_base_model  # noqa: E402

FEATURES = ROOT / "outputs/features/compare_arms"
SPLIT = ROOT / "splits/mgmt_dev_split_v1.csv"
OUT = ROOT / "outputs/mgmt_dev"
DEV = ("utsw", "upenn")
ENCODERS = ("neurovfm_pretrained_model_v1", "neurovfm_adapted_5epoch_model_v1")  # NeuroVFM only; tie-break order
TREATMENTS = ("raw", "per_cohort_standardized")  # tie-break order
FRACTIONS = {"train": 0.6, "validation": 0.2, "test": 0.2}
TIE = 0.005
BOOTSTRAPS = 1000


# ---------------------------------------------------------------- data

def labels(cohort):
    with (ROOT / f"data/manifests/labels_{cohort}.csv").open(newline="") as handle:
        return {r["patient_id"]: r for r in csv.DictReader(handle)}


def load_cohort(encoder, cohort):
    """Embeddings (sorted by patient id) and MGMT labels for that cohort."""
    folder = FEATURES / encoder / cohort
    with (folder / "samples.csv").open(newline="") as handle:
        ids = [r["patient_id"] for r in csv.DictReader(handle)]
    X = np.load(folder / "global_features.npy").astype(np.float64)
    order = np.argsort(ids)
    ids, X = [ids[i] for i in order], X[order]
    table = labels(cohort)
    return ids, X, np.array([to_float(table[p]["mgmt"]) for p in ids])


def standardize(X):
    """Label-free per-cohort standardization with the cohort's own moments."""
    std = X.std(0)
    return (X - X.mean(0)) / np.where(std < 1e-8, 1.0, std)


def treat(X, treatment):
    return standardize(X) if treatment == "per_cohort_standardized" else X


def make_split(seed):
    """Patient-level train/validation/test over all UTSW + UPenn patients, stratified by site x MGMT (unknown = stratum)."""
    rows = []
    for cohort in DEV:
        for pid, r in labels(cohort).items():
            rows.append({"patient_id": pid, "cohort": cohort, "mgmt": r["mgmt"]})
    strata = [f"{r['cohort']}:{r['mgmt'] or 'unknown'}" for r in rows]
    idx = np.arange(len(rows))
    rest, test = train_test_split(idx, test_size=FRACTIONS["test"], stratify=strata, random_state=seed)
    val_share = FRACTIONS["validation"] / (FRACTIONS["train"] + FRACTIONS["validation"])
    train, val = train_test_split(rest, test_size=val_share, stratify=[strata[i] for i in rest], random_state=seed)
    for name, part in (("train", train), ("validation", val), ("test", test)):
        for i in part:
            rows[i]["split"] = name
    return sorted(rows, key=lambda r: r["patient_id"])


def load_split(seed):
    if not SPLIT.exists():
        rows = make_split(seed)
        SPLIT.parent.mkdir(parents=True, exist_ok=True)
        with SPLIT.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["patient_id", "cohort", "mgmt", "split"])
            writer.writeheader()
            writer.writerows(rows)
    with SPLIT.open(newline="") as handle:
        return {r["patient_id"]: r["split"] for r in csv.DictReader(handle)}


def assemble(encoder, treatment, split):
    """Stacked development arrays: X, y (MGMT), site, split label, patient ids."""
    parts = [load_cohort(encoder, c) for c in DEV]
    ids = [p for part in parts for p in part[0]]
    X = np.vstack([treat(part[1], treatment) for part in parts])
    y = np.concatenate([part[2] for part in parts])
    site = np.concatenate([[c] * len(part[0]) for c, part in zip(DEV, parts)])
    return X, y, site, np.array([split[p] for p in ids]), ids


# ------------------------------------------------------------- metrics

def auroc_ci(y, z, rng):
    ok = np.isfinite(y)
    y, z = y[ok], z[ok]
    draws = [roc_auc_score(y[i], z[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(BOOTSTRAPS))
             if len(np.unique(y[i])) == 2]
    return {"auroc": float(roc_auc_score(y, z)), "ci_low": float(np.percentile(draws, 2.5)),
            "ci_high": float(np.percentile(draws, 97.5)), "n": int(len(y)), "n_positive": int(y.sum())}


def select(rows):
    """Highest validation AUROC; within TIE of the best, earliest treatment then encoder."""
    best = max(r["validation_auroc"] for r in rows)
    tied = [r for r in rows if best - r["validation_auroc"] < TIE]
    return min(tied, key=lambda r: (TREATMENTS.index(r["treatment"]), ENCODERS.index(r["encoder"])))


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="neurovfm_v1", help="Run name under outputs/mgmt_dev/")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = OUT / args.run
    if out.exists() and any(out.iterdir()):
        parser.error(f"{out} exists; use a new --run name")
    out.mkdir(parents=True)
    split = load_split(args.seed)
    rng = np.random.default_rng(args.seed)

    # 1. Candidates: fit on train, compare on validation (labelled patients only).
    rows = []
    for treatment in TREATMENTS:
        for encoder in ENCODERS:
            X, y, site, part, _ = assemble(encoder, treatment, split)
            tr, va = (part == "train") & np.isfinite(y), (part == "validation") & np.isfinite(y)
            fitted = fit_base_model(X[tr], y[tr], args.seed)
            val = auroc_ci(y[va], base_logit(fitted, X[va]), rng)
            rows.append({"encoder": encoder, "treatment": treatment, "C": fitted["C"],
                         "inner_cv_auroc": fitted["inner_auroc"], "validation_auroc": val["auroc"],
                         "validation_ci": f"[{val['ci_low']:.3f}, {val['ci_high']:.3f}]", "n_validation": val["n"]})
            print(f"{treatment:24} {encoder:34} validation AUROC {val['auroc']:.3f} "
                  f"[{val['ci_low']:.3f}, {val['ci_high']:.3f}] (C={fitted['C']})", flush=True)
    chosen = select(rows)

    # 2. Selected candidate: refit on train + validation, score the development test split once.
    X, y, site, part, ids = assemble(chosen["encoder"], chosen["treatment"], split)
    fit_rows = np.isin(part, ["train", "validation"]) & np.isfinite(y)
    test = (part == "test") & np.isfinite(y)
    final = fit_base_model(X[fit_rows], y[fit_rows], args.seed)
    z = base_logit(final, X)
    result = {"selected": {k: chosen[k] for k in ("encoder", "treatment")}, "selection": chosen,
              "test": auroc_ci(y[test], z[test], rng),
              "test_by_site": {c: auroc_ci(y[test & (site == c)], z[test & (site == c)], rng) for c in DEV}}

    # Age + sex baseline on the same split, and the paired comparison on the test split.
    clin = np.vstack([np.array([[to_float(labels(c)[p]["age"]), to_float(labels(c)[p]["sex"])]
                                for p in load_cohort(chosen["encoder"], c)[0]]) for c in DEV])
    age_sex = fit_base_model(clin[fit_rows], y[fit_rows], args.seed)
    z_as = base_logit(age_sex, clin)
    result["age_sex_test"] = auroc_ci(y[test], z_as[test], rng)
    delta, low, high, n, n_pos, p = paired_delta(y[test], z_as[test], z[test], rng)
    result["mri_minus_age_sex_test"] = {"delta_auroc": delta, "ci_low": low, "ci_high": high, "p": p}

    with (out / "validation.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out / "test_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["patient_id", "site", "split", "mgmt", "mri_logit", "age_sex_logit"])
        writer.writerows((p, s, sp, "" if np.isnan(t) else int(t), float(a), float(b))
                         for p, s, sp, t, a, b in zip(ids, site, part, y, z, z_as) if sp == "test")
    counts = {sp: {c: int(((part == sp) & (site == c) & np.isfinite(y)).sum()) for c in DEV} for sp in FRACTIONS}
    result.update({"split_file": str(SPLIT.relative_to(ROOT)), "split_sha256": sha256(SPLIT),
                   "labelled_counts": counts, "seed": args.seed, "ucsf_used": False,
                   "inputs": "MRI-only whole-brain NeuroVFM embeddings; no IDH, age, sex or masks"})
    (out / "result.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    t = result["test"]
    print(f"[selected] {chosen['encoder']} ({chosen['treatment']}) | dev-test MGMT AUROC {t['auroc']:.3f} "
          f"[{t['ci_low']:.3f}, {t['ci_high']:.3f}] n={t['n']} | age+sex {result['age_sex_test']['auroc']:.3f} | "
          f"MRI - age+sex {delta:+.3f} [{low:+.3f}, {high:+.3f}]", flush=True)
    for c, r in result["test_by_site"].items():
        print(f"    test {c}: {r['auroc']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] n={r['n']}")


if __name__ == "__main__":
    sys.exit(main())
