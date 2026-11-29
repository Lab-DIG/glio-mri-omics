#!/usr/bin/env python3
"""Learning curve and selection-aware permutation tests for the CV MGMT signal (configs/mgmt_signal_checks.json).

    python scripts/mgmt_signal_checks.py learning-curve [--workers 8]
    python scripts/mgmt_signal_checks.py max-permutation
    python scripts/mgmt_signal_checks.py retrain-permutation [--workers 8]
    python scripts/mgmt_signal_checks.py summary

Embedding students of scripts/train_mri_distillation.py (S0, CPU), the same 483 development patients and
5x5 folds. No development-test or UCSF data. Writes outputs/mgmt_signal_checks/.
"""
import argparse
import copy
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "2")
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_distillation as cd  # noqa: E402
import train_mri_distillation as tm  # noqa: E402

ROOT = tm.ROOT
CONFIG = ROOT / "configs/mgmt_signal_checks.json"
OUT = ROOT / "outputs/mgmt_signal_checks"
GRID = {c["id"]: c for c in json.loads(tm.GRID.read_text())["embedding_configs"]}
S0 = [f"C00{i}" for i in range(1, 9)]


def data():
    rows = tm.development_rows()
    return (rows, np.array([r["mgmt"] for r in rows]), np.array([r["cohort"] for r in rows]),
            np.array([r["idh"] == "0" for r in rows]))


def stored(cid):
    return np.load(tm.OUT / "runs" / cid / "oof.npz")["logits"].mean(0)


# ------------------------------------------------------------------ learning curve

def subsample(tr, y, cohort, fraction, seed):
    rng = np.random.default_rng(seed)
    keep = []
    for s in sorted({f"{c}:{t}" for c, t in zip(cohort[tr], y[tr])}):
        members = tr[np.array([f"{c}:{t}" for c, t in zip(cohort[tr], y[tr])]) == s]
        keep.append(rng.permutation(members)[:int(np.ceil(fraction * len(members)))])
    return np.sort(np.concatenate(keep))


def s0_cv(x, y, cohort, idh_mut, population, fraction=1.0):
    """S0 student with the CV of train_mri_distillation.run_config, on a subsample of each training fold."""
    device = torch.device("cpu")
    z = np.full((tm.REPEATS, len(y)), np.nan)
    n_train = []
    for r, split in enumerate(tm.outer_folds(y, cohort)):
        for k, (tr, va) in enumerate(split):
            if population == "idh_wildtype":
                tr = tr[~idh_mut[tr]]
            if fraction < 1.0:
                tr = subsample(tr, y, cohort, fraction, 5000 + 100 * r + k)
            n_train.append(len(tr))
            inner = {e: np.full(len(y), np.nan) for e in tm.EPOCH_CHOICES}
            for itr, iva in tm.inner_folds(tr, y, cohort, r, k):
                preds = tm.fit_predict(x, y, cohort, itr, iva, np.full(len(itr), np.nan, np.float32), None, 0.0, 0.0,
                                       2.0, max(tm.EPOCH_CHOICES), tm.STUDENT_SEEDS[0], device)
                for e, v in preds.items():
                    inner[e][iva] = v
            scores = {e: tm.primary(y[tr], v[tr], cohort[tr]) for e, v in inner.items()}
            e = max(scores, key=lambda key: (scores[key], -key))
            p = np.full(len(tr), np.nan, np.float32)
            z[r, va] = np.mean([tm.fit_predict(x, y, cohort, tr, va, p, None, 0.0, 0.0, 2.0, e, s, device)[e]
                                for s in tm.STUDENT_SEEDS], axis=0)
    return z, n_train


def curve_job(args):
    cid, fraction = args
    torch.set_num_threads(2)
    rows, y, cohort, _ = data()
    idh_mut = np.array([r["idh"] == "1" for r in rows])
    cfg = GRID[cid]
    x = tm.embeddings(cfg["backbone"], [r["patient_id"] for r in rows])
    z, n_train = s0_cv(x, y, cohort, idh_mut, cfg["population"], fraction)
    out = OUT / "learning_curve" / f"{cid}_f{fraction:.2f}.npz"
    np.savez(out, logits=z, n_train=np.array(n_train))
    print(f"{cid} fraction {fraction:.2f}: primary {tm.primary(y, z.mean(0), cohort):.3f} "
          f"(median n_train {int(np.median(n_train))})", flush=True)


def learning_curve(workers):
    spec = json.loads(CONFIG.read_text())["learning_curve"]
    (OUT / "learning_curve").mkdir(parents=True, exist_ok=True)
    jobs = [(c, f) for c in spec["configs"] for f in spec["fractions"]
            if not (OUT / "learning_curve" / f"{c}_f{f:.2f}.npz").exists()]
    with Pool(workers) as pool:
        pool.map(curve_job, jobs, chunksize=1)


# ------------------------------------------------------------------ permutation tests

def fast_primary(z, y_perm, cohort):
    """Primary metric for many label vectors at once: z (n,), y_perm (P, n) -> (P,), rank-based AUROC."""
    out = []
    for c in tm.PRIMARY:
        i = np.flatnonzero(cohort == c)
        ranks = np.argsort(np.argsort(z[i])) + 1.0  # continuous logits, no ties expected
        yp = y_perm[:, i]
        n1 = yp.sum(1)
        n0 = len(i) - n1
        out.append((yp @ ranks - n1 * (n1 + 1) / 2) / (n1 * n0))
    return np.mean(out, axis=0)


def permuted_labels(y, cohort, n, seed, cohorts):
    rng = np.random.default_rng(seed)
    yp = np.tile(y, (n, 1))
    for c in cohorts:
        i = np.flatnonzero(cohort == c)
        for p in range(n):
            yp[p, i] = y[i][rng.permutation(len(i))]
    return yp


def max_permutation():
    rows, y, cohort, _ = data()
    yp = permuted_labels(y, cohort, 10000, 20261102, tm.PRIMARY)
    observed = {c: tm.primary(y, stored(c), cohort) for c in GRID}
    out = {"observed_C005": observed["C005"], "permutations": len(yp)}
    for family, ids in (("S0_8", S0), ("all_120_embedding", sorted(GRID))):
        null = np.max(np.stack([fast_primary(stored(c), yp, cohort) for c in ids]), axis=0)
        out[family] = {"n_configs": len(ids), "best_observed": max(observed[c] for c in ids),
                       "best_config": max(ids, key=lambda c: observed[c]),
                       "null_max_95th": float(np.percentile(null, 95)),
                       "p_C005": float((1 + np.sum(null >= observed["C005"])) / (1 + len(null)))}
    single = fast_primary(stored("C005"), yp, cohort)
    out["single_C005"] = {"null_95th": float(np.percentile(single, 95)),
                          "p": float((1 + np.sum(single >= observed["C005"])) / (1 + len(single)))}
    (OUT / "max_permutation.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def retrain_job(p):
    torch.set_num_threads(2)
    rows, y, cohort, _ = data()
    yp = permuted_labels(y, cohort, 100, 20261103, ("utsw", "upenn", "tcga_lgg"))[p]
    rows_p = copy.deepcopy(rows)
    for r, v in zip(rows_p, yp):
        r["mgmt"] = int(v)
    idh_mut = np.array([r["idh"] == "1" for r in rows])
    x = tm.embeddings("neurovfm_pretrained", [r["patient_id"] for r in rows])
    z, _ = s0_cv(x, yp, cohort, idh_mut, "all")
    value = tm.primary(yp, z.mean(0), cohort)
    (OUT / "retrain_permutation" / f"perm{p:03d}.json").write_text(json.dumps({"permutation": p, "primary": value}) + "\n")
    print(f"permutation {p}: {value:.3f}", flush=True)


def retrain_permutation(workers):
    (OUT / "retrain_permutation").mkdir(parents=True, exist_ok=True)
    todo = [p for p in range(100) if not (OUT / "retrain_permutation" / f"perm{p:03d}.json").exists()]
    with Pool(workers) as pool:
        pool.map(retrain_job, todo, chunksize=1)


# ------------------------------------------------------------------ summary

def summary():
    spec = json.loads(CONFIG.read_text())["learning_curve"]
    rows, y, cohort, idh_wt = data()
    boot = cd.draws(cohort)
    out = {"learning_curve": {}}
    for cid in spec["configs"]:
        z = {f: np.load(OUT / "learning_curve" / f"{cid}_f{f:.2f}.npz") for f in spec["fractions"]}
        block = {f"{f:.2f}": {"primary": tm.primary(y, d["logits"].mean(0), cohort),
                              "primary_mean_over_repeats": float(np.mean([tm.primary(y, v, cohort) for v in d["logits"]])),
                              "median_n_train": int(np.median(d["n_train"]))} for f, d in z.items()}
        block["reproduces_stored_run_max_abs_diff"] = float(np.max(np.abs(z[1.0]["logits"].mean(0) - stored(cid))))
        for lo in (0.5, 0.75):
            dlt = cd.delta(y, cohort, idh_wt, z[1.0]["logits"].mean(0), z[lo]["logits"].mean(0), boot)
            block[f"delta_1.00_minus_{lo:.2f}"] = {k: dlt[k] for k in ("delta", "ci95", "p_boot")}
        out["learning_curve"][cid] = block
    files = sorted((OUT / "retrain_permutation").glob("perm*.json"))
    if files:
        null = np.array([json.loads(f.read_text())["primary"] for f in files])
        obs = tm.primary(y, stored("C005"), cohort)
        out["retrain_permutation_C005"] = {"n": len(null), "observed": obs, "null_mean": float(null.mean()),
                                           "null_95th": float(np.percentile(null, 95)), "null_max": float(null.max()),
                                           "p": float((1 + np.sum(null >= obs)) / (1 + len(null)))}
    if (OUT / "max_permutation.json").exists():
        out["max_permutation"] = json.loads((OUT / "max_permutation.json").read_text())
    (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("learning-curve", "max-permutation", "retrain-permutation", "summary"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "learning-curve":
        learning_curve(args.workers)
    elif args.mode == "max-permutation":
        max_permutation()
    elif args.mode == "retrain-permutation":
        retrain_permutation(args.workers)
    else:
        summary()


if __name__ == "__main__":
    sys.exit(main())
