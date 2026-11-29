#!/usr/bin/env python3
"""Leakage-aware UTSW comparison of MRI, age/sex, and their stacked logits.

Each outer patient fold is untouched by inner selection, temperature fitting,
and second-level fitting. This evaluates frozen embeddings only; encoders
adapted on UTSW may still have seen outer-fold MRI without labels.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_arms import ALL_ENCODERS, ROOT, TARGETS, paired_delta, sha256


C_GRID = (0.01, 0.1, 1.0, 10.0)
INNER_FOLDS = 4
OUTER_FOLDS = 5
BOOTSTRAPS = 1000


def load_inputs(features_root, labels_path, folds_path, encoders):
    with labels_path.open(newline="") as handle:
        labels = {r["patient_id"]: r for r in csv.DictReader(handle)}
    with folds_path.open(newline="") as handle:
        folds = {r["patient_id"]: int(r["fold"]) for r in csv.DictReader(handle)}
    ids = sorted(folds)
    if len(ids) != 625 or set(ids) != set(labels) or set(folds.values()) != set(range(OUTER_FOLDS)):
        raise ValueError("Expected the locked 625-patient, five-fold UTSW comparison")
    targets = {key: np.array([float(labels[p][key]) if labels[p][key] else np.nan for p in ids])
               for key in TARGETS}
    clinical = np.array([[float(labels[p]["age"]), float(labels[p]["sex"])] for p in ids])
    if not np.isfinite(clinical).all():
        raise ValueError("Age and sex must be complete")
    X = {}
    fingerprints = {}
    for encoder in encoders:
        folder = features_root / encoder / "utsw"
        with (folder / "samples.csv").open(newline="") as handle:
            feature_ids = [r["patient_id"] for r in csv.DictReader(handle)]
        array = np.load(folder / "global_features.npy", mmap_mode="r")
        if len(feature_ids) != len(set(feature_ids)) or set(feature_ids) != set(ids) or len(array) != len(ids):
            raise ValueError(f"Patient mismatch for {encoder}")
        order = {pid: i for i, pid in enumerate(feature_ids)}
        values = np.asarray(array[[order[p] for p in ids]], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite embeddings for {encoder}")
        X[encoder] = values
        fingerprints[encoder] = {
            "features_sha256": sha256(folder / "global_features.npy"),
            "samples_sha256": sha256(folder / "samples.csv"),
            "dimension": values.shape[1],
        }
    return ids, np.array([folds[p] for p in ids]), targets, clinical, X, fingerprints


def linear_model(C, X, y):
    if set(np.unique(y)) != {0.0, 1.0}:
        raise ValueError("Probe training needs both classes")
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, solver="liblinear", max_iter=2000, random_state=42),
    )
    model.fit(X, y)
    return model


def temperature(logits, y):
    def objective(log_tau):
        z = logits / np.exp(log_tau)
        return float(np.logaddexp(0, z).mean() - np.mean(y * z))
    result = minimize_scalar(objective, bounds=(np.log(0.05), np.log(20)), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature fit failed")
    return float(np.exp(result.x))


def fit_base(X_train, y_train, X_test, seed):
    """Tune C by inner OOF AUROC, calibrate on OOF, refit on outer training."""
    splitter = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed)
    splits = list(splitter.split(X_train, y_train))
    candidates = {}
    for C in C_GRID:
        oof = np.full(len(y_train), np.nan)
        for inner_train, inner_valid in splits:
            model = linear_model(C, X_train[inner_train], y_train[inner_train])
            oof[inner_valid] = model.decision_function(X_train[inner_valid])
        if not np.isfinite(oof).all():
            raise ValueError("Missing inner-fold prediction")
        candidates[C] = (roc_auc_score(y_train, oof), oof)
    selected_C = max(C_GRID, key=lambda C: candidates[C][0])
    selected_score, selected_oof = candidates[selected_C]
    tau = temperature(selected_oof, y_train)
    final = linear_model(selected_C, X_train, y_train)
    return selected_oof / tau, final.decision_function(X_test) / tau, {
        "C": selected_C, "inner_auroc": selected_score, "temperature": tau,
    }


def nested_predictions(X, clinical, y, outer_folds, seed):
    output = {arm: np.full(len(y), np.nan) for arm in ("A", "AS", "ST")}
    selection = []
    for fold in range(OUTER_FOLDS):
        train = np.flatnonzero((outer_folds != fold) & np.isfinite(y))
        test = np.flatnonzero((outer_folds == fold) & np.isfinite(y))
        if len(test) == 0 or len(train) == 0 or len(np.unique(y[train])) < 2:
            raise ValueError("Invalid outer fold")
        inner_logits, outer_logits, choices = {}, {}, {}
        for arm, features in (("AS", clinical), ("A", X)):
            inner_logits[arm], outer_logits[arm], choices[arm] = fit_base(
                features[train], y[train], features[test], seed + fold
            )
            output[arm][test] = outer_logits[arm]
        stack_train = np.column_stack([inner_logits["AS"], inner_logits["A"]])
        stack_test = np.column_stack([outer_logits["AS"], outer_logits["A"]])
        stacker = LogisticRegression(C=1.0, solver="liblinear", max_iter=2000, random_state=seed)
        stacker.fit(stack_train, y[train])
        output["ST"][test] = stacker.decision_function(stack_test)
        selection.append({
            "outer_fold": fold, "outer_train_n": len(train), "outer_test_n": len(test),
            "outer_train_positive": int(y[train].sum()), "outer_test_positive": int(y[test].sum()),
            "base": choices, "stacker_coef_AS_A": stacker.coef_[0].tolist(),
            "stacker_intercept": float(stacker.intercept_[0]),
        })
    labelled = np.isfinite(y)
    if not all(np.isfinite(z[labelled]).all() and np.isnan(z[~labelled]).all() for z in output.values()):
        raise ValueError("Outer-fold predictions are incomplete or unlabelled rows were scored")
    return output, selection


def summarize(y, predictions, seed):
    labelled = np.isfinite(y)
    y = y[labelled]
    rng = np.random.default_rng(seed)
    rows = []
    for arm in ("AS", "A", "ST"):
        z = predictions[arm][labelled]
        draws = []
        for _ in range(BOOTSTRAPS):
            index = rng.integers(0, len(y), len(y))
            if len(np.unique(y[index])) == 2:
                draws.append(roc_auc_score(y[index], z[index]))
        rows.append({"arm": arm, "auroc": roc_auc_score(y, z),
                     "ci_low": np.percentile(draws, 2.5), "ci_high": np.percentile(draws, 97.5),
                     "n": len(y), "n_positive": int(y.sum())})
    # Paired draws preserve patient-level correlation among all three arms.
    from compare_arms import BOOTSTRAPS as comparison_bootstraps
    if comparison_bootstraps != BOOTSTRAPS:
        raise ValueError("Bootstrap count differs from compare_arms")
    for arm in ("A", "ST"):
        delta, low, high, n, n_positive, p_value = paired_delta(
            y, predictions["AS"][labelled], predictions[arm][labelled], rng
        )
        rows.append({"arm": f"{arm}-AS", "auroc": delta, "ci_low": low,
                     "ci_high": high, "n": n, "n_positive": n_positive, "p_value": p_value})
    return rows


def write_csv(path, rows, columns):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoders", nargs="+", default=list(ALL_ENCODERS))
    parser.add_argument("--features-root", type=Path, default=ROOT / "outputs/features/compare_arms")
    parser.add_argument("--labels", type=Path, default=ROOT / "data/manifests/labels_utsw.csv")
    parser.add_argument("--outer-folds", type=Path, default=ROOT / "outputs/compare_arms/encoders_utsw_cv/folds.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/compare_arms/stacked_nested_utsw_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if len(args.encoders) != len(set(args.encoders)) or any(e not in ALL_ENCODERS for e in args.encoders):
        parser.error("Encoders must be distinct members of the five non-BraT baselines")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Output directory is not empty")
    args.out.mkdir(parents=True, exist_ok=True)
    ids, folds, targets, clinical, features, fingerprints = load_inputs(
        args.features_root, args.labels, args.outer_folds, args.encoders
    )
    results, predictions, selections = [], [], {}
    for target in TARGETS:
        for encoder in args.encoders:
            output, choices = nested_predictions(features[encoder], clinical, targets[target], folds, args.seed)
            selections[f"{encoder}:{target}"] = choices
            for row in summarize(targets[target], output, args.seed + TARGETS.index(target)):
                results.append({"encoder": encoder, "target": target, **row})
            for arm, z in output.items():
                predictions.extend({"patient_id": pid, "fold": int(fold), "encoder": encoder,
                                    "target": target, "arm": arm, "logit": float(value)}
                                   for pid, fold, value in zip(ids, folds, z) if np.isfinite(value))
            delta = results[-1]
            print(f"{target} {encoder}: stacked - age/sex = {delta['auroc']:+.3f} "
                  f"[{delta['ci_low']:+.3f}, {delta['ci_high']:+.3f}]", flush=True)
    write_csv(args.out / "results.csv", results,
              ["encoder", "target", "arm", "auroc", "ci_low", "ci_high", "n", "n_positive", "p_value"])
    write_csv(args.out / "predictions.csv", predictions,
              ["patient_id", "fold", "encoder", "target", "arm", "logit"])
    (args.out / "selection.json").write_text(json.dumps(selections, indent=2) + "\n")
    (args.out / "config.json").write_text(json.dumps({
        "protocol": "nested-5x4-stacked-v1", "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS, "C_grid": C_GRID, "stacker_C": 1.0,
        "seed": args.seed, "bootstraps": BOOTSTRAPS,
        "labels_sha256": sha256(args.labels), "folds_sha256": sha256(args.outer_folds),
        "features": fingerprints, "code_sha256": sha256(__file__),
        "external_scored": False,
        "caveat": "UTSW-adapted encoders saw some outer-fold MRI without labels during SSL",
    }, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
