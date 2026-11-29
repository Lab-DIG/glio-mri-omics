#!/usr/bin/env python3
"""Score one external cohort, once, with the frozen re-experiment models (reports/reexperiment_plan.md, step 5).

    python scripts/score_external.py --cohort upenn
    python scripts/score_external.py --cohort ucsf      # later, when its embeddings exist

Order of operations, enforced in code:
1. Every hash in freeze.json must still match (plan, code, labels, folds, embeddings,
   teachers, frozen models, internal predictions); otherwise nothing runs.
2. The output folder must not exist: each cohort is scored once.
3. Only covariates (age, sex) are read from the label table; predictions for every
   encoder x arm x target, raw and harmonized, are written and sealed (sha256).
4. Only then are outcome labels read and metrics computed. Outcome columns are
   never available before the seal exists.
"""
import argparse
import csv
import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_arms import (BOOTSTRAPS, ROOT, TARGETS, UTSWTeacher, age_strata, bootstrap, paired_delta, plot,  # noqa: E402
                          plot_age_strata, sha256, sigmoid, to_float)

sys.path.insert(0, str(ROOT / "src"))
from imaging.clinical import ucsf_identity  # noqa: E402

RUN = ROOT / "outputs/reexperiment_v1"
FEATURES = ROOT / "outputs/features/compare_arms"
TEACHER_ROOT = ROOT / "outputs/teachers"
MIN_PER_CLASS = 5
UCSF_METADATA = ROOT / "data/metadata/UCSF-PDGM-metadata_v5.csv"
UPENN_SCANNERS = ROOT / "data/metadata/upenn_scanner_by_patient.csv"
UCSF_MGMT_INDEX_CUTOFF = 9  # prevalence-matched definition fixed in the plan before scoring
RESULT_FIELDS = ["variant", "encoder", "arm", "cohort", "target", "metric", "value", "ci_low", "ci_high", "n", "n_pos",
                 "p_value", "p_holm", "note"]


# ---------------------------------------------------------------- guards

def verify_freeze(run_dir, root=ROOT):
    """Return freeze.json if every recorded hash still matches; otherwise refuse."""
    path = Path(run_dir) / "freeze.json"
    if not path.is_file():
        raise SystemExit(f"No freeze record at {path}; run scripts/reexperiment.py first")
    freeze = json.loads(path.read_text())
    changed = [p for p, h in freeze["hashes"].items() if not (Path(root) / p).is_file() or sha256(Path(root) / p) != h]
    if changed:
        raise SystemExit("Frozen inputs changed since the freeze: " + ", ".join(changed))
    return freeze


def read_covariates(path, ids):
    with Path(path).open(newline="") as handle:
        rows = {r["patient_id"]: (r["age"], r["sex"]) for r in csv.DictReader(handle)}
    clinical = np.array([[to_float(rows[p][0]), to_float(rows[p][1])] for p in ids])
    if not np.isfinite(clinical).all():
        raise ValueError("Age and sex must be complete for the external cohort")
    return clinical


def read_outcomes(path, ids, seal_path):
    """Outcome labels; refuses unless predictions have already been sealed."""
    if not Path(seal_path).is_file():
        raise RuntimeError("Outcome labels may only be read after predictions are sealed")
    with Path(path).open(newline="") as handle:
        rows = {r["patient_id"]: r for r in csv.DictReader(handle)}
    return rows, {t: np.array([to_float(rows[p].get(t, "")) for p in ids]) for t in (*TARGETS, "codel")}


def ucsf_mgmt_index_definition(metadata_path, ids, cutoff=UCSF_MGMT_INDEX_CUTOFF):
    """1 if MGMT index >= cutoff, 0 if below, NaN if unknown; baseline exams only."""
    values = {}
    with Path(metadata_path).open(newline="", encoding="utf-8-sig") as handle:
        for r in csv.DictReader(handle):
            patient, status = ucsf_identity(r["ID"])
            if status == "preoperative":
                index = r["MGMT index"].strip()
                values["UCSF-PDGM:" + patient] = float(int(index) >= cutoff) if index.isdigit() else np.nan
    return np.array([values.get(p, np.nan) for p in ids])


def harmonize(X, reference_mean, reference_std):
    """Label-free: map each embedding dimension to the UTSW mean/std using the cohort's own moments."""
    mean, std = X.mean(0), X.std(0)
    return (X - mean) / np.where(std < 1e-8, 1.0, std) * reference_std + reference_mean


# ------------------------------------------------------------ prediction

def load_embeddings(cohort, encoders, features_root=FEATURES):
    ids, X = None, {}
    for encoder in encoders:
        folder = Path(features_root) / encoder / cohort
        with (folder / "samples.csv").open(newline="") as handle:
            sample_ids = [r["patient_id"] for r in csv.DictReader(handle)]
        array = np.load(folder / "global_features.npy").astype(np.float64)
        order = np.argsort(sample_ids)
        sample_ids, array = [sample_ids[i] for i in order], array[order]
        if ids is None:
            ids = sample_ids
        elif sample_ids != ids:
            raise ValueError(f"{encoder} {cohort} patients differ from {encoders[0]}")
        X[encoder] = array
    return ids, X


def predict(frozen, encoders, X, clinical, harmonized):
    """{(encoder, arm, target): logits}; AS and MRI-free teacher cascades under encoder 'none'."""
    age, sex = clinical[:, 0], clinical[:, 1]
    out = {}
    for target, fitted in frozen["AS"].items():
        out[("none", "AS", target)] = fitted["model"].decision_function(clinical) / fitted["tau"]
    tcga = frozen["teachers"]["tcga_reduced"]
    for encoder in encoders:
        Xe = X[encoder]
        if harmonized:
            ref = frozen["harmonization_reference"][encoder]
            Xe = harmonize(Xe, ref["mean"], ref["std"])
        for target, models in frozen["encoders"][encoder].items():
            a = models["A"]["model"].decision_function(Xe) / models["A"]["tau"]
            out[(encoder, "A", target)] = a
            out[(encoder, "ST", target)] = models["ST"].decision_function(np.column_stack([out[("none", "AS", target)], a]))
            for name, b in models["B"].items():
                out[(encoder, f"B:{name}", target)] = b["probe"].logit(Xe)
        out[(encoder, "C:tcga_reduced", "gbm")] = tcga.logit(sigmoid(out[(encoder, "A", "idh")]),
                                                             sigmoid(out[(encoder, "A", "mgmt")]), age, sex)
    return out


def teacher_only_predictions(frozen, ids, clinical):
    data = {"ids": ids, "age": clinical[:, 0], "sex": clinical[:, 1]}
    out = {}
    for name in frozen["teachers"]["utsw"]:
        for head, z in UTSWTeacher(name, TEACHER_ROOT).cascade(data, {}).items():
            out[("none", f"C:{name}", head)] = z
    return out


# --------------------------------------------------------------- metrics

def holm(p_values):
    p = np.asarray(p_values, float)
    adjusted, running = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def metric_rows(variant, cohort, preds, targets, rng):
    rows = []
    for (encoder, arm, target), z in preds.items():
        if target not in targets:
            continue
        y = targets[target]
        if np.isfinite(y).sum() == 0:
            continue
        note = "no MRI input" if encoder == "none" and arm.startswith("C:") else ""
        for metric, value, low, high, n, n_pos in bootstrap(y, z, rng):
            rows.append({"variant": variant, "encoder": encoder, "arm": arm, "cohort": cohort, "target": target,
                         "metric": metric, "value": value, "ci_low": low, "ci_high": high, "n": n, "n_pos": n_pos,
                         "p_value": "", "p_holm": "", "note": note})
    comparisons = []
    for (encoder, arm, target) in preds:
        if encoder == "none" or target not in targets:
            continue
        if arm in ("A", "ST"):
            comparisons.append((encoder, arm, ("none", "AS", target), target))
        elif arm.startswith("B:"):
            comparisons.append((encoder, arm, (encoder, "A", target), target))
        elif arm.startswith("C:"):
            comparisons += [(encoder, arm, (encoder, "A", target), target), (encoder, arm, ("none", "AS", target), target)]
    for target in targets:
        for (encoder, arm, target_) in preds:
            if encoder == "none" and arm.startswith("C:") and target_ == target:
                comparisons.append(("none", arm, ("none", "AS", target), target))
    family = []
    for encoder, arm, ref_key, target in comparisons:
        result = paired_delta(targets[target], preds[ref_key], preds[(encoder, arm, target)], rng)
        if result:
            delta, low, high, n, n_pos, p_value = result
            row = {"variant": variant, "encoder": encoder, "arm": f"{arm}-{ref_key[1]}", "cohort": cohort,
                   "target": target, "metric": "delta_auroc", "value": delta, "ci_low": low, "ci_high": high, "n": n,
                   "n_pos": n_pos, "p_value": p_value, "p_holm": "", "note": "paired patient-level bootstrap"}
            rows.append(row)
            family.append(row)
    for target in targets:  # Holm within variant x cohort x target
        group = [r for r in family if r["target"] == target]
        for r, adj in zip(group, holm([r["p_value"] for r in group])):
            r["p_holm"] = adj
    return rows


def primary_result(y, z, rng):
    """AUROC, bootstrap CI, two-sided bootstrap p for AUROC = 0.5, and the pre-registered success rule."""
    ok = np.isfinite(y)
    y, z = y[ok], z[ok]
    draws = []
    for _ in range(BOOTSTRAPS):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            draws.append(roc_auc_score(y[i], z[i]))
    draws = np.array(draws)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"auroc": roc_auc_score(y, z), "ci_low": low, "ci_high": high, "n": int(len(y)), "n_positive": int(y.sum()),
            "p_two_sided_vs_0.5": float(min(1.0, 2 * min((draws <= 0.5).mean(), (draws >= 0.5).mean()))),
            "success": bool(low > 0.5), "rule": "95% bootstrap CI lower bound > 0.5"}


def group_strata(variant, cohort, preds, targets, groups, group_name, rng):
    """AUROC per group value (e.g. scanner field strength) for every arm; >= MIN_PER_CLASS per class."""
    rows = []
    values = sorted({g for g in groups if g != ""})
    for target, y in targets.items():
        for value in values:
            member = np.array([g == value for g in groups]) & np.isfinite(y)
            n_pos, n = int(y[member].sum()), int(member.sum())
            base = {"variant": variant, "cohort": cohort, "target": target, "stratum": f"{group_name}={value}",
                    "n": n, "n_pos": n_pos}
            if min(n_pos, n - n_pos) < MIN_PER_CLASS:
                rows.append({**base, "encoder": "", "arm": "", "metric": "auroc", "value": np.nan, "ci_low": np.nan,
                             "ci_high": np.nan, "note": f"skipped: fewer than {MIN_PER_CLASS} per class"})
                continue
            for (encoder, arm, target_), z in preds.items():
                if target_ != target:
                    continue
                r = primary_result(y[member], z[member], rng)
                rows.append({**base, "encoder": encoder, "arm": arm, "metric": "auroc", "value": r["auroc"],
                             "ci_low": r["ci_low"], "ci_high": r["ci_high"], "note": ""})
    return rows


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ------------------------------------------------------------------ main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cohort", choices=("upenn", "ucsf"), required=True)
    parser.add_argument("--run-dir", type=Path, default=RUN)
    args = parser.parse_args()
    freeze = verify_freeze(args.run_dir)
    out = args.run_dir / f"external_{args.cohort}"
    if out.exists():
        raise SystemExit(f"{out} exists: {args.cohort} has already been scored (one-time test)")
    with (args.run_dir / "frozen/models.pkl").open("rb") as handle:
        frozen = pickle.load(handle)
    encoders = freeze["encoders"]
    labels_path = ROOT / f"data/manifests/labels_{args.cohort}.csv"

    # Step 3: predictions from covariates and embeddings only, then seal.
    ids, X = load_embeddings(args.cohort, encoders)
    embedding_hashes = {f"{e}/{args.cohort}/{n}": sha256(FEATURES / e / args.cohort / n)
                        for e in encoders for n in ("global_features.npy", "samples.csv")}
    frozen_embeddings = {k: freeze["hashes"].get(f"outputs/features/compare_arms/{k}") for k in embedding_hashes}
    if args.cohort == "upenn" or any(frozen_embeddings.values()):
        for key, h in embedding_hashes.items():
            if frozen_embeddings[key] != h:
                raise SystemExit(f"{args.cohort} embeddings differ from the freeze: {key}")
    clinical = read_covariates(labels_path, ids)
    out.mkdir(parents=True)
    preds = {"raw": predict(frozen, encoders, X, clinical, harmonized=False),
             "harmonized": predict(frozen, encoders, X, clinical, harmonized=True)}
    teacher_only = teacher_only_predictions(frozen, ids, clinical)
    for variant in preds:
        preds[variant].update(teacher_only)
    pred_rows = [{"variant": v, "cohort": args.cohort, "patient_id": p, "encoder": e, "arm": a, "target": t,
                  "logit": float(z_i)}
                 for v, d in preds.items() for (e, a, t), z in d.items() for p, z_i in zip(ids, z)]
    write_csv(out / "predictions.csv", pred_rows, ["variant", "cohort", "patient_id", "encoder", "arm", "target", "logit"])
    seal = {"sealed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "predictions_sha256": sha256(out / "predictions.csv"), "patients": len(ids),
            "embedding_sha256": embedding_hashes, "freeze_sha256": sha256(args.run_dir / "freeze.json")}
    (out / "sealed.json").write_text(json.dumps(seal, indent=2) + "\n")

    # Step 4: outcomes, only now.
    label_rows, targets = read_outcomes(labels_path, ids, out / "sealed.json")
    if args.cohort == "ucsf":
        targets["mgmt_index9"] = ucsf_mgmt_index_definition(UCSF_METADATA, ids)
        for variant in preds:
            for (e, a, t) in list(preds[variant]):
                if t == "mgmt":
                    preds[variant][(e, a, "mgmt_index9")] = preds[variant][(e, a, t)]
    targets = {t: y for t, y in targets.items() if np.isfinite(y).any() and t != "codel"}
    rng = np.random.default_rng(freeze["seed"])
    results = []
    for variant, d in preds.items():
        results += metric_rows(variant, args.cohort, d, targets, rng)
    primary = {"hypothesis": freeze["primary_hypothesis"], "cohort": args.cohort}
    key = (freeze["primary_hypothesis"]["encoder"], "A", "mgmt")
    primary["published_definition"] = primary_result(targets["mgmt"], preds["raw"][key], np.random.default_rng(freeze["seed"]))
    primary["harmonized_sensitivity"] = primary_result(targets["mgmt"], preds["harmonized"][key],
                                                       np.random.default_rng(freeze["seed"]))
    if args.cohort == "ucsf":
        primary["mgmt_index_ge_9"] = primary_result(targets["mgmt_index9"], preds["raw"][(*key[:2], "mgmt_index9")],
                                                    np.random.default_rng(freeze["seed"]))
    primary["confirmatory"] = args.cohort == "upenn"
    write_csv(out / "results.csv", results, RESULT_FIELDS)
    (out / "primary.json").write_text(json.dumps(primary, indent=2, default=float) + "\n")

    # Strata (raw variant): age bands, plus scanner (UPenn) or BraTS linkage (UCSF)
    strata_rows = age_strata([r for r in pred_rows if r["variant"] == "raw"], {args.cohort: label_rows},
                             np.random.default_rng(freeze["seed"] + 7))
    write_csv(out / "age_strata.csv", strata_rows, ["cohort", "target", "stratum", "encoder", "arm", "metric", "value",
                                                   "ci_low", "ci_high", "n", "n_pos", "p_value", "note"])
    plot_age_strata(strata_rows, out / "age_strata.png")
    group_rows = []
    if args.cohort == "upenn":
        with UPENN_SCANNERS.open(newline="") as handle:
            scanners = {r["patient_id"]: r for r in csv.DictReader(handle)}
        for column in ("field_strength_t", "manufacturer"):
            groups = [scanners.get(p, {}).get(column, "") for p in ids]
            group_rows += group_strata("raw", args.cohort, preds["raw"], targets, groups, column,
                                       np.random.default_rng(freeze["seed"] + 11))
    else:
        with UCSF_METADATA.open(newline="", encoding="utf-8-sig") as handle:
            linked = {"UCSF-PDGM:" + ucsf_identity(r["ID"])[0]: ("brats_linked" if r["BraTS21 ID"].strip() else "non_brats")
                      for r in csv.DictReader(handle) if ucsf_identity(r["ID"])[1] == "preoperative"}
        group_rows += group_strata("raw", args.cohort, preds["raw"], targets, [linked.get(p, "") for p in ids],
                                   "brats21", np.random.default_rng(freeze["seed"] + 11))
    write_csv(out / "group_strata.csv", group_rows, ["variant", "cohort", "target", "stratum", "encoder", "arm", "metric",
                                                     "value", "ci_low", "ci_high", "n", "n_pos", "note"])
    plot([r for r in results if r["variant"] == "raw"], out / "results.png")
    (out / "config.json").write_text(json.dumps({
        "cohort": args.cohort, "patients": len(ids), "encoders": encoders, "freeze": str(args.run_dir / "freeze.json"),
        "code_sha256": sha256(Path(__file__)), "min_per_class": MIN_PER_CLASS,
        "ucsf_mgmt_index_cutoff": UCSF_MGMT_INDEX_CUTOFF if args.cohort == "ucsf" else None}, indent=2) + "\n")
    p = primary["published_definition"]
    print(f"[primary] {args.cohort}: {key[0]} MRI-only MGMT AUROC {p['auroc']:.3f} [{p['ci_low']:.3f}, {p['ci_high']:.3f}] "
          f"n={p['n']} ({p['n_positive']} methylated) -> {'SUCCESS' if p['success'] else 'NOT MET'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
