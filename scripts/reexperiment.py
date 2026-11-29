#!/usr/bin/env python3
"""Pre-registered re-experiment (reports/reexperiment_plan.md), steps 4.1-4.3.

    python scripts/reexperiment.py --out outputs/reexperiment_v1

1. Internal run: nested 5-outer x 4-inner CV on UTSW for five frozen encoders.
   Arms: A (MRI), AS (age + sex), ST (stacked A + AS), B:<teacher> (distillation),
   C:<teacher> (cascade); targets IDH, MGMT, GBM, plus 1p/19q within IDH-mutant
   patients (A, AS, ST only). UTSW teachers are retrained for every inner fold, so
   no teacher scores a patient whose label it was trained on during selection.
2. Final models: refit every encoder x arm x target on all UTSW.
3. Freeze: models.pkl plus freeze.json, which hashes the plan, code, labels,
   folds, embeddings, teachers, models and internal predictions. External cohorts
   are scored later, once each, by scripts/score_external.py, which refuses to run
   if any hash differs. No external outcome label is read here.

A, AS and ST reuse the nested_stacked_probe.py learner (liblinear logistic
regression, C chosen by inner AUROC, temperature from inner out-of-fold logits,
C=1 logistic stacker), so the internal A/AS/ST numbers reproduce
outputs/compare_arms/stacked_nested_utsw_v1. B uses compare_arms.Probe (the same
L2 logistic objective plus lambda * T^2 * KL), with C taken from arm A's choice
in that fold and lambda chosen by inner AUROC.
"""
import argparse
import copy
import csv
import json
import pickle
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teacher as teacher_mod  # noqa: E402
from compare_arms import (ALL_ENCODERS, DEFAULT_LAMBDA, LAMBDA_GRID, ROOT, TARGETS, TEMPERATURE,  # noqa: E402
                          Probe, ReducedTeacher, UTSWTeacher, age_strata, bootstrap, paired_delta, plot,
                          plot_age_strata, set_seeds, sha256, sigmoid)
from nested_stacked_probe import C_GRID, INNER_FOLDS, OUTER_FOLDS, linear_model, load_inputs, temperature  # noqa: E402

PLAN = ROOT / "reports/reexperiment_plan.md"
FOLDS_FILE = ROOT / "outputs/compare_arms/encoders_utsw_cv/folds.csv"
LABELS = {c: ROOT / f"data/manifests/labels_{c}.csv" for c in ("utsw", "upenn", "ucsf")}
FEATURES = ROOT / "outputs/features/compare_arms"
TEACHER_ROOT = ROOT / "outputs/teachers"
TCGA = ROOT / "data/metadata/tcga_reduced_teacher.csv"
UTSW_TEACHERS = ("utsw_m4", "utsw_m5")
TEACHER_HEADS = {"tcga_reduced": ("gbm",), "utsw_m4": ("gbm", "idh", "mgmt"), "utsw_m5": ("gbm", "idh", "mgmt")}
LAMBDAS = [DEFAULT_LAMBDA] + [l for l in LAMBDA_GRID if l != DEFAULT_LAMBDA]  # default first: ties keep it
COHORT = "utsw_nested"
PRIMARY = {"encoder": "utsw_resnet18_vicreg_epoch5", "arm": "A", "target": "mgmt", "cohort": "upenn",
           "metric": "auroc", "success": "95% bootstrap CI lower bound > 0.5"}
CODE = ["scripts/reexperiment.py", "scripts/score_external.py", "scripts/compare_arms.py",
        "scripts/nested_stacked_probe.py", "scripts/teacher.py", "scripts/export_external_embeddings.py",
        "src/imaging/ssl_baselines.py", "src/imaging/neurovfm_ssl.py", "src/imaging/volumes.py"]
FROZEN_DATA = ["data/manifests/labels_utsw.csv", "data/manifests/labels_upenn.csv", "data/manifests/labels_ucsf.csv",
               "outputs/compare_arms/encoders_utsw_cv/folds.csv", "data/metadata/UCSF-PDGM-metadata_v5.csv",
               "data/metadata/upenn_scanner_by_patient.csv", "data/metadata/tcga_reduced_teacher.csv",
               "outputs/teachers/utsw_m4/teacher.pkl", "outputs/teachers/utsw_m5/teacher.pkl"]


# ----------------------------------------------------------------- learners

def fit_base_model(X, y, seed):
    """nested_stacked_probe.fit_base, returning the fitted model: C by inner AUROC, temperature on OOF."""
    splits = list(StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed).split(X, y))
    candidates = {}
    for C in C_GRID:
        oof = np.full(len(y), np.nan)
        for inner_train, inner_valid in splits:
            oof[inner_valid] = linear_model(C, X[inner_train], y[inner_train]).decision_function(X[inner_valid])
        candidates[C] = (roc_auc_score(y, oof), oof)
    C = max(C_GRID, key=lambda c: candidates[c][0])
    tau = temperature(candidates[C][1], y)
    return {"model": linear_model(C, X, y), "tau": tau, "C": C, "inner_auroc": candidates[C][0],
            "oof": candidates[C][1] / tau}


def base_logit(fitted, X):
    return fitted["model"].decision_function(X) / fitted["tau"]


def fit_stacker(as_oof, a_oof, y, seed):
    stacker = LogisticRegression(C=1.0, solver="liblinear", max_iter=2000, random_state=seed)
    return stacker.fit(np.column_stack([as_oof, a_oof]), y)


def nested_base(X, clinical, y, folds, rows, seed):
    """Nested A, AS, ST. Every row of an outer fold is predicted; training uses labelled rows in `rows` only."""
    out = {arm: np.full(len(y), np.nan) for arm in ("A", "AS", "ST")}
    selection, a_C = [], {}
    for k in range(OUTER_FOLDS):
        train = np.flatnonzero(rows & (folds != k) & np.isfinite(y))
        test = np.flatnonzero(rows & (folds == k))
        fitted = {"AS": fit_base_model(clinical[train], y[train], seed + k),
                  "A": fit_base_model(X[train], y[train], seed + k)}
        out["AS"][test] = base_logit(fitted["AS"], clinical[test])
        out["A"][test] = base_logit(fitted["A"], X[test])
        stacker = fit_stacker(fitted["AS"]["oof"], fitted["A"]["oof"], y[train], seed)
        out["ST"][test] = stacker.decision_function(np.column_stack([out["AS"][test], out["A"][test]]))
        a_C[k] = fitted["A"]["C"]
        selection.append({"outer_fold": k, "train_n": len(train), "train_positive": int(y[train].sum()),
                          **{f"{arm}_C": fitted[arm]["C"] for arm in ("A", "AS")},
                          **{f"{arm}_temperature": fitted[arm]["tau"] for arm in ("A", "AS")},
                          "stacker_coef_AS_A": stacker.coef_[0].tolist()})
    return out, selection, a_C


def inner_splits(folds, idh, seed):
    """Target-independent inner splits of each outer training set (stratified by IDH; unknown = own stratum)."""
    splits = {}
    for k in range(OUTER_FOLDS):
        train = np.flatnonzero(folds != k)
        strata = np.where(np.isnan(idh[train]), 2, idh[train]).astype(int)
        splitter = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed + 500 + k)
        splits[k] = [(train[a], train[b]) for a, b in splitter.split(train, strata)]
    return splits


def nested_distillation(X, y, folds, splits, soft, C_by_fold, seed):
    """B arm: C from arm A's fold choice, lambda by inner AUROC; soft[(k, j)] inner teachers, soft[k] outer teacher."""
    out, selection = np.full(len(y), np.nan), []
    for k in range(OUTER_FOLDS):
        train, test = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        labelled = train[np.isfinite(y[train])]
        scores = {}
        for lam in LAMBDAS:
            oof = np.full(len(y), np.nan)
            for j, (inner_train, inner_valid) in enumerate(splits[k]):
                probe = Probe(C_by_fold[k], lam).fit(X[inner_train], y[inner_train], soft[(k, j)][inner_train],
                                                     seed + 10 * k + j)
                oof[inner_valid] = probe.logit(X[inner_valid])
            scores[lam] = roc_auc_score(y[labelled], oof[labelled])
        lam = max(LAMBDAS, key=lambda l: scores[l])
        out[test] = Probe(C_by_fold[k], lam).fit(X[train], y[train], soft[k][train], seed + k).logit(X[test])
        selection.append({"outer_fold": k, "C": C_by_fold[k], "lambda": lam, "inner_auroc_by_lambda": scores})
    return out, selection


# ----------------------------------------------------------------- teachers

def teacher_frames(ids):
    meta, X = teacher_mod.load_data(LABELS["utsw"])
    order = meta.set_index("patient_id").index.get_indexer(ids)
    if (order < 0).any():
        raise ValueError("Teacher label table does not cover the UTSW patients")
    return meta.iloc[order].reset_index(drop=True), X.iloc[order].reset_index(drop=True)


def inner_teacher_rows(splits, k, j):
    """Rows an inner teacher may train on: the outer training set minus that inner fold's validation rows."""
    return splits[k][j][0]


def utsw_soft_targets(ids, folds, splits, clinical, seed):
    """{teacher: {head: {key: logits for every row}}}; keys (k, j) inner teachers, k outer teachers, 'final'."""
    meta, Xdf = teacher_frames(ids)
    teacher_args = SimpleNamespace(epochs=300, patience=30, batch_size=64)
    age, sex = clinical[:, 0], clinical[:, 1]
    soft = {}
    for name in UTSW_TEACHERS:
        saved = teacher_mod.load_teacher(name, TEACHER_ROOT)
        if any(saved.folds[p] != f for p, f in zip(ids, folds)):
            raise ValueError(f"{name} folds differ from the locked UTSW folds")
        method = saved.bundle["method"]
        per_key = {key: saved.logits(key, age, sex) for key in [*range(OUTER_FOLDS), "final"]}
        for k in range(OUTER_FOLDS):
            for j in range(INNER_FOLDS):
                rows = inner_teacher_rows(splits, k, j)
                prep, net, _ = teacher_mod.train_one(method, meta, Xdf, rows, teacher_args, seed + 1000 + 10 * k + j)
                bundle = {"name": f"{name}_inner_{k}_{j}", "heads": teacher_mod.HEADS, "inputs": teacher_mod.INPUTS,
                          "folds": {}, "models": {"m": (prep.state(), copy.deepcopy(net.state_dict()))}}
                per_key[(k, j)] = teacher_mod.TrainedTeacher(bundle).logits("m", age, sex)
        soft[name] = {head: {key: per_key[key][head] for key in per_key} for head in TEACHER_HEADS[name]}
        print(f"[teachers] {name}: {OUTER_FOLDS * INNER_FOLDS} inner teachers trained", flush=True)
    return soft


def tcga_soft_targets(tcga, targets, clinical):
    t = tcga.logit(targets["idh"], targets["mgmt"], clinical[:, 0], clinical[:, 1])
    return {"gbm": {key: t for key in [*range(OUTER_FOLDS), *[(k, j) for k in range(OUTER_FOLDS)
                                                               for j in range(INNER_FOLDS)], "final"]}}


# ------------------------------------------------------------------ results

def holm(p_values):
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def add_holm(rows):
    """Holm-adjust paired comparisons within each cohort x target family (in place)."""
    families = {}
    for r in rows:
        if r["metric"] == "delta_auroc" and r["p_value"] != "":
            families.setdefault((r.get("variant", ""), r["cohort"], r["target"]), []).append(r)
    for family in families.values():
        for r, adj in zip(family, holm([r["p_value"] for r in family])):
            r["p_holm"] = adj
    return rows


def metric_rows(cohort, predictions, targets, comparisons, rng, notes=None):
    """bootstrap() rows for every (encoder, arm, target) plus paired deltas; predictions[(encoder, arm, target)]."""
    rows = []
    for (encoder, arm, target), z in predictions.items():
        for metric, value, low, high, n, n_pos in bootstrap(targets[target], z, rng):
            rows.append({"encoder": encoder, "arm": arm, "cohort": cohort, "target": target, "metric": metric,
                         "value": value, "ci_low": low, "ci_high": high, "n": n, "n_pos": n_pos, "p_value": "",
                         "p_holm": "", "note": (notes or {}).get((encoder, arm, target), "")})
    for encoder, new, ref, target in comparisons:
        key_new = (encoder if (encoder, new, target) in predictions else "none", new, target)
        key_ref = (encoder if (encoder, ref, target) in predictions else "none", ref, target)
        result = paired_delta(targets[target], predictions[key_ref], predictions[key_new], rng)
        if result:
            delta, low, high, n, n_pos, p_value = result
            rows.append({"encoder": encoder, "arm": f"{new}-{ref}", "cohort": cohort, "target": target,
                         "metric": "delta_auroc", "value": delta, "ci_low": low, "ci_high": high, "n": n,
                         "n_pos": n_pos, "p_value": p_value, "p_holm": "", "note": "paired patient-level bootstrap"})
    return add_holm(rows)


def write_csv(path, rows, fields):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


RESULT_FIELDS = ["encoder", "arm", "cohort", "target", "metric", "value", "ci_low", "ci_high", "n", "n_pos",
                 "p_value", "p_holm", "note"]


# --------------------------------------------------------------------- main

def internal_run(args, ids, folds, targets, codel, clinical, X, tcga, soft_utsw, splits, rng):
    preds, selection, comparisons, notes = {}, {}, [], {}
    every = np.ones(len(ids), bool)
    for encoder in args.encoders:
        a_C = {}
        for target in TARGETS:
            out, sel, a_C[target] = nested_base(X[encoder], clinical, targets[target], folds, every, args.seed)
            selection[f"{encoder}:{target}:base"] = sel
            preds[(encoder, "A", target)], preds[(encoder, "ST", target)] = out["A"], out["ST"]
            preds[("none", "AS", target)] = out["AS"]  # identical for every encoder (no MRI input)
            comparisons += [(encoder, "A", "AS", target), (encoder, "ST", "AS", target)]
        # 1p/19q within IDH-mutant: A, AS, ST only (no external test possible)
        mutant = targets["idh"] == 1
        out, sel, _ = nested_base(X[encoder], clinical, np.where(mutant, codel, np.nan), folds, mutant, args.seed)
        selection[f"{encoder}:codel_idh_mutant:base"] = sel
        for arm in ("A", "ST"):
            preds[(encoder, arm, "codel")] = np.where(mutant, out[arm], np.nan)
        preds[("none", "AS", "codel")] = np.where(mutant, out["AS"], np.nan)
        comparisons += [(encoder, "A", "AS", "codel"), (encoder, "ST", "AS", "codel")]
        # Distillation
        for name in ("tcga_reduced", *UTSW_TEACHERS):
            soft = tcga_soft_targets(tcga, targets, clinical) if name == "tcga_reduced" else soft_utsw[name]
            for head in TEACHER_HEADS[name]:
                out, sel = nested_distillation(X[encoder], targets[head], folds, splits, soft[head], a_C[head], args.seed)
                preds[(encoder, f"B:{name}", head)] = out
                selection[f"{encoder}:{head}:B:{name}"] = sel
                comparisons += [(encoder, f"B:{name}", "A", head)]
        # Cascade with the TCGA teacher uses this encoder's nested A probabilities
        preds[(encoder, "C:tcga_reduced", "gbm")] = tcga.logit(
            sigmoid(preds[(encoder, "A", "idh")]), sigmoid(preds[(encoder, "A", "mgmt")]), clinical[:, 0], clinical[:, 1])
        comparisons += [(encoder, "C:tcga_reduced", "A", "gbm"), (encoder, "C:tcga_reduced", "AS", "gbm")]
        print(f"[internal] {encoder} done", flush=True)
    # MRI-free cascades of the UTSW teachers (fold-k teacher for fold-k patients)
    data = {"ids": ids, "age": clinical[:, 0], "sex": clinical[:, 1]}
    for name in UTSW_TEACHERS:
        for head, z in UTSWTeacher(name, TEACHER_ROOT).cascade(data, {}, folds).items():
            preds[("none", f"C:{name}", head)] = z
            notes[("none", f"C:{name}", head)] = "no MRI input: teacher sees age and sex only"
            comparisons.append(("none", f"C:{name}", "AS", head))
    all_targets = {**targets, "codel": np.where(targets["idh"] == 1, codel, np.nan)}
    rows = metric_rows(COHORT, preds, all_targets, comparisons, rng, notes)
    return preds, rows, selection


def final_models(args, ids, folds, targets, clinical, X, tcga, soft_utsw):
    """Refit every encoder x arm x target on all UTSW. No external data is touched."""
    frozen = {"AS": {}, "encoders": {}, "harmonization_reference": {}, "teachers": {"tcga_reduced": tcga,
              "utsw": list(UTSW_TEACHERS)}, "teacher_heads": TEACHER_HEADS, "threshold_probability": 0.5}
    seed = args.seed + 100
    for target in TARGETS:
        y = targets[target]
        lab = np.isfinite(y)
        frozen["AS"][target] = fit_base_model(clinical[lab], y[lab], seed)
    for encoder in args.encoders:
        Xe = X[encoder]
        frozen["harmonization_reference"][encoder] = {"mean": Xe.mean(0), "std": Xe.std(0)}
        enc = {}
        for target in TARGETS:
            y = targets[target]
            lab = np.isfinite(y)
            a = fit_base_model(Xe[lab], y[lab], seed)
            stacker = fit_stacker(frozen["AS"][target]["oof"], a["oof"], y[lab], args.seed)
            enc[target] = {"A": a, "ST": stacker, "B": {}}
        for name in ("tcga_reduced", *UTSW_TEACHERS):
            soft = tcga_soft_targets(tcga, targets, clinical) if name == "tcga_reduced" else soft_utsw[name]
            for head in TEACHER_HEADS[name]:
                y, C = targets[head], enc[head]["A"]["C"]
                labelled = np.isfinite(y)
                scores = {}
                for lam in LAMBDAS:  # lambda by 5-fold CV over the locked folds, fold-k teachers
                    oof = np.full(len(y), np.nan)
                    for k in range(OUTER_FOLDS):
                        train, test = folds != k, folds == k
                        oof[test] = Probe(C, lam).fit(Xe[train], y[train], soft[head][k][train], seed + k).logit(Xe[test])
                    scores[lam] = roc_auc_score(y[labelled], oof[labelled])
                lam = max(LAMBDAS, key=lambda l: scores[l])
                probe = Probe(C, lam).fit(Xe, y, soft[head]["final"], seed)
                enc[head]["B"][name] = {"probe": probe, "C": C, "lambda": lam, "cv_auroc_by_lambda": scores}
        frozen["encoders"][encoder] = enc
        print(f"[final] {encoder} frozen", flush=True)
    return frozen


def repo_path(path):
    """Path relative to the repository when inside it, else absolute (e.g. a scratch smoke run)."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def hash_inputs(args, out):
    paths = [repo_path(PLAN), *CODE, *FROZEN_DATA]
    # UCSF embeddings are hashed too when they already exist for every encoder (label-free inputs).
    ucsf_ready = all((FEATURES / e / "ucsf/feature_schema.json").is_file() and
                     not json.loads((FEATURES / e / "ucsf/feature_schema.json").read_text()).get("partial_export") and
                     json.loads((FEATURES / e / "ucsf/feature_schema.json").read_text())["patients_embedded"] > 400
                     for e in args.encoders)
    for encoder in args.encoders:
        for cohort in ("utsw", "upenn", *(("ucsf",) if ucsf_ready else ())):
            for name in ("global_features.npy", "samples.csv"):
                paths.append(f"outputs/features/compare_arms/{encoder}/{cohort}/{name}")
    paths += [repo_path(out / "frozen/models.pkl"), repo_path(out / "internal/predictions.csv")]
    return {p: sha256(ROOT / p) for p in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoders", nargs="+", default=list(ALL_ENCODERS))
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/reexperiment_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"{args.out} is not empty; the freeze is written once")
    plan_sha = sha256(PLAN)
    if "draft, not yet frozen" in PLAN.read_text():
        parser.error("Mark the plan as frozen before running (status line)")
    (args.out / "internal").mkdir(parents=True)
    (args.out / "frozen").mkdir()
    set_seeds(args.seed)
    rng = np.random.default_rng(args.seed)

    ids, folds, targets, clinical, X, fingerprints = load_inputs(FEATURES, LABELS["utsw"], FOLDS_FILE, args.encoders)
    with LABELS["utsw"].open(newline="") as handle:
        rows = {r["patient_id"]: r for r in csv.DictReader(handle)}
    codel = np.array([float(rows[p]["codel"]) if rows[p]["codel"] else np.nan for p in ids])
    tcga = ReducedTeacher().fit(TCGA, args.seed)
    splits = inner_splits(folds, targets["idh"], args.seed)
    soft_utsw = utsw_soft_targets(ids, folds, splits, clinical, args.seed)

    preds, results, selection = internal_run(args, ids, folds, targets, codel, clinical, X, tcga, soft_utsw, splits, rng)
    pred_rows = [{"cohort": COHORT, "patient_id": p, "fold": int(f), "encoder": e, "arm": a, "target": t, "logit": float(v)}
                 for (e, a, t), z in preds.items() for p, f, v in zip(ids, folds, z) if np.isfinite(v)]
    internal = args.out / "internal"
    write_csv(internal / "predictions.csv", pred_rows, ["cohort", "patient_id", "fold", "encoder", "arm", "target", "logit"])
    write_csv(internal / "results.csv", results, RESULT_FIELDS)
    (internal / "selection.json").write_text(json.dumps(selection, indent=1, default=float) + "\n")
    strata = age_strata(pred_rows, {COHORT: rows}, np.random.default_rng(args.seed + 7))
    write_csv(internal / "age_strata.csv", strata, ["cohort", "target", "stratum", "encoder", "arm", "metric", "value",
                                                   "ci_low", "ci_high", "n", "n_pos", "p_value", "note"])
    plot(results, internal / "results.png")
    plot_age_strata(strata, internal / "age_strata.png")

    frozen = final_models(args, ids, folds, targets, clinical, X, tcga, soft_utsw)
    with (args.out / "frozen/models.pkl").open("wb") as handle:
        pickle.dump(frozen, handle)
    freeze = {
        "protocol": "reexperiment-v1", "plan": repo_path(PLAN), "plan_sha256": plan_sha,
        "primary_hypothesis": PRIMARY, "encoders": args.encoders, "targets": [*TARGETS, "codel (internal, IDH-mutant)"],
        "arms": ["A", "AS", "ST", *[f"B:{t}" for t in TEACHER_HEADS], *[f"C:{t}" for t in TEACHER_HEADS]],
        "teacher_heads": TEACHER_HEADS, "C_grid": C_GRID, "lambda_grid": LAMBDAS, "distillation_temperature": TEMPERATURE,
        "outer_folds": OUTER_FOLDS, "inner_folds": INNER_FOLDS, "threshold_probability": 0.5,
        "ucsf_mgmt_prevalence_matched_definition": "MGMT index >= 9 (from UCSF-PDGM-metadata_v5.csv)",
        "harmonization_sensitivity": "per-cohort standardization of embeddings to the UTSW mean/std; label-free",
        "seed": args.seed, "utsw_feature_fingerprints": fingerprints,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                     "sklearn": sklearn.__version__, "pandas": pd.__version__},
        "hashes": hash_inputs(args, args.out), "external_scored": [],
    }
    (args.out / "freeze.json").write_text(json.dumps(freeze, indent=2, default=float) + "\n")
    primary = [r for r in results if (r["encoder"], r["arm"], r["target"], r["metric"]) ==
               (PRIMARY["encoder"], "A", "mgmt", "auroc")][0]
    print(f"[freeze] written. Internal primary-model MGMT AUROC {primary['value']:.3f} "
          f"[{primary['ci_low']:.3f}, {primary['ci_high']:.3f}]", flush=True)


if __name__ == "__main__":
    sys.exit(main())
