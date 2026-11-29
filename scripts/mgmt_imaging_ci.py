#!/usr/bin/env python3
"""Patient-bootstrap 95% CIs for the imaging-encoder MGMT results, from saved predictions only.

    python scripts/mgmt_imaging_ci.py

Read-only: no training, tuning or new predictions; archived result files are only read.
  - CV (483 development patients, 5x5): C001, C003, C005, C007 (outputs/tmonet_mri_distill_v1/runs/) and V01, V02
    (outputs/mgmt_vgg16_baseline/). Estimand: primary metric (mean of UTSW and UPenn AUROCs) on repeat-averaged
    out-of-fold logits, as in compare_distillation.py. Bootstrap: 2000 valid draws, seed 20261101, each patient's
    repeat-averaged logit resampled once, within UTSW and within UPenn, the same draws for every model; a draw
    with a single-class cohort is redrawn (with no rejections the indices equal compare_distillation.draws).
  - Held out (M4 NeuroVFM student, M5 age + sex, both fitted on the 483): development test (121) and UCSF
    (methylation index >= 9, n = 407). Recomputed with the archived scoring functions of
    score_neurovfm_amendment.py (seed 42, 2000 valid draws; never its write-once dev_test() / ucsf()) and
    checked against dev_test_results.json / ucsf_results.json. M5 has no saved predictions: the archived
    scoring code refits the same deterministic age + sex logistic regression, and so does this script.
Writes outputs/mgmt_imaging_ci/results.{json,csv}.
"""
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import compare_distillation as cd  # noqa: E402
import mgmt_finetune as ft  # noqa: E402
import score_mgmt_prereg as sp  # noqa: E402
import score_neurovfm_amendment as sn  # noqa: E402
import train_mri_distillation as tm  # noqa: E402
from compare_arms import to_float  # noqa: E402
from imaging.clinical import ucsf_identity  # noqa: E402

ROOT = tm.ROOT
OUT = ROOT / "outputs/mgmt_imaging_ci"
BOOTSTRAPS, SEED = cd.BOOTSTRAPS, cd.SEED
BACKBONES = {"C005": "neurovfm_pretrained", "C007": "neurovfm_adapted", "C001": "resnet_ssl", "C003": "resnet_untrained"}
CV_MODELS = {  # id: (description, oof file, reported repeat-averaged primary)
    "C005": ("Pretrained NeuroVFM, frozen embeddings + MLP student", "outputs/tmonet_mri_distill_v1/runs/C005/oof.npz", 0.592),
    "C007": ("Adapted NeuroVFM, frozen embeddings + MLP student", "outputs/tmonet_mri_distill_v1/runs/C007/oof.npz", 0.562),
    "C001": ("Self-supervised ResNet-18, frozen embeddings + MLP student", "outputs/tmonet_mri_distill_v1/runs/C001/oof.npz", 0.531),
    "C003": ("Untrained ResNet-18, frozen embeddings + MLP student", "outputs/tmonet_mri_distill_v1/runs/C003/oof.npz", 0.509),
    "V01": ("VGG16 2D baseline, T1ce, 16 axial slices", "outputs/mgmt_vgg16_baseline/V01/oof.npz", 0.552),
    "V02": ("VGG16 2D baseline, FLAIR, 16 axial slices", "outputs/mgmt_vgg16_baseline/V02/oof.npz", 0.526),
}
HELD_OUT_REPORTED = {("dev_test", "M4_neurovfm_student"): 0.455, ("dev_test", "M5_age_sex"): 0.438,
                     ("ucsf", "M4_neurovfm_student"): 0.544, ("ucsf", "M5_age_sex"): 0.535}
TOL = 1e-12


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rel(path):
    return str(Path(path).relative_to(ROOT))


def ci95(draws):
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


# ------------------------------------------------------------------ cross-validation

def cv_draws(y, cohort):
    rng = np.random.default_rng(SEED)
    idx = {c: np.flatnonzero(cohort == c) for c in tm.PRIMARY}
    out, rejected = [], 0
    while len(out) < BOOTSTRAPS:
        s = {c: rng.choice(i, len(i)) for c, i in idx.items()}
        if all(len(set(y[v])) == 2 for v in s.values()):
            out.append(s)
        else:
            rejected += 1
    return out, rejected


def check_out_of_fold(y, cohort):
    """Every patient is in exactly one validation fold per repeat (the folds the stored runs were written with)."""
    for r, split in enumerate(tm.outer_folds(y, cohort)):
        seen = np.concatenate([va for _, va in split])
        assert len(seen) == len(y) and len(set(seen.tolist())) == len(y), f"repeat {r}: folds do not partition"
        for tr, va in split:
            assert not set(tr.tolist()) & set(va.tolist()), f"repeat {r}: train/validation overlap"


def cv_results():
    rows = tm.development_rows()
    ids = [r["patient_id"] for r in rows]
    y = np.array([r["mgmt"] for r in rows])
    cohort = np.array([r["cohort"] for r in rows])
    assert len(rows) == 483
    check_out_of_fold(y, cohort)
    boot, rejected = cv_draws(y, cohort)
    same_as_archived = all(all(np.array_equal(a[c], b[c]) for c in tm.PRIMARY) for a, b in zip(boot, cd.draws(cohort)))
    counts = {c: {"n": int((cohort == c).sum()), "methylated": int(y[cohort == c].sum())} for c in tm.PRIMARY}
    results = []
    for mid, (desc, f, reported) in CV_MODELS.items():
        d = np.load(ROOT / f, allow_pickle=False)
        assert d["ids"].tolist() == ids, f"{mid}: patient order differs from the development rows"
        assert np.array_equal(d["y"], y), f"{mid}: labels differ"
        assert d["cohort"].tolist() == cohort.tolist(), f"{mid}: cohorts differ"
        logits = d["logits"]
        assert logits.shape == (tm.REPEATS, len(y)) and np.isfinite(logits).all(), f"{mid}: incomplete out-of-fold logits"
        meta = json.loads((ROOT / f).with_name("result.json").read_text())
        # the 483-patient analysis, not the 405-patient (IDH-mutant excluded) one: outer training folds of 386-387
        if mid in BACKBONES:
            assert meta["config"]["population"] == "all" and meta["config"]["backbone"] == BACKBONES[mid], mid
            assert meta["config"]["arm"] == "S0", mid
            n_train = sorted({c["n_train"] for c in meta["chosen"]})
        else:  # VGG16: outer training fold = fit + early-stopping hold-out
            n_train = sorted({c["n_fit"] + c["n_holdout"] for c in meta["folds"]})
        assert n_train == [386, 387], f"{mid}: outer training fold sizes {n_train}"
        z = logits.mean(0)
        point = tm.primary(y, z, cohort)
        per_cohort = {c: float(roc_auc_score(y[cohort == c], z[cohort == c])) for c in tm.PRIMARY}
        draws = {c: np.array([roc_auc_score(y[s[c]], z[s[c]]) for s in boot]) for c in tm.PRIMARY}
        prim = np.mean([draws[c] for c in tm.PRIMARY], axis=0)
        results.append({
            "section": "cv", "id": mid, "model": desc, "evaluation": "5x5 repeated stratified CV, out of fold",
            "population": "483 development patients (UTSW, UPenn, TCGA-LGG train); metric on UTSW + UPenn",
            "endpoint": "development MGMT label", "estimand": "mean of UTSW and UPenn AUROCs, repeat-averaged logits",
            "auroc": point, "reported": reported, "reproduces": bool(round(point, 3) == reported),
            "primary_mean_over_repeats": float(np.mean([tm.primary(y, v, cohort) for v in logits])),
            "ci95": ci95(prim), "per_cohort": {c: {"auroc": per_cohort[c], "ci95": ci95(draws[c]), **counts[c]}
                                               for c in tm.PRIMARY},
            "n_evaluated": int(sum(counts[c]["n"] for c in tm.PRIMARY)),
            "n_methylated": int(sum(counts[c]["methylated"] for c in tm.PRIMARY)),
            "n_trained_cohort_tcga_lgg": int((cohort == "tcga_lgg").sum()),
            "outer_fold_n_train": n_train,
            "aggregation": "mean of logits over 5 repeats" + (
                "; each fold logit already the mean of 3 student seeds (0, 1, 2)" if mid.startswith("C")
                else "; VGG16 score out1 - out0 (logit scale), 1 seed per fold"),
            "source": {"file": f, "sha256": sha256(ROOT / f)}})
    settings = {"draws": BOOTSTRAPS, "seed": SEED, "rejected_single_class_draws": rejected,
                "identical_to_compare_distillation_draws": bool(same_as_archived),
                "resampling": "patients with replacement, separately within UTSW and UPenn; each patient's "
                              "repeat-averaged logit once; one shared draw set for all six models",
                "interval": "percentile 95%"}
    return results, settings


# ------------------------------------------------------------------ held out

def ucsf_primary_population(manifest):
    """The eligibility logic of score_neurovfm_amendment.ucsf (primary label: methylation index >= 9)."""
    index = {}
    with sp.UCSF_META.open(newline="") as handle:
        for r in csv.DictReader(handle):
            patient, status = ucsf_identity(r["ID"])
            if status == "preoperative":
                try:
                    index["UCSF-PDGM:" + patient] = float(r["MGMT index"])
                except ValueError:
                    index["UCSF-PDGM:" + patient] = np.nan
    labels = {r["patient_id"]: r for r in csv.DictReader((ROOT / "data/manifests/labels_ucsf.csv").open(newline=""))}
    sealed_ids = list(sn.logits(sn.SEALED, manifest["ucsf_sealed"]["file"]))
    ids = [i for i in sealed_ids if i in labels]
    idx = np.array([index.get(i, np.nan) for i in ids])
    ok = np.isfinite(idx)
    return [i for i, k in zip(ids, ok) if k], (idx[ok] >= 9).astype(int), len(sealed_ids)


def compare_archived(block, archived, keys):
    diffs = []
    for k in keys:
        a, b = block[k], archived[k]
        diffs.append(abs(a["auroc" if "auroc" in a else "delta"] - b["auroc" if "auroc" in b else "delta"]))
        for level in ("ci95", "ci98.33"):
            diffs += [abs(x - w) for x, w in zip(a[level], b[level])]
    return float(max(diffs))


def held_out_results():
    registered, manifest = sn.verify()
    assert manifest["n_train"] == 483 and manifest["config"] == "C005", "M4 was not fitted on the 483 development patients"
    keys = ("M4_neurovfm_student", "M5_age_sex", "delta_M4_neurovfm_student_minus_M5_age_sex")
    out, checks = [], {}

    rows = [r for r in ft.labelled_rows() if r["split"] == "test"]
    y = np.array([r["mgmt"] for r in rows])
    g = np.array([r["cohort"] for r in rows])
    scores = sn.scores_for([(r["patient_id"], r["cohort"]) for r in rows], "dev_test", manifest)
    block = sn.summarize(y, scores, g, sp.within_cohort)
    archived = json.loads((sn.SEALED / "dev_test_results.json").read_text())
    checks["dev_test_max_abs_diff_vs_archived"] = compare_archived(block, archived["primary_mean_within_cohort"], keys)
    dev_counts = {c: {"n": int((g == c).sum()), "methylated": int(y[g == c].sum())} for c in tm.PRIMARY}
    dev_files = [manifest["dev_test_sealed"]["file"], "dev_test_results.json"]
    for mid, name in (("M4_neurovfm_student", "M4: pretrained NeuroVFM + MLP student (fitted on 483)"),
                      ("M5_age_sex", "M5: age + sex logistic regression (fitted on 483)")):
        per = {c: {"auroc": float(roc_auc_score(y[g == c], scores[mid][g == c])), **dev_counts[c]} for c in tm.PRIMARY}
        out.append({"section": "dev_test", "id": mid.split("_")[0], "model": name,
                    "evaluation": "sealed development test, opened once (descriptive)",
                    "population": f"development test, {len(y)} patients; metric on UTSW + UPenn", "endpoint": "development MGMT label",
                    "estimand": "mean of UTSW and UPenn AUROCs", "auroc": block[mid]["auroc"],
                    "reported": HELD_OUT_REPORTED[("dev_test", mid)],
                    "reproduces": bool(round(block[mid]["auroc"], 3) == HELD_OUT_REPORTED[("dev_test", mid)]),
                    "ci95": block[mid]["ci95"], "ci98.33": block[mid]["ci98.33"], "per_cohort": per,
                    "n_evaluated": int(sum(v["n"] for v in dev_counts.values())),
                    "n_methylated": int(sum(v["methylated"] for v in dev_counts.values())),
                    "n_tcga_lgg_excluded_from_metric": int((g == "tcga_lgg").sum()),
                    "aggregation": "M4: mean of 3 seed logits (sealed); M5: deterministic refit by the archived scoring code",
                    "source": {"files": [rel(sn.SEALED / f) for f in dev_files],
                               "sha256": [sha256(sn.SEALED / f) for f in dev_files]}})
    dlt = block[keys[2]]
    out.append({"section": "dev_test_delta", "id": "M4-M5", "model": "Paired difference M4 - M5",
                "evaluation": "sealed development test", "population": "as above", "endpoint": "development MGMT label",
                "estimand": "paired difference of the primary metric", "auroc_difference": dlt["delta"],
                "ci95": dlt["ci95"], "ci98.33": dlt["ci98.33"], "p_delta_le_0": dlt["p_delta_le_0"],
                "n_evaluated": out[-1]["n_evaluated"], "source": out[-1]["source"]})

    ids, yu, n_sealed = ucsf_primary_population(manifest)
    scores = sn.scores_for([(i, "ucsf") for i in ids], "ucsf", manifest)
    groups = np.zeros(len(ids), int)
    block = sn.summarize(yu, scores, groups, sp.pooled)
    archived = json.loads((sn.SEALED / "ucsf_results.json").read_text())["primary_index_ge_9"]
    assert archived["n"] == len(ids) and archived["methylated"] == int(yu.sum()), "UCSF population differs from archived"
    checks["ucsf_max_abs_diff_vs_archived"] = compare_archived(block, archived["all"], keys)
    checks["ucsf_exams_scored"] = n_sealed
    ucsf_files = [manifest["ucsf_sealed"]["file"], "ucsf_results.json"]
    for mid, name in (("M4_neurovfm_student", "M4: pretrained NeuroVFM + MLP student (fitted on 483)"),
                      ("M5_age_sex", "M5: age + sex logistic regression (fitted on 483)")):
        out.append({"section": "ucsf", "id": mid.split("_")[0], "model": name,
                    "evaluation": "UCSF-PDGM external test, amendment 2 (post hoc, secondary)",
                    "population": f"pre-operative exams with numeric MGMT index, n = {len(ids)}",
                    "endpoint": "methylation index >= 9 (pre-registered primary label)", "estimand": "AUROC",
                    "auroc": block[mid]["auroc"], "reported": HELD_OUT_REPORTED[("ucsf", mid)],
                    "reproduces": bool(round(block[mid]["auroc"], 3) == HELD_OUT_REPORTED[("ucsf", mid)]),
                    "ci95": block[mid]["ci95"], "ci98.33": block[mid]["ci98.33"],
                    "n_evaluated": len(ids), "n_methylated": int(yu.sum()),
                    "aggregation": "M4: mean of 3 seed logits (sealed); M5: deterministic refit by the archived scoring code",
                    "source": {"files": [rel(sn.SEALED / f) for f in ucsf_files],
                               "sha256": [sha256(sn.SEALED / f) for f in ucsf_files]}})
    dlt = block[keys[2]]
    out.append({"section": "ucsf_delta", "id": "M4-M5", "model": "Paired difference M4 - M5",
                "evaluation": "UCSF-PDGM external test", "population": "as above",
                "endpoint": "methylation index >= 9", "estimand": "paired AUROC difference",
                "auroc_difference": dlt["delta"], "ci95": dlt["ci95"], "ci98.33": dlt["ci98.33"],
                "p_delta_le_0": dlt["p_delta_le_0"], "n_evaluated": len(ids), "source": out[-1]["source"]})
    settings = {"draws": sp.DRAWS, "seed": sp.SEED, "redraw": "draws with a single-class sample are redrawn",
                "resampling": "development test: patients within each cohort (UTSW, UPenn, TCGA-LGG; TCGA-LGG does "
                              "not enter the statistic); UCSF: the 407 eligible patients; M4 and M5 on the same draws",
                "interval": "percentile 95%; 98.33% (Bonferroni for the third MRI model opened) kept separately",
                "preregistration_sha256": registered["sha256"]}
    return out, settings, checks


def write_csv(rows, path):
    fields = ["section", "id", "model", "evaluation", "population", "endpoint", "estimand", "n_evaluated",
              "n_methylated", "auroc", "auroc_difference", "reported", "reproduces", "primary_mean_over_repeats",
              "ci95_low", "ci95_high", "ci98.33_low", "ci98.33_high", "utsw_auroc", "utsw_ci95_low", "utsw_ci95_high",
              "upenn_auroc", "upenn_ci95_low", "upenn_ci95_high", "aggregation", "source_files", "source_sha256"]
    with path.open("w", newline="") as handle:
        w = csv.DictWriter(handle, fields)
        w.writeheader()
        for r in rows:
            row = {k: r.get(k, "") for k in fields}
            row["ci95_low"], row["ci95_high"] = r["ci95"]
            if "ci98.33" in r:
                row["ci98.33_low"], row["ci98.33_high"] = r["ci98.33"]
            for c in tm.PRIMARY:
                pc = r.get("per_cohort", {}).get(c)
                if pc:
                    row[f"{c}_auroc"] = pc["auroc"]
                    if "ci95" in pc:
                        row[f"{c}_ci95_low"], row[f"{c}_ci95_high"] = pc["ci95"]
            src = r.get("source", {})
            row["source_files"] = ";".join(src.get("files", [src["file"]] if "file" in src else []))
            sh = src.get("sha256", [])
            row["source_sha256"] = ";".join(sh if isinstance(sh, list) else [sh])
            w.writerow(row)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cv, cv_settings = cv_results()
    held, held_settings, checks = held_out_results()
    result = {"created_utc": datetime.now(timezone.utc).isoformat(), "script": "scripts/mgmt_imaging_ci.py",
              "cv_bootstrap": cv_settings, "held_out_bootstrap": held_settings, "reproduction_checks": checks,
              "results": cv + held}
    (OUT / "results.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    write_csv(cv + held, OUT / "results.csv")
    for r in cv + held:
        v = r.get("auroc", r.get("auroc_difference"))
        print(f"{r['section']:15s} {r['id']:6s} {v:.4f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] n={r['n_evaluated']} "
              f"reported={r.get('reported', '')} ok={r.get('reproduces', '')}")
    print(json.dumps({"cv_bootstrap": cv_settings, "checks": checks}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
