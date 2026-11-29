#!/usr/bin/env python3
"""Open the sealed MGMT logits once, as pre-registered (reports/ucsf_preregistration.md).

    python scripts/score_mgmt_prereg.py qc          # label-free checks of the sealed logits
    python scripts/score_mgmt_prereg.py dev-test    # opens the 121 development-test labels (once)
    python scripts/score_mgmt_prereg.py ucsf        # joins the UCSF labels (once; after dev-test)

Before opening, the pre-registration hash and every sealed file hash in
outputs/mgmt_frozen_candidate_v1/seal_manifest.json are verified. Each opening writes
its result file once and refuses to run again. M1 = SSL frozen encoder + head, M2 =
untrained encoder + head, M3 = age + sex fitted on the same 405 training patients.
"""
import argparse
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
import mgmt_finetune as ft  # noqa: E402
from compare_arms import to_float  # noqa: E402
from imaging.clinical import ucsf_identity  # noqa: E402
from reexperiment import base_logit, fit_base_model  # noqa: E402

ROOT = ft.ROOT
SEALED = ROOT / "outputs/mgmt_frozen_candidate_v1"
PREREG = ROOT / "reports/ucsf_preregistration.md"
PREREG_HASH = ROOT / "reports/ucsf_preregistration.sha256.json"
UCSF_META = ROOT / "data/metadata/UCSF-PDGM-metadata_v5.csv"
DRAWS, SEED = 2000, 42
MRI_MODELS = {"M1_ssl_head": "ssl_head", "M2_untrained_head": "untrained_head"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    registered = json.loads(PREREG_HASH.read_text())
    if sha256(PREREG) != registered["sha256"]:
        raise SystemExit("pre-registration changed after its hash was recorded")
    manifest = json.loads((SEALED / "seal_manifest.json").read_text())
    for name, model in manifest["models"].items():
        for key in ("dev_test_sealed", "ucsf_sealed"):
            if sha256(SEALED / model[key]["file"]) != model[key]["sha256"]:
                raise SystemExit(f"sealed file changed: {model[key]['file']}")
        for w in model["weights"]:
            if sha256(SEALED / w["file"]) != w["sha256"]:
                raise SystemExit(f"weights changed: {w['file']}")
    return registered, manifest


def sealed(target):
    out = {}
    for label, name in MRI_MODELS.items():
        d = np.load(SEALED / f"{name}_{target}_logits_SEALED.npz", allow_pickle=False)
        out[label] = dict(zip(d["ids"].tolist(), d["logits"].tolist()))
    return out


def clinical(cohort, ids):
    table = {r["patient_id"]: r for r in csv.DictReader(ft.LABELS[cohort].open(newline=""))} if cohort != "ucsf" else \
        {r["patient_id"]: r for r in csv.DictReader((ROOT / "data/manifests/labels_ucsf.csv").open(newline=""))}
    return np.array([[to_float(table[i]["age"]), to_float(table[i]["sex"])] for i in ids])


def age_sex_model():
    """M3: fitted on the 405 training patients (train + validation, MGMT known, IDH not mutant)."""
    rows = [r for r in ft.labelled_rows() if r["split"] in ("train", "validation") and r["idh"] != "1"]
    X = np.vstack([clinical(r["cohort"], [r["patient_id"]]) for r in rows])
    y = np.array([r["mgmt"] for r in rows])
    ok = np.isfinite(X).all(1)
    assert len(rows) == 405
    return fit_base_model(X[ok], y[ok], SEED), np.nanmedian(X[ok], axis=0)


def ci(draws, level):
    a = (1 - level) / 2 * 100
    return [float(np.percentile(draws, a)), float(np.percentile(draws, 100 - a))]


def bootstrap(y, scores, groups, statistic):
    """Paired patient bootstrap, resampling within each group; returns draws per score and per difference."""
    rng = np.random.default_rng(SEED)
    idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    draws = {k: [] for k in scores}
    while len(draws[next(iter(scores))]) < DRAWS:
        s = np.concatenate([rng.choice(i, len(i)) for i in idx])
        values = {k: statistic(y[s], z[s], groups[s]) for k, z in scores.items()}
        if all(np.isfinite(v) for v in values.values()):
            for k, v in values.items():
                draws[k].append(v)
    return {k: np.array(v) for k, v in draws.items()}


def summarize(y, scores, groups, statistic, alpha_levels=(0.95, 0.975)):
    point = {k: statistic(y, z, groups) for k, z in scores.items()}
    draws = bootstrap(y, scores, groups, statistic)
    out = {}
    for k in scores:
        out[k] = {"auroc": point[k], **{f"ci{int(l * 1000) / 10:g}": ci(draws[k], l) for l in alpha_levels}}
    for a, b in (("M1_ssl_head", "M3_age_sex"), ("M1_ssl_head", "M2_untrained_head")):
        d = draws[a] - draws[b]
        out[f"delta_{a}_minus_{b}"] = {"delta": point[a] - point[b], "ci95": ci(d, 0.95), "ci97.5": ci(d, 0.975),
                                        "p_delta_le_0": float((d <= 0).mean())}
    return out


def within_cohort(y, z, g):
    vals = [roc_auc_score(y[g == c], z[g == c]) for c in ("utsw", "upenn") if len(set(y[g == c])) == 2]
    return float(np.mean(vals)) if len(vals) == 2 else np.nan


def pooled(y, z, g):
    return float(roc_auc_score(y, z)) if len(set(y)) == 2 else np.nan


def write_once(path, payload):
    if path.exists():
        raise SystemExit(f"{path.name} exists; this opening happens once")
    path.write_text(json.dumps(payload, indent=2, default=float) + "\n")
    print(json.dumps(payload, indent=2, default=float))


def qc():
    _, manifest = verify()
    out = {}
    for target in ("dev_test", "ucsf"):
        z = sealed(target)
        a, b = (np.array(list(z[k].values())) for k in MRI_MODELS)
        out[target] = {"n": len(a), "finite": bool(np.isfinite(a).all() and np.isfinite(b).all()),
                       "M1_mean_sd": [float(a.mean()), float(a.std())], "M2_mean_sd": [float(b.mean()), float(b.std())],
                       "M1_M2_correlation": float(np.corrcoef(a, b)[0, 1])}
    print(json.dumps(out, indent=2))


def dev_test():
    registered, _ = verify()
    z = sealed("dev_test")
    rows = [r for r in ft.labelled_rows() if r["split"] == "test"]
    ids = [r["patient_id"] for r in rows]
    y = np.array([r["mgmt"] for r in rows])
    g = np.array([r["cohort"] for r in rows])
    model, median = age_sex_model()
    X = np.vstack([clinical(r["cohort"], [r["patient_id"]]) for r in rows])
    scores = {k: np.array([z[k][i] for i in ids]) for k in MRI_MODELS}
    scores["M3_age_sex"] = base_logit(model, np.where(np.isfinite(X), X, median))
    result = {"opened_utc": datetime.now(timezone.utc).isoformat(), "preregistration_sha256": registered["sha256"],
              "n": len(y), "methylated": int(y.sum()), "by_cohort": {c: [int((g == c).sum()), int(y[g == c].sum())] for c in np.unique(g)},
              "primary_mean_within_cohort": summarize(y, scores, g, within_cohort),
              "pooled": summarize(y, scores, g, pooled),
              "per_cohort": {c: {k: pooled(y[g == c], s[g == c], None) for k, s in scores.items()} for c in np.unique(g)}}
    write_once(SEALED / "dev_test_results.json", result)


def ucsf():
    registered, _ = verify()
    if not (SEALED / "dev_test_results.json").exists():
        raise SystemExit("pre-registered order: open the development test first")
    z = sealed("ucsf")
    index = {}
    with UCSF_META.open(newline="") as handle:
        for r in csv.DictReader(handle):
            patient, status = ucsf_identity(r["ID"])
            if status == "preoperative":
                try:
                    index["UCSF-PDGM:" + patient] = float(r["MGMT index"])
                except ValueError:  # blank or non-numeric: no index, excluded from the primary analysis
                    index["UCSF-PDGM:" + patient] = np.nan
    labels = {r["patient_id"]: r for r in csv.DictReader((ROOT / "data/manifests/labels_ucsf.csv").open(newline=""))}
    ids = [i for i in z["M1_ssl_head"] if i in labels]  # pre-operative exams only (amendment 1)
    model, median = age_sex_model()
    X = clinical("ucsf", ids)
    scores_all = {k: np.array([z[k][i] for i in ids]) for k in MRI_MODELS}
    scores_all["M3_age_sex"] = base_logit(model, np.where(np.isfinite(X), X, median))
    idx = np.array([index.get(i, np.nan) for i in ids])
    status = np.array([to_float(labels[i]["mgmt"]) for i in ids])
    idh_wt = np.array([labels[i]["idh"] == "0" for i in ids])
    result = {"opened_utc": datetime.now(timezone.utc).isoformat(), "preregistration_sha256": registered["sha256"],
              "exams_scored": len(z["M1_ssl_head"]), "preoperative_with_label_row": len(ids)}
    for name, label in (("primary_index_ge_9", np.where(np.isfinite(idx), (idx >= 9).astype(float), np.nan)),
                        ("sensitivity_published_status", status)):
        ok = np.isfinite(label)
        y = label[ok].astype(int)
        groups = np.zeros(ok.sum(), int)
        scores = {k: v[ok] for k, v in scores_all.items()}
        block = {"n": int(ok.sum()), "methylated": int(y.sum()), "all": summarize(y, scores, groups, pooled)}
        w = idh_wt[ok]
        block["idh_wildtype"] = {"n": int(w.sum()), "methylated": int(y[w].sum()),
                                 **summarize(y[w], {k: v[w] for k, v in scores.items()}, groups[w], pooled)}
        result[name] = block
    p = result["primary_index_ge_9"]["all"]
    result["success_criterion"] = {
        "rule": "M1 97.5% CI lower bound > 0.5 and point estimate of paired delta M1 - M3 > 0 (primary label)",
        "ci97.5_lower": p["M1_ssl_head"]["ci97.5"][0], "delta_vs_age_sex": p["delta_M1_ssl_head_minus_M3_age_sex"]["delta"],
        "met": bool(p["M1_ssl_head"]["ci97.5"][0] > 0.5 and p["delta_M1_ssl_head_minus_M3_age_sex"]["delta"] > 0)}
    write_once(SEALED / "ucsf_results.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("qc", "dev-test", "ucsf"))
    {"qc": qc, "dev-test": dev_test, "ucsf": ucsf}[parser.parse_args().command]()


if __name__ == "__main__":
    sys.exit(main())
