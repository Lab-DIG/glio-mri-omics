#!/usr/bin/env python3
"""Open M4's sealed logits once (amendment 2 of reports/ucsf_preregistration.md; post hoc, secondary).

    python scripts/score_neurovfm_amendment.py dev-test    # 121 development-test patients (descriptive)
    python scripts/score_neurovfm_amendment.py ucsf        # UCSF, once, after dev-test

Before opening, the amended pre-registration hash and every M4 seal hash in
outputs/mgmt_frozen_neurovfm_v1/seal_manifest.json are verified. M4 = NeuroVFM-pretrained embedding
student (483 training patients), M5 = age + sex fitted on the same 483, M1 = the pre-registered SSL head
(already opened; secondary paired comparator). UCSF labels, patients and bootstrap follow section 3 and
amendment 1 (score_mgmt_prereg.py). Criterion: M4 98.33% CI lower bound > 0.5 and delta M4 - M5 > 0.
"""
import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mgmt_finetune as ft  # noqa: E402
import score_mgmt_prereg as sp  # noqa: E402
import train_mri_distillation as tm  # noqa: E402
from compare_arms import to_float  # noqa: E402
from imaging.clinical import ucsf_identity  # noqa: E402
from reexperiment import base_logit, fit_base_model  # noqa: E402

ROOT = ft.ROOT
SEALED = ROOT / "outputs/mgmt_frozen_neurovfm_v1"
LEVELS = (0.95, 0.9833)
PAIRS = (("M4_neurovfm_student", "M5_age_sex"), ("M4_neurovfm_student", "M1_ssl_head"))


def verify():
    registered = json.loads(sp.PREREG_HASH.read_text())
    if sp.sha256(sp.PREREG) != registered["sha256"]:
        raise SystemExit("pre-registration changed after its hash was recorded")
    manifest = json.loads((SEALED / "seal_manifest.json").read_text())
    if manifest["preregistration_sha256"] != registered["sha256"]:
        raise SystemExit("M4 was sealed under a different pre-registration version")
    files = [manifest[k] for k in ("dev_test_sealed", "ucsf_sealed", "standardisation")] + manifest["weights"]
    for f in files:
        if sp.sha256(SEALED / f["file"]) != f["sha256"]:
            raise SystemExit(f"sealed file changed: {f['file']}")
    return registered, manifest


def logits(directory, name):
    d = np.load(directory / name, allow_pickle=False)
    return dict(zip(d["ids"].tolist(), d["logits"].tolist()))


def age_sex_483():
    """M5: age + sex on the 483 development patients (M4's training set)."""
    rows = tm.development_rows()
    X = np.vstack([sp.clinical(r["cohort"], [r["patient_id"]]) for r in rows])
    y = np.array([r["mgmt"] for r in rows])
    ok = np.isfinite(X).all(1)
    assert len(rows) == 483
    return fit_base_model(X[ok], y[ok], sp.SEED), np.nanmedian(X[ok], axis=0)


def ci_key(level):
    return f"ci{level * 100:.4g}"


def summarize(y, scores, groups, statistic):
    point = {k: statistic(y, z, groups) for k, z in scores.items()}
    draws = sp.bootstrap(y, scores, groups, statistic)
    out = {k: {"auroc": point[k], **{ci_key(l): sp.ci(draws[k], l) for l in LEVELS}} for k in scores}
    for a, b in PAIRS:
        d = draws[a] - draws[b]
        out[f"delta_{a}_minus_{b}"] = {"delta": point[a] - point[b], **{ci_key(l): sp.ci(d, l) for l in LEVELS},
                                        "p_delta_le_0": float((d <= 0).mean())}
    return out


def scores_for(ids, cohort, manifest):
    m4 = logits(SEALED, manifest[f"{cohort}_sealed"]["file"])
    m1 = logits(sp.SEALED, f"ssl_head_{cohort}_logits_SEALED.npz")
    model, median = age_sex_483()
    X = np.vstack([sp.clinical(c, [i]) for i, c in ids])
    return {"M4_neurovfm_student": np.array([m4[i] for i, _ in ids]),
            "M5_age_sex": base_logit(model, np.where(np.isfinite(X), X, median)),
            "M1_ssl_head": np.array([m1[i] for i, _ in ids])}


def dev_test():
    registered, manifest = verify()
    rows = [r for r in ft.labelled_rows() if r["split"] == "test"]
    y = np.array([r["mgmt"] for r in rows])
    g = np.array([r["cohort"] for r in rows])
    scores = scores_for([(r["patient_id"], r["cohort"]) for r in rows], "dev_test", manifest)
    result = {"opened_utc": datetime.now(timezone.utc).isoformat(), "preregistration_sha256": registered["sha256"],
              "status": "post hoc, descriptive (development-test labels opened before for M1-M3)",
              "n": len(y), "methylated": int(y.sum()),
              "primary_mean_within_cohort": summarize(y, scores, g, sp.within_cohort),
              "pooled": summarize(y, scores, g, sp.pooled),
              "per_cohort": {c: {k: sp.pooled(y[g == c], s[g == c], None) for k, s in scores.items()} for c in np.unique(g)}}
    sp.write_once(SEALED / "dev_test_results.json", result)


def ucsf():
    registered, manifest = verify()
    if not (SEALED / "dev_test_results.json").exists():
        raise SystemExit("amendment 2 order: open the development test first")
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
    sealed_ids = list(logits(SEALED, manifest["ucsf_sealed"]["file"]))
    ids = [i for i in sealed_ids if i in labels]
    scores_all = scores_for([(i, "ucsf") for i in ids], "ucsf", manifest)
    idx = np.array([index.get(i, np.nan) for i in ids])
    status = np.array([to_float(labels[i]["mgmt"]) for i in ids])
    idh_wt = np.array([labels[i]["idh"] == "0" for i in ids])
    result = {"opened_utc": datetime.now(timezone.utc).isoformat(), "preregistration_sha256": registered["sha256"],
              "status": "post hoc, secondary (amendment 2); the pre-registered M1 result is unchanged",
              "exams_scored": len(sealed_ids), "preoperative_with_label_row": len(ids)}
    for name, label in (("primary_index_ge_9", np.where(np.isfinite(idx), (idx >= 9).astype(float), np.nan)),
                        ("sensitivity_published_status", status)):
        ok = np.isfinite(label)
        y = label[ok].astype(int)
        groups = np.zeros(ok.sum(), int)
        scores = {k: v[ok] for k, v in scores_all.items()}
        block = {"n": int(ok.sum()), "methylated": int(y.sum()), "all": summarize(y, scores, groups, sp.pooled)}
        w = idh_wt[ok]
        block["idh_wildtype"] = {"n": int(w.sum()), "methylated": int(y[w].sum()),
                                 **summarize(y[w], {k: v[w] for k, v in scores.items()}, groups[w], sp.pooled)}
        result[name] = block
    p = result["primary_index_ge_9"]["all"]
    lower = p["M4_neurovfm_student"][ci_key(0.9833)][0]
    delta = p["delta_M4_neurovfm_student_minus_M5_age_sex"]["delta"]
    result["success_criterion"] = {
        "rule": "M4 98.33% CI lower bound > 0.5 and point estimate of paired delta M4 - M5 (age + sex, same 483) > 0 "
                "(primary label)", "ci98.33_lower": lower, "delta_vs_age_sex": delta, "met": bool(lower > 0.5 and delta > 0)}
    sp.write_once(SEALED / "ucsf_results.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("dev-test", "ucsf"))
    {"dev-test": dev_test, "ucsf": ucsf}[parser.parse_args().command]()


if __name__ == "__main__":
    sys.exit(main())
