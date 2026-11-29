#!/usr/bin/env python3
"""Teacher comparison across the distillation grids (descriptive summary of finished runs; no training).

    python scripts/report_teacher_comparison.py

Reads the comparison.json of v1 (outputs/tmonet_mri_distill_v1), v2 (outputs/tmonet_mri_distill_v2) and the
OmiEmbed v1-method grid (outputs/omiembed_mri_distill_v1; run scripts/compare_distillation.py on it first), plus
each teacher's held-out predictions (heldout_p__r*_k*_i-1) on the paired TCGA-LGG development patients.
Also: S0 reproduction (OmiEmbed grid S0 vs v1 S0, same ids) and same-id paired deltas OmiEmbed grid vs v1.
Writes outputs/teacher_comparison/{teacher_table.csv,summary.json}.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_distillation as cd  # noqa: E402
import train_mri_distillation as tm  # noqa: E402

ROOT = tm.ROOT
GRIDS = {"v1": ("configs/tmonet_mri_distill_grid.json", "outputs/tmonet_mri_distill_v1"),
         "v2": ("configs/tmonet_mri_distill_v2_grid.json", "outputs/tmonet_mri_distill_v2"),
         "omi": ("configs/omiembed_mri_distill_grid.json", "outputs/omiembed_mri_distill_v1")}
OUT = ROOT / "outputs/teacher_comparison"
DESCRIBE = {  # teacher: (omics encoder, regime, scheme / features, refit)
    "tmonet_pooled_embedding": ("TMO-Net", "frozen + probe", "pooled, embedding", "per fold"),
    "tmonet_lgg_embedding": ("TMO-Net", "frozen + probe", "LGG, embedding", "per fold"),
    "tmonet_pooled_embedding_no_expMGMT": ("TMO-Net", "frozen + probe", "pooled, embedding, exp_MGMT neutralised", "per fold"),
    "tmonet_pooled_embedding_markers": ("TMO-Net", "frozen + probe", "pooled, embedding + M3", "per fold"),
    "markers_only_pooled": ("none", "markers only", "pooled, M3", "per fold"),
    "tmonet_partial_pooled_alldata": ("TMO-Net", "partial", "pooled, embedding (all-patient weights)", "as supplied"),
    "tmonet_partial_pooled_crossfit": ("TMO-Net", "partial", "pooled, embedding (+63 TCGA-GBM in training)", "per fold, cross-fitted"),
    "tmonet_partial_pooled_refit": ("TMO-Net", "partial", "pooled, embedding (+63 TCGA-GBM in training)", "per fold"),
    "omiembed_pooled_embedding": ("OmiEmbed", "frozen + probe", "pooled, embedding", "per fold"),
    "omiembed_lgg_embedding": ("OmiEmbed", "frozen + probe", "LGG, embedding", "per fold"),
    "omiembed_pooled_embedding_no_expMGMT": ("OmiEmbed", "frozen + probe", "pooled, embedding, exp_MGMT neutralised", "per fold"),
    "omiembed_pooled_embedding_markers_m13": ("OmiEmbed", "frozen + probe", "pooled, embedding + M13", "per fold"),
    "markers_only_pooled_m13": ("none", "markers only", "pooled, M13", "per fold"),
    "tmonet_partial_pooled_dev": ("TMO-Net", "partial", "pooled, embedding (dev-only weights)", "as supplied"),
    "tmonet_full_pooled_dev": ("TMO-Net", "full", "pooled, embedding (dev-only weights)", "as supplied"),
    "omiembed_partial_pooled_dev": ("OmiEmbed", "partial", "pooled, embedding (dev-only weights)", "as supplied"),
    "omiembed_full_pooled_dev": ("OmiEmbed", "full", "pooled, embedding (dev-only weights)", "as supplied"),
}


def teacher_heldout_auroc(path, rows):
    """AUROC of the teacher's held-out probabilities on paired development patients, per repeat (mean, range)."""
    d = np.load(path, allow_pickle=False)
    label = {r["patient_id"]: r["mgmt"] for r in rows}
    ids = d["ids"].tolist()
    y = np.array([label.get(i, -1) for i in ids])
    vals = []
    for r in range(tm.REPEATS):
        p = np.full(len(ids), np.nan)
        for k in range(tm.FOLDS):
            key = f"heldout_p__r{r}_k{k}_i-1"
            if key in d.files:
                v = d[key]
                p = np.where(np.isfinite(v), v, p)
        ok = np.isfinite(p) & (y >= 0)
        if ok.sum() and len(set(y[ok])) == 2:
            vals.append(roc_auc_score(y[ok], p[ok]))
    meta = json.loads(str(d["meta"]))
    return (float(np.mean(vals)) if vals else None, int(ok.sum()), int(y[ok].sum()),
            bool(meta.get("independent", True)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = tm.development_rows()
    table, summary = [], {}
    for tag, (grid, out) in GRIDS.items():
        comp = ROOT / out / "comparison.json"
        if not comp.exists():
            continue
        res = json.loads(comp.read_text())["results"]
        teachers = sorted({r["teacher"] for r in res if r["teacher"]})
        for t in teachers:
            vs0 = [r for r in res if r["teacher"] == t and r["comparison"] in ("S1 - S0", "S2 - S0") and r["level"] == "embedding"]
            vsh = [r for r in res if r["teacher"] == t and r["comparison"] == "S1 - S1_shuffled"]
            if not vs0:
                continue

            def pick(backbone, arm="S1", pop="all"):
                c = [r for r in vs0 if r["backbone"] == backbone and r["population"] == pop and r["comparison"] == f"{arm} - S0"
                     and r["temperature"] == 2.0 and r["beta"] in (0.0, 0.1)]
                return c[0] if c else None

            tpath = ROOT / out / "targets" / f"{t}.npz"
            auc, n, pos, indep = teacher_heldout_auroc(tpath, rows) if tpath.exists() else (None, 0, 0, None)
            d = [r["delta"] for r in vs0]
            ssl, nvf = pick("resnet_ssl"), pick("neurovfm_pretrained")
            table.append({
                "grid": tag, "teacher": t, **dict(zip(("omics_encoder", "regime", "scheme_features", "refit"), DESCRIBE.get(t, ("?",) * 4))),
                "teacher_auroc_paired_tcga_lgg": auc, "teacher_n_paired": n, "teacher_n_methylated": pos,
                "independent_of_heldout": indep,
                "n_tests_vs_S0": len(vs0), "delta_min": min(d), "delta_max": max(d), "delta_median": float(np.median(d)),
                "n_ci_excludes_0_pos": sum(r["ci95"][0] > 0 for r in vs0), "n_ci_excludes_0_neg": sum(r["ci95"][1] < 0 for r in vs0),
                "min_p_holm": min((r.get("p_holm", 1.0) for r in vs0), default=None),
                "resnet_ssl_S1_all": None if ssl is None else [ssl["new"], ssl["delta"], *ssl["ci95"]],
                "neurovfm_pretrained_S1_all": None if nvf is None else [nvf["new"], nvf["delta"], *nvf["ci95"]],
                "vs_shuffled_delta_range": [min(r["delta"] for r in vsh), max(r["delta"] for r in vsh)] if vsh else None})
    # S0 reproduction and same-id deltas, OmiEmbed grid vs v1
    omi, v1 = ROOT / GRIDS["omi"][1] / "runs", ROOT / GRIDS["v1"][1] / "runs"
    y = np.array([r["mgmt"] for r in rows])
    cohort = np.array([r["cohort"] for r in rows])
    idh_wt = np.array([r["idh"] == "0" for r in rows])
    boot = cd.draws(cohort)
    rep, same_id = {}, []
    for f in sorted(omi.glob("C*/oof.npz")):
        cid = f.parent.name
        g = v1 / cid / "oof.npz"
        if not g.exists():
            continue
        za, zb = np.load(f)["logits"].mean(0), np.load(g)["logits"].mean(0)
        cfg = json.loads((f.parent / "result.json").read_text())["config"]
        if cfg["arm"] == "S0":
            rep[cid] = {"omi_grid": tm.primary(y, za, cohort), "v1": tm.primary(y, zb, cohort),
                        "max_abs_logit_diff": float(np.max(np.abs(za - zb)))}
        else:
            v1cfg = json.loads((g.parent / "result.json").read_text())["config"]
            dl = cd.delta(y, cohort, idh_wt, za, zb, boot)
            same_id.append({"id": cid, "backbone": cfg["backbone"], "population": cfg["population"], "arm": cfg["arm"],
                            "teacher": cfg["teacher"], "v1_teacher": v1cfg["teacher"], "omi": dl["new"], "v1": dl["ref_primary"],
                            "delta": dl["delta"], "ci95": dl["ci95"]})
    summary = {"teacher_table": table, "s0_reproduction": rep, "same_id_vs_v1": same_id}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    with (OUT / "teacher_table.csv").open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    for r in table:
        print(r["grid"], r["teacher"], r["regime"], r["teacher_auroc_paired_tcga_lgg"], r["n_tests_vs_S0"],
              f"{r['delta_min']:+.3f}..{r['delta_max']:+.3f}", r["n_ci_excludes_0_pos"], r["n_ci_excludes_0_neg"], r["min_p_holm"])


if __name__ == "__main__":
    sys.exit(main())
