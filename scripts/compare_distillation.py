#!/usr/bin/env python3
"""Pre-specified comparisons for TMO-Net -> MRI distillation (configs/tmonet_mri_distill_grid.json).

    python scripts/compare_distillation.py

Written before any S1 / S2 result was read. For every finished embedding config under
outputs/tmonet_mri_distill_v1/runs/ (scripts/train_mri_distillation.py) and image config under
image_runs/ (scripts/mgmt_cv_distill.py):
  - delta vs its S0 partner (same backbone or protocol, same population): primary metric (mean
    within-cohort AUROC, UTSW and UPenn) on repeat-averaged logits, paired patient bootstrap
    (2000 draws, resampling within cohort, the same draws for both arms), 95% CI, two-sided
    bootstrap p;
  - the same delta in IDH-wildtype patients (guard: a gain counts only if it holds there);
  - S1 vs its within-class shuffled partner (guard: transfer must be patient-specific);
  - Holm adjustment over all S1 / S2 - S0 comparisons. C009 - C001 is the single primary
    comparison and is also reported unadjusted.
Image configs: each arm at the checkpoint maximising its own repeat-mean CV primary (as in the
earlier CV work; optimistic for both arms alike). TCGA-LGG AUROC is descriptive only.
Writes outputs/tmonet_mri_distill_v1/comparison.{json,csv}.

v2: python scripts/compare_distillation.py --grid configs/tmonet_mri_distill_v2_grid.json --out outputs/tmonet_mri_distill_v2
A grid with a "comparisons" list is evaluated exactly as listed ([new, ref, role], role primary | secondary |
exploratory); Holm runs over the secondary rows only, the primary is reported unadjusted, exploratory rows get no
adjusted p. Same bootstrap draws, metric and guards as v1.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_mri_distillation as tm  # noqa: E402

BOOTSTRAPS, SEED, PRIMARY_PAIR = 2000, 20261101, ("C009", "C001")


def load_embedding_runs(grid):
    runs = {}
    for cfg in grid["embedding_configs"]:
        f = tm.OUT / "runs" / cfg["id"] / "oof.npz"
        if f.exists():
            runs[cfg["id"]] = (cfg, np.load(f)["logits"].mean(0))
    return runs


def load_image_runs(grid, ids, y, cohort):
    runs = {}
    for cfg in grid["image_configs"]:
        f = (tm.ROOT / cfg["existing_s0_run"] / "oof.npz") if cfg["existing_s0_run"] else tm.OUT / "image_runs" / cfg["id"] / "oof.npz"
        if not f.exists():
            continue
        d = np.load(f, allow_pickle=False)
        if cfg["existing_s0_run"]:  # mgmt_cv.py layout: one array per protocol and checkpoint
            prefix = cfg["protocol"].replace(":", "__") + "__e"
            keys = {int(k[len(prefix):]): k for k in d.files if k.startswith(prefix)}
            if not keys or list(d["ids"]) != ids:
                continue
        else:
            keys = {int(k[1:]): k for k in d.files if k.startswith("e") and k[1:].isdigit()}
        curve = {e: np.mean([tm.primary(y, d[k][r], cohort) for r in range(tm.REPEATS)]) for e, k in keys.items()}
        best = max(curve, key=lambda e: (curve[e], -e))
        runs[cfg["id"]] = (cfg, d[keys[best]].mean(0), best)
    return runs


def draws(cohort):
    rng = np.random.default_rng(SEED)
    idx = {c: np.flatnonzero(cohort == c) for c in tm.PRIMARY}
    return [{c: rng.choice(i, len(i)) for c, i in idx.items()} for _ in range(BOOTSTRAPS)]


def delta(y, cohort, idh_wt, z_new, z_ref, boot):
    out = {"new": tm.primary(y, z_new, cohort), "ref_primary": tm.primary(y, z_ref, cohort)}
    out["delta"] = out["new"] - out["ref_primary"]
    d = []
    for s in boot:
        v = []
        for c, i in s.items():
            if len(set(y[i])) == 2:
                v.append(roc_auc_score(y[i], z_new[i]) - roc_auc_score(y[i], z_ref[i]))
        if len(v) == len(s):
            d.append(np.mean(v))
    d = np.array(d)
    out["ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    out["p_boot"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    out["delta_idh_wildtype"] = float(roc_auc_score(y[idh_wt], z_new[idh_wt]) - roc_auc_score(y[idh_wt], z_ref[idh_wt]))
    lgg = cohort == "tcga_lgg"
    out["tcga_lgg_auroc_new"] = float(roc_auc_score(y[lgg], z_new[lgg]))
    out["tcga_lgg_auroc_ref"] = float(roc_auc_score(y[lgg], z_ref[lgg]))
    return out


def holm(rows):
    order = sorted(range(len(rows)), key=lambda i: rows[i]["p_boot"])
    m, running = len(rows), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * rows[i]["p_boot"]))
        rows[i]["p_holm"] = running


def listed_comparisons(grid, y, cohort, idh_wt, boot):
    """v2: exactly the pre-specified [new, ref, role] comparisons of the grid."""
    emb = load_embedding_runs(grid)
    results, missing = [], []
    for new, ref, role in grid["comparisons"]:
        if new not in emb or ref not in emb:
            missing.append([new, ref])
            continue
        cfg, ref_cfg = emb[new][0], emb[ref][0]
        results.append({"level": "embedding", "id": new, "ref": ref, "role": role,
                        "comparison": f"{cfg['arm']} - {ref_cfg['arm']}", "group": cfg["group"],
                        "backbone": cfg["backbone"], "population": cfg["population"], "teacher": cfg["teacher"],
                        "temperature": cfg["temperature"], "beta": cfg["beta"],
                        **delta(y, cohort, idh_wt, emb[new][1], emb[ref][1], boot)})
    family = [r for r in results if r["role"] == "secondary"]
    holm(family)
    for r in results:
        r["primary_comparison"] = r["role"] == "primary"
    return results, family, {"embedding": len(emb)}, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grid", type=Path, help="grid file (default: v1's)")
    parser.add_argument("--out", type=Path, help="experiment folder (default: v1's)")
    args = parser.parse_args()
    tm.configure(args.grid, args.out)
    grid = json.loads(tm.GRID.read_text())
    rows = tm.development_rows()
    ids = [r["patient_id"] for r in rows]
    y = np.array([r["mgmt"] for r in rows])
    cohort = np.array([r["cohort"] for r in rows])
    idh_wt = np.array([r["idh"] == "0" for r in rows])
    boot = draws(cohort)
    if "comparisons" in grid:
        results, family, finished, missing = listed_comparisons(grid, y, cohort, idh_wt, boot)
        return write(results, family, finished, grid.get("primary_pair"), missing)
    results = []
    emb = load_embedding_runs(grid)
    s0 = {(c["backbone"], c["population"]): cid for cid, (c, _) in emb.items() if c["arm"] == "S0"}
    shuffled = {(c["backbone"], c["population"], c["teacher"]): cid for cid, (c, _) in emb.items() if c["arm"] == "S1_shuffled"}
    for cid, (cfg, z) in emb.items():
        if cfg["arm"] == "S0":
            continue
        ref = s0.get((cfg["backbone"], cfg["population"]))
        if ref is None:
            continue
        row = {"level": "embedding", "id": cid, "ref": ref, "comparison": f"{cfg['arm']} - S0", "group": cfg["group"],
               "backbone": cfg["backbone"], "population": cfg["population"], "teacher": cfg["teacher"],
               "temperature": cfg["temperature"], "beta": cfg["beta"], **delta(y, cohort, idh_wt, z, emb[ref][1], boot)}
        results.append(row)
        sh = shuffled.get((cfg["backbone"], cfg["population"], cfg["teacher"]))
        if cfg["arm"] == "S1" and cfg["group"] == "s1" and sh:
            results.append({**{k: row[k] for k in ("level", "backbone", "population", "teacher", "temperature", "beta", "group")},
                            "id": cid, "ref": sh, "comparison": "S1 - S1_shuffled",
                            **delta(y, cohort, idh_wt, z, emb[sh][1], boot)})
    img = load_image_runs(grid, ids, y, cohort)
    img_s0 = {c["protocol"]: cid for cid, (c, _, _) in img.items() if c["arm"] == "S0"}
    for cid, (cfg, z, e) in img.items():
        ref = img_s0.get(cfg["protocol"])
        if cfg["arm"] == "S0" or ref is None:
            continue
        results.append({"level": "image", "id": cid, "ref": ref, "comparison": "S1 - S0", "group": "image",
                        "backbone": cfg["protocol"], "population": cfg["protocol"].split(":")[2], "teacher": cfg["teacher"],
                        "temperature": cfg["temperature"], "beta": 0.0, "epoch_new": e, "epoch_ref": img[ref][2],
                        **delta(y, cohort, idh_wt, z, img[ref][1], boot)})
    family = [r for r in results if r["comparison"] in ("S1 - S0", "S2 - S0")]  # controls are not tests
    holm(family)
    for r in results:
        r["primary_comparison"] = (r["id"], r["ref"]) == PRIMARY_PAIR
    return write(results, family, {"embedding": len(emb), "image": len(img)}, PRIMARY_PAIR)


def write(results, family, finished, primary_pair, missing=None):
    out = tm.OUT / "comparison"
    extra = {"grid": str(tm.GRID), "missing_runs": missing} if missing is not None else {}
    (out.with_suffix(".json")).write_text(json.dumps({
        "bootstraps": BOOTSTRAPS, "seed": SEED, "primary_pair": primary_pair, "holm_family_size": len(family),
        "configs_finished": finished, **extra, "results": results}, indent=2) + "\n")
    fields = ["level", "id", "ref", "role", "comparison", "group", "backbone", "population", "teacher", "temperature", "beta",
              "new", "ref_value", "delta", "ci_low", "ci_high", "p_boot", "p_holm", "delta_idh_wildtype",
              "tcga_lgg_auroc_new", "tcga_lgg_auroc_ref", "primary_comparison"]
    with out.with_suffix(".csv").open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow({**r, "ref_value": r["new"] - r["delta"], "ci_low": r["ci95"][0], "ci_high": r["ci95"][1]})
    for r in sorted(results, key=lambda r: (r["level"], r["comparison"], r["id"])):
        print(f"{r['level']:9} {r['id']} vs {r['ref']:5} {r['comparison']:16} {str(r['backbone']):26} {r['population']:12} "
              f"{str(r['teacher']):36} T{r['temperature']} b{r['beta']}  {r['new']:.3f} vs {r['new'] - r['delta']:.3f}  "
              f"d {r['delta']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] p {r['p_boot']:.3f}"
              + (f" holm {r['p_holm']:.3f}" if "p_holm" in r else "") +
              f"  IDHwt d {r['delta_idh_wildtype']:+.3f}{'  PRIMARY' if r['primary_comparison'] else ''}")


if __name__ == "__main__":
    sys.exit(main())
