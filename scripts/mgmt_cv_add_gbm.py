#!/usr/bin/env python3
"""H3 test: add the 63 MGMT-labelled TCGA-GBM patients to every training fold (configs/mgmt_add_gbm.json).

    python scripts/mgmt_cv_add_gbm.py image --configs G01 G02
    python scripts/mgmt_cv_add_gbm.py embedding --configs G03 G04
    python scripts/mgmt_cv_add_gbm.py compare

The 483 development patients keep the 5x5 outer folds (and, for embedding students, the inner folds) of
scripts/mgmt_cv.py / scripts/train_mri_distillation.py. TCGA-GBM patients are appended to every training
set and never evaluated, so out-of-fold predictions cover exactly the reference patients and the deltas
are paired. Image runs use scripts/mgmt_cv_distill.py:train_checkpoints_kd at alpha = 0 (equal to
mgmt_cv.train_checkpoints) with the reference seeds; embedding runs use the S0 student of
train_mri_distillation.py on the CPU. Writes outputs/mgmt_add_gbm/<id>/ and comparison.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_distillation as cd  # noqa: E402
import mgmt_cv_distill as kd  # noqa: E402
import mgmt_finetune as ft  # noqa: E402
import tcga_gbm_cohort as gbm  # noqa: E402
import train_mri_distillation as tm  # noqa: E402

CONFIG = ft.ROOT / "configs/mgmt_add_gbm.json"
OUT = ft.ROOT / "outputs/mgmt_add_gbm"
REFERENCES = {  # id -> (file, key or key prefix)
    "G01": (tm.OUT / "image_runs/I06/oof.npz", "e"),
    "G02": (ft.ROOT / "outputs/mgmt_cv/cv_shortlist_b/oof.npz", "ssl__head__idh_wildtype__e"),
    "G03": (tm.OUT / "runs/C005/oof.npz", "logits"),
    "G04": (tm.OUT / "runs/C001/oof.npz", "logits"),
}


def combined():
    rows, extra = tm.development_rows(), gbm.labelled()
    both = rows + extra
    y = np.array([r["mgmt"] for r in both])
    cohort = np.array([r["cohort"] for r in both])
    idh_mut = np.array([r["idh"] == "1" for r in both])
    return rows, extra, y, cohort, idh_mut, np.arange(len(rows), len(both))


def add_extra(tr, extra_idx, idh_mut, population):
    tr = np.concatenate([tr, extra_idx])
    return tr[~idh_mut[tr]] if population == "idh_wildtype" else tr


def save(cid, cfg, ids, y, cohort, arrays, extra):
    out = OUT / cid
    out.mkdir(parents=True)
    np.savez(out / "oof.npz", ids=np.array(ids), y=y, cohort=cohort, **arrays)
    (out / "result.json").write_text(json.dumps({"config": cfg, **extra, "n_extra_tcga_gbm": len(gbm.labelled()),
                                                 "test_split_used": False, "ucsf_used": False}, indent=2, default=float) + "\n")


def run_image(cfgs, workers):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, extra, y, cohort, idh_mut, extra_idx = combined()
    n = len(rows)
    all_rows = ft.labelled_rows()
    x_all = ft.load_cache(all_rows, workers)
    dev = np.array([r["split"] in ("train", "validation") for r in all_rows])
    if [r["patient_id"] for r, d in zip(all_rows, dev) if d] != [r["patient_id"] for r in rows]:
        raise SystemExit("cache rows differ from the development rows")
    x = torch.cat([x_all[torch.from_numpy(np.flatnonzero(dev))], gbm.load_images(extra, workers)])
    del x_all
    for cfg in cfgs:
        if (OUT / cfg["id"]).exists():
            print(f"{cfg['id']}: exists, skipped", flush=True)
            continue
        init, depth, population = cfg["protocol"].split(":")
        z = {e: np.full((tm.REPEATS, n), np.nan) for e in cfg["checkpoints"]}
        n_train = []
        for r, split in enumerate(tm.outer_folds(y[:n], cohort[:n])):
            for k, (tr, va) in enumerate(split):
                t = time.perf_counter()
                tr = add_extra(tr, extra_idx, idh_mut, population)
                n_train.append(int(len(tr)))
                preds = kd.train_checkpoints_kd(x, y, cohort, tr, va, init, depth, 42 + 100 * r + k, cfg["checkpoints"], device)
                for e, v in preds.items():
                    z[e][r, va] = v
                print(f"{cfg['id']} repeat {r + 1}/5 fold {k + 1}/5: {time.perf_counter() - t:.0f}s", flush=True)
        curve = {e: float(np.mean([tm.primary(y[:n], z[e][r], cohort[:n]) for r in range(tm.REPEATS)])) for e in z}
        save(cfg["id"], cfg, [r["patient_id"] for r in rows], y[:n], cohort[:n], {f"e{e}": v for e, v in z.items()},
             {"primary_by_checkpoint": curve, "n_train_per_fold": n_train})
        print(f"{cfg['id']}: primary by checkpoint {curve}", flush=True)


def gbm_embeddings(backbone, ids):
    import csv
    folder = tm.FEATURES / backbone / gbm.COHORT
    x = np.load(folder / "global_features.npy")
    with (folder / "samples.csv").open(newline="") as handle:
        table = {r["patient_id"]: x[int(r["row"])] for r in csv.DictReader(handle)}
    return np.stack([table[i] for i in ids]).astype(np.float32)


def run_embedding(cfgs):
    device = torch.device("cpu")
    rows, extra, y, cohort, idh_mut, extra_idx = combined()
    n = len(rows)
    for cfg in cfgs:
        if (OUT / cfg["id"]).exists():
            print(f"{cfg['id']}: exists, skipped", flush=True)
            continue
        t0 = time.perf_counter()
        x = np.vstack([tm.embeddings(cfg["backbone"], [r["patient_id"] for r in rows]),
                       gbm_embeddings(cfg["backbone"], [r["patient_id"] for r in extra])])
        z, chosen = np.full((tm.REPEATS, n), np.nan), []
        for r, split in enumerate(tm.outer_folds(y[:n], cohort[:n])):
            for k, (tr, va) in enumerate(split):
                if cfg["population"] == "idh_wildtype":
                    tr = tr[~idh_mut[tr]]
                inner = {e: np.full(len(y), np.nan) for e in tm.EPOCH_CHOICES}
                for itr, iva in tm.inner_folds(tr, y, cohort, r, k):  # the reference inner folds, plus TCGA-GBM in training
                    itr = add_extra(itr, extra_idx, idh_mut, cfg["population"])
                    preds = tm.fit_predict(x, y, cohort, itr, iva, np.full(len(itr), np.nan, np.float32), None, 0.0, 0.0,
                                           2.0, max(tm.EPOCH_CHOICES), tm.STUDENT_SEEDS[0], device)
                    for e, v in preds.items():
                        inner[e][iva] = v
                scores = {e: tm.primary(y[tr], v[tr], cohort[tr]) for e, v in inner.items()}
                e = max(scores, key=lambda key: (scores[key], -key))
                full = add_extra(tr, extra_idx, idh_mut, cfg["population"])
                p = np.full(len(full), np.nan, np.float32)
                z[r, va] = np.mean([tm.fit_predict(x, y, cohort, full, va, p, None, 0.0, 0.0, 2.0, e, s, device)[e]
                                    for s in tm.STUDENT_SEEDS], axis=0)
                chosen.append({"repeat": r, "fold": k, "epochs": e, "inner_primary": scores[e], "n_train": int(len(full))})
        idh_wt = np.array([r["idh"] == "0" for r in rows])
        reps = [tm.metrics(y[:n], z[r], cohort[:n], idh_wt) for r in range(tm.REPEATS)]
        summary = {k: float(np.nanmean([m[k] for m in reps])) for k in reps[0]}
        save(cfg["id"], cfg, [r["patient_id"] for r in rows], y[:n], cohort[:n], {"logits": z},
             {"summary": summary, "chosen": chosen, "seconds": round(time.perf_counter() - t0)})
        print(f"{cfg['id']} {cfg['backbone']} primary {summary['primary']:.3f} IDH-wt {summary['auroc_idh_wildtype']:.3f}", flush=True)


def best_checkpoint(d, prefix, y, cohort):
    keys = {int(k[len(prefix):]): k for k in d.files if k.startswith(prefix) and k[len(prefix):].isdigit()}
    curve = {e: float(np.mean([tm.primary(y, d[k][r], cohort) for r in range(tm.REPEATS)])) for e, k in keys.items()}
    e = max(curve, key=lambda c: (curve[c], -c))
    return d[keys[e]].mean(0), e, curve


def compare(cfgs):
    rows = tm.development_rows()
    ids = [r["patient_id"] for r in rows]
    y = np.array([r["mgmt"] for r in rows])
    cohort = np.array([r["cohort"] for r in rows])
    idh_wt = np.array([r["idh"] == "0" for r in rows])
    boot = cd.draws(cohort)
    results = []
    for cfg in cfgs:
        f = OUT / cfg["id"] / "oof.npz"
        ref_file, ref_key = REFERENCES[cfg["id"]]
        if not f.exists() or not ref_file.exists():
            continue
        new, ref = np.load(f), np.load(ref_file, allow_pickle=False)
        if list(new["ids"]) != ids or list(ref["ids"]) != ids:
            raise SystemExit(f"{cfg['id']}: patient order differs from the development rows")
        row = {"id": cfg["id"], "level": cfg["level"], "reference": cfg["reference"]}
        if cfg["level"] == "image":
            z_new, row["epoch_new"], row["curve_new"] = best_checkpoint(new, "e", y, cohort)
            z_ref, row["epoch_ref"], row["curve_ref"] = best_checkpoint(ref, ref_key, y, cohort)
        else:
            z_new, z_ref = new["logits"].mean(0), ref["logits"].mean(0)
        row.update(cd.delta(y, cohort, idh_wt, z_new, z_ref, boot))
        results.append(row)
    cd.holm(results)
    (OUT / "comparison.json").write_text(json.dumps({"results": results, "bootstraps": cd.BOOTSTRAPS, "seed": cd.SEED},
                                                    indent=2) + "\n")
    for r in results:
        print(f"{r['id']} {r['level']:9} with GBM {r['new']:.3f} vs {r['ref_primary']:.3f}  d {r['delta']:+.3f} "
              f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] p {r['p_boot']:.3f} holm {r['p_holm']:.3f} "
              f"IDHwt d {r['delta_idh_wildtype']:+.3f}"
              + (f"  epochs {r['epoch_new']} vs {r['epoch_ref']}" if "epoch_new" in r else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("image", "embedding", "compare"))
    parser.add_argument("--configs", nargs="+")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    gbm.register()
    grid = {c["id"]: c for c in json.loads(CONFIG.read_text())["configs"]}
    cfgs = [grid[c] for c in (args.configs or grid)]
    if args.mode == "image":
        run_image([c for c in cfgs if c["level"] == "image"], args.workers)
    elif args.mode == "embedding":
        run_embedding([c for c in cfgs if c["level"] == "embedding"])
    else:
        compare(cfgs)


if __name__ == "__main__":
    sys.exit(main())
