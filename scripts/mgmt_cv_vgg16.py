#!/usr/bin/env python3
"""Literature-style 2D VGG16 baseline under the project's 5x5 CV (configs/mgmt_vgg16_baseline.json).

    python scripts/mgmt_cv_vgg16.py cache --configs V01 V02   # central slices at 224x224 (images only)
    python scripts/mgmt_cv_vgg16.py run --configs V01 V02
    python scripts/mgmt_cv_vgg16.py compare

Ported from github.com/freddy-oulia/MGMT_Promoter_Methylation_Prediction (vgg16.py, pre_processing.py,
unimodal_run.py): ImageNet VGG16 with frozen conv features, a new trainable first conv taking n_slices
channels, trainable classifier, CrossEntropy, Adam 1e-5, batch 64, early stopping on accuracy (patience
50, at most 500 epochs). Deviations (in the config): early stopping on an inner 20% hold-out of the outer
training fold, softmax scores instead of labels, mixed precision. 483 development patients, the folds of
scripts/mgmt_cv.py; no development-test or UCSF patient is read. Writes outputs/mgmt_vgg16_baseline/.
"""
import argparse
import copy
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torchvision import models

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_distillation as cd  # noqa: E402
import mgmt_finetune as ft  # noqa: E402
import train_mri_distillation as tm  # noqa: E402

ROOT = ft.ROOT
CONFIG = ROOT / "configs/mgmt_vgg16_baseline.json"
OUT = ROOT / "outputs/mgmt_vgg16_baseline"
SIZE, BATCH, LR, PATIENCE, MAX_EPOCHS, HOLDOUT, PERMUTATIONS = 224, 64, 1e-5, 50, 500, 0.2, 1000
AXIS = {"axial": 2}  # NIfTI (x, y, z) in LPS: z is superior-inferior


# ------------------------------------------------------------------ preprocessing (pre_processing.py)

def remove_0_padding(data):
    """Drop all-zero planes in every axis (source: pre_processing.remove_0_padding)."""
    for d in range(3):
        keep = np.moveaxis(data, d, 0).reshape(data.shape[d], -1).any(1)
        data = np.compress(keep, data, axis=d)
    return data


def picking_slices(data, n, dim):
    """Central n slices along dim, with the source's odd / even index rules."""
    if n >= data.shape[dim]:
        return data
    mid = data.shape[dim] // 2
    if n == 1:
        return np.take(data, [mid], axis=dim)
    half = n // 2
    start = max(0, mid - half) + (1 if data.shape[dim] % 2 == 0 and n % 2 != 0 else 0)
    stop = min(data.shape[dim], mid + half) + (1 if data.shape[dim] % 2 != 0 and n % 2 != 0 else 0)
    return np.take(data, range(start, stop), axis=dim)


def preprocess(args):
    path, n, dim = args
    data = remove_0_padding(np.asarray(nib.load(path).dataobj, dtype=np.float32))
    scan = picking_slices(data, n, dim)
    scan = np.moveaxis(scan, dim, 0)
    scan = np.stack([cv2.resize(s, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for s in scan])
    scan = (scan - scan.mean()) / scan.std()
    if len(scan) < n:
        scan = np.concatenate([scan, np.zeros((n - len(scan), SIZE, SIZE), np.float32)])
    return scan.astype(np.float16)


def cache_path(cfg):
    return OUT / "cache" / f"{cfg['sequence']}_{cfg['plane']}_{cfg['n_slices']}.npz"


def build_cache(cfg, rows, workers):
    path = cache_path(cfg)
    ids = [r["patient_id"] for r in rows]
    if path.exists() and np.load(path)["ids"].tolist() == ids:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(ft.paths_for(r["cohort"], r["patient_id"])[cfg["sequence"]], cfg["n_slices"], AXIS[cfg["plane"]]) for r in rows]
    t = time.perf_counter()
    with Pool(workers) as pool:
        x = np.stack(pool.map(preprocess, jobs, chunksize=4))
    if not np.isfinite(x.astype(np.float32)).all():
        raise SystemExit(f"{cfg['id']}: non-finite values after preprocessing")
    np.savez(path, x=x, ids=np.array(ids))
    print(f"{cfg['id']}: cached {x.shape} in {time.perf_counter() - t:.0f}s -> {path.relative_to(ROOT)}", flush=True)


# ------------------------------------------------------------------ model (vgg16.py, one modality)

class VGG16(torch.nn.Module):
    def __init__(self, n_channels):
        super().__init__()
        base = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        self.features = base.features
        self.features.requires_grad_(False)
        first = self.features[0]
        if first.in_channels != n_channels:
            self.features[0] = torch.nn.Conv2d(n_channels, first.out_channels, first.kernel_size, first.stride,
                                               first.padding, bias=True)  # new, trainable
        self.avgpool = base.avgpool
        self.classifier = base.classifier
        self.classifier[6] = torch.nn.Linear(4096, 2)

    def forward(self, x):
        return self.classifier(torch.flatten(self.avgpool(self.features(x)), 1))


def scores(model, x, idx, device):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for s in range(0, len(idx), BATCH):
            out.append(model(x[idx[s:s + BATCH]].to(device, non_blocking=True).float()).float().cpu())
    return torch.cat(out).numpy()


def train_fold(x, y, cohort, tr, va, seed, device):
    strata = np.array([f"{c}:{t}" for c, t in zip(cohort[tr], y[tr])])
    fit, stop = train_test_split(tr, test_size=HOLDOUT, stratify=strata, random_state=seed + 958)  # 1000 + 100 r + k
    torch.manual_seed(seed)
    model = VGG16(x.shape[1]).to(device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    scaler = torch.cuda.amp.GradScaler()
    yt = torch.as_tensor(y)
    generator = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, patience = None, None, 0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = fit[torch.randperm(len(fit), generator=generator).numpy()]
        for s in range(0, len(order), BATCH):
            b = order[s:s + BATCH]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = F.cross_entropy(model(x[b].to(device, non_blocking=True).float()).float(), yt[b].to(device))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        acc = float((scores(model, x, stop, device).argmax(1) == y[stop]).mean())
        if best is None or acc > best:
            best, best_epoch, patience = acc, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            patience += 1
            if patience == PATIENCE:
                break
    model.load_state_dict(best_state)
    s = scores(model, x, va, device)
    return s[:, 1] - s[:, 0], {"best_epoch": best_epoch, "stopped_epoch": epoch, "holdout_accuracy": best,
                               "n_fit": int(len(fit)), "n_holdout": int(len(stop))}


def run(cfgs, rows):
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    y = np.array([r["mgmt"] for r in rows])
    cohort = np.array([r["cohort"] for r in rows])
    idh_wt = np.array([r["idh"] == "0" for r in rows])
    for cfg in cfgs:
        out = OUT / cfg["id"]
        if (out / "oof.npz").exists():
            print(f"{cfg['id']}: exists, skipped", flush=True)
            continue
        d = np.load(cache_path(cfg))
        if d["ids"].tolist() != [r["patient_id"] for r in rows]:
            raise SystemExit("cache rows differ from the development rows")
        x = torch.from_numpy(d["x"]).pin_memory()
        z, folds, t0 = np.full((tm.REPEATS, len(y)), np.nan), [], time.perf_counter()
        for r, split in enumerate(tm.outer_folds(y, cohort)):
            for k, (tr, va) in enumerate(split):
                t = time.perf_counter()
                z[r, va], info = train_fold(x, y, cohort, tr, va, 42 + 100 * r + k, device)
                folds.append({"repeat": r, "fold": k, **info, "seconds": round(time.perf_counter() - t)})
                print(f"{cfg['id']} repeat {r + 1}/5 fold {k + 1}/5: best epoch {info['best_epoch']}, stopped "
                      f"{info['stopped_epoch']}, hold-out acc {info['holdout_accuracy']:.3f} "
                      f"[{time.perf_counter() - t:.0f}s]", flush=True)
        reps = [tm.metrics(y, z[r], cohort, idh_wt) for r in range(tm.REPEATS)]
        summary = {k: float(np.nanmean([m[k] for m in reps])) for k in reps[0]}
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "oof.npz", ids=np.array([r["patient_id"] for r in rows]), y=y, cohort=cohort, logits=z)
        (out / "result.json").write_text(json.dumps({
            "config": cfg, "summary": summary, "per_repeat": reps, "folds": folds,
            "seconds": round(time.perf_counter() - t0), "test_split_used": False, "ucsf_used": False}, indent=2,
            default=float) + "\n")
        print(f"{cfg['id']}: primary {summary['primary']:.3f} IDH-wt {summary['auroc_idh_wildtype']:.3f}", flush=True)


def permutation_p(y, z, cohort, seed=20261101):
    rng = np.random.default_rng(seed)
    observed = tm.primary(y, z, cohort)
    null = []
    for _ in range(PERMUTATIONS):
        yp = y.copy()
        for c in tm.PRIMARY:
            i = np.flatnonzero(cohort == c)
            yp[i] = rng.permutation(y[i])
        null.append(tm.primary(yp, z, cohort))
    return float((1 + np.sum(np.array(null) >= observed)) / (1 + PERMUTATIONS)), float(np.percentile(null, 95))


def compare(cfgs, rows):
    ids = [r["patient_id"] for r in rows]
    y = np.array([r["mgmt"] for r in rows])
    cohort = np.array([r["cohort"] for r in rows])
    idh_wt = np.array([r["idh"] == "0" for r in rows])
    boot = cd.draws(cohort)
    refs = {"I06_e25": (tm.OUT / "image_runs/I06/oof.npz", "e25"), "C005": (tm.OUT / "runs/C005/oof.npz", "logits")}
    ref_z = {}
    for name, (f, key) in refs.items():
        d = np.load(f)
        if d["ids"].tolist() != ids:
            raise SystemExit(f"{name}: patient order differs")
        ref_z[name] = d[key].mean(0)
    ref_z["age_sex"] = tm.age_sex_reference(rows).mean(0)
    results = []
    for cfg in cfgs:
        f = OUT / cfg["id"] / "oof.npz"
        if not f.exists():
            continue
        d = np.load(f)
        if d["ids"].tolist() != ids:
            raise SystemExit(f"{cfg['id']}: patient order differs")
        z = d["logits"].mean(0)
        p, null95 = permutation_p(y, z, cohort)
        row = {"id": cfg["id"], "sequence": cfg["sequence"], "primary": tm.primary(y, z, cohort),
               "primary_mean_over_repeats": float(np.mean([tm.primary(y, v, cohort) for v in d["logits"]])),
               "permutation_p": p, "permutation_null_95th": null95, "versus": {}}
        for name, zr in ref_z.items():
            row["versus"][name] = cd.delta(y, cohort, idh_wt, z, zr, boot)
        results.append(row)
    for name in ("I06_e25", "C005", "age_sex"):  # Holm over the configs, per reference
        block = [r["versus"][name] for r in results]
        cd.holm(block)
    (OUT / "comparison.json").write_text(json.dumps({"results": results, "bootstraps": cd.BOOTSTRAPS, "seed": cd.SEED,
                                                    "permutations": PERMUTATIONS}, indent=2) + "\n")
    for r in results:
        print(f"{r['id']} {r['sequence']:6} primary {r['primary']:.3f} (mean over repeats {r['primary_mean_over_repeats']:.3f}) "
              f"perm p {r['permutation_p']:.3f}")
        for name, v in r["versus"].items():
            print(f"    vs {name:8} {v['ref_primary']:.3f}  d {v['delta']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] "
                  f"p {v['p_boot']:.3f} holm {v['p_holm']:.3f}  IDHwt d {v['delta_idh_wildtype']:+.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("cache", "run", "compare"))
    parser.add_argument("--configs", nargs="+")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    grid = {c["id"]: c for c in json.loads(CONFIG.read_text())["configs"]}
    cfgs = [grid[c] for c in (args.configs or grid)]
    rows = tm.development_rows()
    if args.mode == "cache":
        for cfg in cfgs:
            build_cache(cfg, rows, args.workers)
    elif args.mode == "run":
        run(cfgs, rows)
    else:
        compare(cfgs, rows)


if __name__ == "__main__":
    sys.exit(main())
