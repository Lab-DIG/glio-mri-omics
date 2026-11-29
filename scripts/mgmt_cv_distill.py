#!/usr/bin/env python3
"""Image-level students (end-to-end ResNet18) with TMO-Net prediction distillation, on the 5x5 CV folds
of scripts/mgmt_cv.py (tmonet_mri_distillation_plan.md; configs/tmonet_mri_distill_grid.json "image_configs").

    python scripts/mgmt_cv_distill.py --configs I06 I07

The training loop is scripts/mgmt_cv.py:train_checkpoints with one added term,
alpha * T^2 * KL(teacher || student) over paired patients in each batch (teacher targets of
the outer fold, key r{r}_k{k}_i-1, from scripts/export_tmonet_targets.py). alpha is fixed per
config (0.5; inner selection would cost days of GPU time). With alpha = 0 the loop equals
train_checkpoints (tests/test_mgmt_cv_distill.py). S0 configs that already exist as CV runs
(existing_s0_run) are not rerun. Post-hoc controls (configs/tmonet_mri_distill_posthoc.json) set
target_mode: "shuffled" (targets permuted within MGMT class, as S1_shuffled of the embedding grid) or
"class_mean" (each paired patient gets its class's mean teacher probability in that training fold).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mgmt_cv  # noqa: E402
import mgmt_finetune as ft  # noqa: E402
import train_mri_distillation as tm  # noqa: E402

OUT = tm.OUT / "image_runs"
POSTHOC = tm.ROOT / "configs/tmonet_mri_distill_posthoc.json"


def class_mean(p, y):
    """Each paired patient's target replaced by the mean target of its class (NaN stays NaN)."""
    out = p.copy()
    for c in (0, 1):
        m = np.isfinite(p) & (y == c)
        out[m] = p[m].mean()
    return out


def train_checkpoints_kd(x, y, cohort, train_idx, val_idx, init, depth, seed, checkpoints, device,
                         p=None, alpha=0.0, temperature=2.0):
    """mgmt_cv.train_checkpoints + KL to teacher probabilities p (aligned with train_idx; NaN = unpaired)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ft.Classifier(init, depth).to(device)
    groups = [{"params": model.head.parameters(), "lr": ft.LR_HEAD}]
    if depth != "head":
        groups.append({"params": [q for m in model.trainable_modules for q in m.parameters()], "lr": ft.LR_ENCODER})
    optimizer = torch.optim.AdamW(groups, weight_decay=ft.WEIGHT_DECAY)
    w = torch.tensor(ft.class_weights(y[train_idx], cohort[train_idx]))
    yt = torch.tensor(y[train_idx], dtype=torch.float32)
    pt = torch.tensor(p if p is not None else np.full(len(train_idx), np.nan, np.float32))
    generator = torch.Generator(device=device).manual_seed(seed)
    scaler = torch.cuda.amp.GradScaler(enabled=ft.AMP)
    out = {}
    for epoch in range(1, max(checkpoints) + 1):
        model.train()
        order = np.random.permutation(len(train_idx))
        optimizer.zero_grad(set_to_none=True)
        for step, start in enumerate(range(0, len(order), ft.BATCH), 1):
            b = order[start:start + ft.BATCH]
            if len(b) < 2:
                continue
            xb = ft.augment(x[train_idx[b]].to(device), generator)
            with torch.autocast(device.type, dtype=torch.float16, enabled=ft.AMP):
                logits = model(xb)
            loss = (F.binary_cross_entropy_with_logits(logits.float(), yt[b].to(device), reduction="none")
                    * w[b].to(device)).mean()
            pb = pt[b].to(device)
            paired = torch.isfinite(pb)
            if alpha > 0 and paired.any():
                loss = loss + alpha * temperature ** 2 * tm.soft_kl(logits.float()[paired], pb[paired], temperature)
            loss = loss / ft.ACCUMULATE
            scaler.scale(loss).backward()
            if step % ft.ACCUMULATE == 0 or start + ft.BATCH >= len(order):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        if epoch in checkpoints:
            out[epoch] = ft.predict(model, x[val_idx], device)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    grid = {c["id"]: c for c in json.loads(tm.GRID.read_text())["image_configs"]}
    grid.update({c["id"]: c for c in json.loads(POSTHOC.read_text())["image_configs"]})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = tm.development_rows()
    all_rows = ft.labelled_rows()
    x_all = ft.load_cache(all_rows, args.workers)
    dev = np.array([r["split"] in ("train", "validation") for r in all_rows])
    x = x_all[torch.from_numpy(np.flatnonzero(dev))]
    del x_all
    ids = [r["patient_id"] for r in rows]
    y = np.array([r["mgmt"] for r in rows])
    cohort = np.array([r["cohort"] for r in rows])
    idh_mut = np.array([r["idh"] == "1" for r in rows])
    idh_wt = np.array([r["idh"] == "0" for r in rows])
    for cid in args.configs:
        cfg = grid[cid]
        if cfg["existing_s0_run"]:
            print(f"{cid}: S0 exists at {cfg['existing_s0_run']}, not rerun", flush=True)
            continue
        out = OUT / cid
        if out.exists() and any(out.iterdir()):
            print(f"{cid}: exists, skipped", flush=True)
            continue
        targets = tm.Targets(tm.OUT / "targets" / f"{cfg['teacher']}.npz", ids) if cfg["teacher"] else tm.Targets(None, ids)
        if cfg["teacher"] and targets.p is None:
            print(f"{cid}: teacher targets missing, skipped", flush=True)
            continue
        init, depth, population = cfg["protocol"].split(":")
        z = {e: np.full((tm.REPEATS, len(y)), np.nan) for e in cfg["checkpoints"]}
        for r, split in enumerate(tm.outer_folds(y, cohort)):
            for k, (tr, va) in enumerate(split):
                t = time.perf_counter()
                if population == "idh_wildtype":
                    tr = tr[~idh_mut[tr]]
                mode = cfg.get("target_mode", "teacher")
                if mode == "shuffled":
                    p, _ = targets.get(f"r{r}_k{k}_i-1", tr, np.random.default_rng(tm.SEED + 100 * r + k), y)
                else:
                    p, _ = targets.get(f"r{r}_k{k}_i-1", tr)
                    if mode == "class_mean":
                        p = class_mean(p, y[tr])
                preds = train_checkpoints_kd(x, y, cohort, tr, va, init, depth, 42 + 100 * r + k, cfg["checkpoints"],
                                             device, p, cfg["alpha"], cfg["temperature"])
                for e, v in preds.items():
                    z[e][r, va] = v
                print(f"{cid} repeat {r + 1}/5 fold {k + 1}/5: {time.perf_counter() - t:.0f}s", flush=True)
        curve = {e: float(np.mean([mgmt_cv.metrics(y, z[e][r], cohort, idh_wt)["primary_mean_within_cohort"]
                                   for r in range(tm.REPEATS)])) for e in z}
        out.mkdir(parents=True)
        np.savez(out / "oof.npz", ids=np.array(ids), y=y, cohort=cohort, **{f"e{e}": v for e, v in z.items()})
        (out / "result.json").write_text(json.dumps({"config": cfg, "primary_by_checkpoint": curve,
                                                     "teacher": targets.meta, "test_split_used": False,
                                                     "ucsf_used": False}, indent=2) + "\n")
        print(f"{cid}: primary by checkpoint {curve}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
