#!/usr/bin/env python3
"""MRI-only MGMT students with and without TMO-Net distillation (tmonet_mri_distillation_plan.md sections 4-6).

    python scripts/train_mri_distillation.py --configs C001 C002 ...     # ids from configs/tmonet_mri_distill_grid.json
    python scripts/train_mri_distillation.py --group s0                  # every S0 config (no teacher needed)

Students work on frozen T1ce + FLAIR embeddings (outputs/features/mgmt_t1ce_flair/<backbone>/<cohort>):
Linear(d,128) -> GELU -> Dropout(0.3) -> Linear(128,64) -> GELU -> Linear(64,1); S2 adds a
64 -> 256 feature head. Loss per full batch of the outer (or inner) training fold:

    L = BCE_all_labelled (class-balanced within cohort)
        + alpha * T^2 * KL([p_T, 1-p_T] || [q_T, 1-q_T])  over paired patients
        + beta * MSE(feature head, standardized teacher embedding)  over paired patients

Teacher outputs come from a targets file written by scripts/export_tmonet_targets.py:
one target vector per (repeat, outer fold, inner fold), fitted without that split's held-out
patients. Targets are numpy constants (no gradients); patients without a target get the
supervised loss only. Folds are exactly scripts/mgmt_cv.py's (483 development patients,
5 x 5, seed 42, strata cohort x MGMT; ids asserted). alpha and the epoch count are chosen by
an inner 3-fold CV inside each outer training fold; the outer fold is predicted once.
No development-test or UCSF patient is used.

v2 (configs/tmonet_mri_distill_v2_grid.json, --grid/--out): a config may list "extra_cohorts" (e.g. tcga_gbm,
split train_extra). Their patients join every outer and inner training set, are never held out or scored,
and leave the 5 x 5 folds over the 483 development patients unchanged.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mgmt_finetune as ft  # noqa: E402
from compare_arms import to_float  # noqa: E402
from reexperiment import base_logit, fit_base_model  # noqa: E402

ROOT = ft.ROOT
GRID = ROOT / "configs/tmonet_mri_distill_grid.json"
FEATURES = ROOT / "outputs/features/mgmt_t1ce_flair"
OUT = ROOT / "outputs/tmonet_mri_distill_v1"
REFERENCE_OOF = ROOT / "outputs/mgmt_cv/cv_shortlist_b/oof.npz"  # fold/id reference
FOLDS, REPEATS, INNER, SEED = 5, 5, 3, 42
EPOCH_CHOICES = (50, 100, 200, 400)  # full-batch steps
LR, WEIGHT_DECAY, DROPOUT, STUDENT_SEEDS, CLIP = 1e-3, 1e-2, 0.3, (0, 1, 2), 1e-4
PRIMARY = ("utsw", "upenn")


# ------------------------------------------------------------------ data and folds

def configure(grid=None, out=None):
    """Point the module at another grid / output folder (v2); the defaults are v1's."""
    global GRID, OUT
    GRID, OUT = Path(grid) if grid else GRID, Path(out) if out else OUT


def extra_rows(cohorts):
    """Training-only rows of extra cohorts, in label-file order (never in a validation fold)."""
    rows = []
    for c in cohorts:
        if c != "tcga_gbm":
            raise SystemExit(f"unknown extra cohort {c}")
        import tcga_gbm_cohort
        rows += tcga_gbm_cohort.labelled()
    return rows


def with_extra(idx, extra, idh_mut=None):
    """Training indices plus the extra-cohort indices (IDH-mutant extras dropped when idh_mut is given)."""
    if idh_mut is not None:
        extra = extra[~idh_mut[extra]]
    return np.concatenate([idx, extra]).astype(int)


def development_rows():
    rows = [r for r in ft.labelled_rows() if r["split"] in ("train", "validation")]
    ref = np.load(REFERENCE_OOF, allow_pickle=False)["ids"].tolist()
    if [r["patient_id"] for r in rows] != ref:
        raise SystemExit("development rows differ from scripts/mgmt_cv.py's; folds would not be comparable")
    return rows


def outer_folds(y, cohort):
    strata = np.array([f"{c}:{t}" for c, t in zip(cohort, y)])
    return [list(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + r).split(np.zeros(len(y)), strata))
            for r in range(REPEATS)]


def inner_folds(train_idx, y, cohort, r, k):
    strata = np.array([f"{c}:{t}" for c, t in zip(cohort[train_idx], y[train_idx])])
    split = StratifiedKFold(INNER, shuffle=True, random_state=1000 + 100 * r + k)
    return [(train_idx[a], train_idx[b]) for a, b in split.split(np.zeros(len(train_idx)), strata)]


def embeddings(backbone, ids, cohorts=("utsw", "upenn", "tcga_lgg")):
    table = {}
    for cohort in cohorts:
        folder = FEATURES / backbone / cohort
        if not (folder / "global_features.npy").exists():
            raise SystemExit(f"missing embeddings {folder} (TCGA-LGG: scripts/export_tcga_lgg_t1ce_flair.py)")
        x = np.load(folder / "global_features.npy")
        with (folder / "samples.csv").open(newline="") as handle:
            for r in csv.DictReader(handle):
                table[r["patient_id"]] = x[int(r["row"])]
    return np.stack([table[i] for i in ids]).astype(np.float32)


class Targets:
    """Teacher targets per split key 'r{r}_k{k}_i{i}' (i = -1: whole outer training fold)."""

    def __init__(self, path, ids):
        if path is None:
            self.p = self.emb = None
            self.meta = {"teacher": None}
            return
        d = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(d["meta"]))
        index = {p: n for n, p in enumerate(d["ids"].tolist())}
        self.rows = np.array([index.get(i, -1) for i in ids])  # -1: no omics pair
        if "has_omics" in d.files:  # MRI patients of the teacher's id list without gex + methy are unpaired
            self.rows[(self.rows >= 0) & ~d["has_omics"][np.maximum(self.rows, 0)]] = -1
        self.p = {k[3:]: d[k] for k in d.files if k.startswith("p__")}
        self.emb = {k[5:]: d[k] for k in d.files if k.startswith("emb__")} or None

    def get(self, key, train_idx, shuffle_rng=None, y=None):
        """(p, emb) over train_idx; NaN where a patient has no pair. Raises if a paired training patient lacks a target."""
        n = len(train_idx)
        if self.p is None:
            return np.full(n, np.nan, np.float32), None
        rows = self.rows[train_idx]
        p = np.full(n, np.nan, np.float32)
        have = rows >= 0
        p[have] = self.p[key][rows[have]]
        if np.isnan(p[have]).any():
            raise SystemExit(f"targets {key}: a paired training patient has no target")
        emb = None
        if self.emb is not None:
            emb = np.full((n, self.emb[key].shape[1]), np.nan, np.float32)
            emb[have] = self.emb[key][rows[have]]
        if shuffle_rng is not None:  # within-class shuffled-target control
            for c in (0, 1):
                m = np.flatnonzero(have & (y[train_idx] == c))
                perm = shuffle_rng.permutation(m)
                p[m] = p[perm]
                if emb is not None:
                    emb[m] = emb[perm]
        return p, emb


# ------------------------------------------------------------------ student and loss

class Student(nn.Module):
    def __init__(self, d, feature_dim=None):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(128, 64), nn.GELU())
        self.head = nn.Linear(64, 1)
        self.feature = nn.Linear(64, feature_dim) if feature_dim else None

    def forward(self, x):
        h = self.body(x)
        return self.head(h).squeeze(1), (self.feature(h) if self.feature is not None else None)


def soft_kl(student_logit, teacher_p, temperature):
    """Mean KL([p_T,1-p_T] || [q_T,1-q_T]); teacher p clipped, turned into a logit and softened by T."""
    p = torch.clamp(teacher_p, CLIP, 1 - CLIP)
    p_t = torch.sigmoid(torch.logit(p) / temperature)
    log_q = F.logsigmoid(student_logit / temperature)
    log_1q = F.logsigmoid(-student_logit / temperature)
    kl = p_t * (torch.log(p_t) - log_q) + (1 - p_t) * (torch.log(1 - p_t) - log_1q)
    return kl.mean()


def loss_terms(logit, feature, y, w, p, emb, alpha, beta, temperature):
    """Returns (total, parts). p / emb are constants with NaN for unpaired patients (masked out)."""
    bce = (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * w).mean()
    total, parts = bce, {"bce": float(bce)}
    paired = torch.isfinite(p)
    if alpha > 0 and paired.any():
        kl = soft_kl(logit[paired], p[paired], temperature)
        total = total + alpha * temperature ** 2 * kl
        parts["kl"] = float(kl)
    if beta > 0 and emb is not None and paired.any():
        mse = F.mse_loss(feature[paired], emb[paired])
        total = total + beta * mse
        parts["feature"] = float(mse)
    return total, parts


def fit_predict(x, y, cohort, train_idx, eval_idx, p, emb, alpha, beta, temperature, epochs, seed, device):
    """Full-batch AdamW; returns {epoch: logits on eval_idx} for every epoch choice <= epochs."""
    mean, std = x[train_idx].mean(0), x[train_idx].std(0) + 1e-6
    xt = torch.tensor((x[train_idx] - mean) / std, device=device)
    xe = torch.tensor((x[eval_idx] - mean) / std, device=device)
    yt = torch.tensor(y[train_idx], dtype=torch.float32, device=device)
    wt = torch.tensor(ft.class_weights(y[train_idx], cohort[train_idx]), device=device)
    pt = torch.tensor(p, device=device)
    et = None
    if beta > 0 and emb is not None:
        have = np.isfinite(p)
        e = np.full_like(emb, np.nan)
        mu, sd = emb[have].mean(0), emb[have].std(0) + 1e-6  # standardized on training-pair embeddings only
        e[have] = (emb[have] - mu) / sd
        et = torch.tensor(e, device=device)
    torch.manual_seed(seed)
    model = Student(x.shape[1], et.shape[1] if et is not None else None).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    out = {}
    for step in range(1, epochs + 1):
        model.train()
        logit, feature = model(xt)
        loss, _ = loss_terms(logit, feature, yt, wt, pt, et, alpha, beta, temperature)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in EPOCH_CHOICES:
            model.eval()
            with torch.no_grad():
                out[step] = model(xe)[0].cpu().numpy()
    return out


def primary(y, z, cohort):
    vals = [roc_auc_score(y[cohort == c], z[cohort == c]) for c in PRIMARY if len(set(y[cohort == c])) == 2]
    return float(np.mean(vals)) if len(vals) == len(PRIMARY) else float("nan")


# ------------------------------------------------------------------ one configuration

def run_config(cfg, rows, device):
    n_dev = len(rows)
    extra_cohorts = cfg.get("extra_cohorts", [])
    rows = rows + extra_rows(extra_cohorts)
    extra = np.arange(n_dev, len(rows))
    ids = [r["patient_id"] for r in rows]
    y = np.array([r["mgmt"] for r in rows])
    cohort = np.array([r["cohort"] for r in rows])
    idh_mut = np.array([r["idh"] == "1" for r in rows])
    x = embeddings(cfg["backbone"], ids, ("utsw", "upenn", "tcga_lgg", *extra_cohorts))
    wt_only = idh_mut if cfg["population"] == "idh_wildtype" else None
    targets = Targets(OUT / "targets" / f"{cfg['teacher']}.npz" if cfg["teacher"] else None, ids)
    alphas = cfg["alphas"] if cfg["arm"] != "S0" else [0.0]
    beta, temperature = cfg["beta"], cfg["temperature"]
    z = np.full((REPEATS, n_dev), np.nan)
    chosen = []
    for r, split in enumerate(outer_folds(y[:n_dev], cohort[:n_dev])):
        for k, (tr, va) in enumerate(split):
            if cfg["population"] == "idh_wildtype":
                tr = tr[~idh_mut[tr]]
            shuffle = np.random.default_rng(SEED + 100 * r + k) if cfg["arm"] == "S1_shuffled" else None
            scores = {}
            inner_pred = {(a, e): np.full(len(y), np.nan) for a in alphas for e in EPOCH_CHOICES}
            for i, (itr, iva) in enumerate(inner_folds(tr, y, cohort, r, k)):
                suffix = "_wt" if cfg["population"] == "idh_wildtype" else ""  # population-specific inner keys
                itr = with_extra(itr, extra, wt_only)
                p, emb = targets.get(f"r{r}_k{k}_i{i}{suffix}", itr, shuffle, y)
                for a in alphas:
                    preds = fit_predict(x, y, cohort, itr, iva, p, emb, a, beta, temperature, max(EPOCH_CHOICES),
                                        STUDENT_SEEDS[0], device)
                    for e, v in preds.items():
                        inner_pred[(a, e)][iva] = v
            for key, v in inner_pred.items():  # tr holds development patients only
                scores[key] = primary(y[tr], v[tr], cohort[tr])
            a, e = max(scores, key=lambda key: (scores[key], -key[0], -key[1]))  # ties: smaller alpha, fewer epochs
            tr_all = with_extra(tr, extra, wt_only)
            p, emb = targets.get(f"r{r}_k{k}_i-1", tr_all, shuffle, y)
            z[r, va] = np.mean([fit_predict(x, y, cohort, tr_all, va, p, emb, a, beta, temperature, e, s, device)[e]
                                for s in STUDENT_SEEDS], axis=0)
            chosen.append({"repeat": r, "fold": k, "alpha": a, "epochs": e, "inner_primary": scores[(a, e)],
                           "n_train": int(len(tr_all)), "n_extra_train": int(len(tr_all) - len(tr)),
                           "n_paired_train": int(np.isfinite(p).sum())})
    return z, chosen, targets.meta


def metrics(y, z, cohort, idh_wt):
    m = {"primary": primary(y, z, cohort)}
    for c in ("utsw", "upenn", "tcga_lgg"):
        k = cohort == c
        m[f"auroc_{c}"] = roc_auc_score(y[k], z[k]) if len(set(y[k])) == 2 else float("nan")
    m["auroc_idh_wildtype"] = roc_auc_score(y[idh_wt], z[idh_wt])
    m["auroc_pooled"] = roc_auc_score(y, z)
    m["auprc_pooled"] = average_precision_score(y, z)
    m["brier_pooled"] = float(np.mean((1 / (1 + np.exp(-z)) - y) ** 2))
    m["prevalence"] = float(y.mean())
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--configs", nargs="+")
    parser.add_argument("--group", help="run every config whose 'group' field matches")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--grid", type=Path, help="grid file (default: v1's)")
    parser.add_argument("--out", type=Path, help="output folder (default: v1's)")
    args = parser.parse_args()
    configure(args.grid, args.out)
    grid_sha256 = hashlib.sha256(GRID.read_bytes()).hexdigest()
    grid = {c["id"]: c for c in json.loads(GRID.read_text())["embedding_configs"]}
    todo = args.configs or [c for c, v in grid.items() if v["group"] == args.group]
    if not todo:
        parser.error("no configurations selected")
    rows = development_rows()
    y = np.array([r["mgmt"] for r in rows])
    cohort = np.array([r["cohort"] for r in rows])
    idh_wt = np.array([r["idh"] == "0" for r in rows])
    device = torch.device(args.device)
    for cid in todo:
        cfg = grid[cid]
        out = OUT / "runs" / cid
        if out.exists() and any(out.iterdir()):
            print(f"{cid}: exists, skipped", flush=True)
            continue
        if cfg["teacher"] and not (OUT / "targets" / f"{cfg['teacher']}.npz").exists():
            print(f"{cid}: teacher targets {cfg['teacher']} not built, skipped", flush=True)
            continue
        t = time.perf_counter()
        z, chosen, teacher_meta = run_config(cfg, rows, device)
        reps = [metrics(y, z[r], cohort, idh_wt) for r in range(REPEATS)]
        summary = {k: float(np.nanmean([m[k] for m in reps])) for k in reps[0]}
        summary["primary_sd_over_repeats"] = float(np.std([m["primary"] for m in reps]))
        out.mkdir(parents=True)
        np.savez(out / "oof.npz", ids=np.array([r["patient_id"] for r in rows]), y=y, cohort=cohort, logits=z)
        (out / "result.json").write_text(json.dumps({
            "config": cfg, "grid": str(GRID), "grid_sha256": grid_sha256,
            "summary": summary, "per_repeat": reps, "chosen": chosen, "teacher": teacher_meta,
            "seconds": round(time.perf_counter() - t), "test_split_used": False, "ucsf_used": False}, indent=2,
            default=float) + "\n")
        print(f"{cid} {cfg['backbone']:20} {cfg['arm']:11} primary {summary['primary']:.3f} "
              f"(SD {summary['primary_sd_over_repeats']:.3f}) IDH-wt {summary['auroc_idh_wildtype']:.3f} "
              f"[{time.perf_counter() - t:.0f}s]", flush=True)


def age_sex_reference(rows):
    """Age + sex logistic baseline on the same folds (as scripts/mgmt_cv.py)."""
    y = np.array([r["mgmt"] for r in rows])
    cohort = np.array([r["cohort"] for r in rows])
    tables = {c: {r["patient_id"]: r for r in csv.DictReader(p.open(newline=""))} for c, p in ft.LABELS.items()}
    X = np.array([[to_float(tables[r["cohort"]][r["patient_id"]]["age"]), to_float(tables[r["cohort"]][r["patient_id"]]["sex"])]
                  for r in rows])
    ok = np.isfinite(X).all(1)
    z = np.full((REPEATS, len(y)), np.nan)
    for r, split in enumerate(outer_folds(y, cohort)):
        for tr, va in split:
            tr = tr[ok[tr]]
            m = fit_base_model(X[tr], y[tr], SEED)
            z[r, va] = base_logit(m, np.nan_to_num(X[va], nan=np.nanmedian(X[tr], axis=0)))
    return z


if __name__ == "__main__":
    sys.exit(main())
