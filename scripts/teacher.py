#!/usr/bin/env python3
"""Train a molecular LGG-vs-GBM "teacher" on UTSW-Glioma with patient-level CV.

    python scripts/teacher.py --method {4,5}
    python scripts/teacher.py --baseline logreg
    python scripts/teacher.py --report

Methods (shared MLP encoder, 128-d embedding):
  4 multi-task (GBM, IDH, 1p/19q, MGMT)   5 masked-AE pretrain -> multi-task

Adapted from the TCGA train_teacher.py. UTSW has no mutation or subtype tables,
so the inputs are age and sex only. IDH is not an input: UTSW's GBM label is
defined from IDH (historical-binary-v0.2), so an IDH-input teacher would only
learn that definition. MGMT is not an input: it was tested mostly in GBMs
(missing in 92% of LGG vs 39% of GBM), so any imputation or flag would encode
the label. IDH, 1p/19q and MGMT are supervision heads instead; missing labels
are masked out of the loss, so all 625 patients train the shared encoder.

The outer folds are exactly compare_arms.py's UTSW folds. Fold k's teacher is
fitted on folds != k only, so compare_arms can use it for the students' fold-k
soft targets and cascade without the teacher ever seeing a validation patient.
"""
import argparse
import copy
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_arms import FOLDS, auroc, bootstrap, make_folds  # noqa: E402

LABELS = ROOT / "data/manifests/labels_utsw.csv"
OUT = ROOT / "outputs/teachers"
METHOD_NAMES = {4: "multitask", 5: "mae_pretrain_multitask"}
INPUTS = ["age", "sex"]
HEADS = ["gbm", "idh", "codel", "mgmt"]
HEAD_WEIGHTS = [1.0, 0.5, 0.5, 0.5]  # main task first
MAX_MISSING = 0.5       # drop features missing in >50% of the training fold
MAX_MISS_GAP = 0.10     # drop features whose missingness differs by >10 pp between classes


# ----------------------------------------------------------------------------- data
def load_data(path=LABELS):
    """Return (meta, X): meta has patient_id and the head targets; X holds the inputs."""
    df = pd.read_csv(path)
    assert not df.patient_id.duplicated().any()
    meta = df[["patient_id"] + HEADS].copy()
    X = df[INPUTS].astype(float)
    return meta, X


class Preprocessor:
    """Feature selection, imputation, one-hot and scaling, fit on training rows only."""

    def fit(self, X, y):
        y = np.asarray(y)
        miss = X.isna()
        gap = (miss[y == 1].mean() - miss[y == 0].mean()).abs()
        self.dropped = {c: ("missing" if miss[c].mean() > MAX_MISSING else "miss_gap")
                        for c in X.columns if miss[c].mean() > MAX_MISSING or gap[c] > MAX_MISS_GAP}
        keep = [c for c in X.columns if c not in self.dropped]
        self.num = [c for c in keep if X[c].dtype != object]
        self.cat = [c for c in keep if X[c].dtype == object]
        self.med = X[self.num].median()
        self.levels = {c: sorted(X[c].dropna().unique()) for c in self.cat}
        self.mode = {c: X[c].mode().iloc[0] for c in self.cat}
        Z = self._raw(X)
        self.mu, self.sd = Z.mean(0), Z.std(0)
        self.const = self.sd < 1e-8
        for c, n in zip(self.names, self.const):
            if n:
                self.dropped[c] = "constant"
        return self

    def _raw(self, X):
        parts = [X[self.num].fillna(self.med).to_numpy(float)]
        self.names = list(self.num)
        for c in self.cat:
            v = X[c].fillna(self.mode[c])
            for lvl in self.levels[c]:
                parts.append((v == lvl).to_numpy(float)[:, None])
                self.names.append(f"{c}={lvl}")
        return np.hstack(parts)

    def transform(self, X):
        Z = (self._raw(X) - self.mu) / np.where(self.const, 1.0, self.sd)
        self.names = [n for n, k in zip(self.names, self.const) if not k]
        return Z[:, ~self.const].astype(np.float32)

    STATE = ("dropped", "num", "cat", "med", "levels", "mode", "mu", "sd", "const")

    def state(self):
        """Plain-data state, so saved teachers load from any script."""
        return {k: getattr(self, k) for k in self.STATE}

    @classmethod
    def from_state(cls, state):
        prep = cls()
        for k, v in state.items():
            setattr(prep, k, v)
        return prep


def inner_split(meta, rows, seed):
    """One stratified 1/6 inner-validation split of the training rows (GBM label, unknown as a stratum)."""
    strata = meta.gbm.iloc[rows].fillna(2).astype(int).to_numpy()
    _, va = next(StratifiedKFold(6, shuffle=True, random_state=seed).split(rows, strata))
    return np.setdiff1d(rows, rows[va]), rows[va]


# ----------------------------------------------------------------------------- models
class Encoder(nn.Module):
    def __init__(self, d_in, d_hid=256, d_emb=128, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hid), nn.LayerNorm(d_hid), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(d_hid, d_emb), nn.LayerNorm(d_emb), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class Net(nn.Module):
    def __init__(self, d_in, n_heads=0, decoder=False):
        super().__init__()
        self.enc = Encoder(d_in)
        self.heads = nn.Linear(128, n_heads) if n_heads else None
        self.dec = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, d_in)) if decoder else None


def masked_bce(logits, T, w):
    """BCE over heads, ignoring NaN targets; w weights each head."""
    m = ~torch.isnan(T)
    loss = F.binary_cross_entropy_with_logits(logits, torch.nan_to_num(T), reduction="none")
    per_head = (loss * m).sum(0) / m.sum(0).clamp(min=1)
    return (per_head * w).sum() / w.sum()


def mae_loss(net, x, mask_p=0.3):
    m = (torch.rand_like(x) < mask_p).float()
    rec = net.dec(net.enc(x * (1 - m)))
    return (((rec - x) ** 2) * m).sum() / m.sum().clamp(min=1)


def multitask_loss(net, x, T):
    return masked_bce(net.heads(net.enc(x)), T, torch.tensor(HEAD_WEIGHTS))


def fit(net, loss_fn, train_tensors, val_tensors, args, lr=1e-3):
    """Mini-batch training with early stopping on the inner-validation loss."""
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    n = len(train_tensors[0])
    best, best_state, wait, epochs = np.inf, copy.deepcopy(net.state_dict()), 0, 0
    for epochs in range(1, args.epochs + 1):
        net.train()
        order = torch.randperm(n)
        for start in range(0, n, args.batch_size):
            batch = order[start:start + args.batch_size]
            opt.zero_grad()
            loss_fn(net, *(t[batch] for t in train_tensors)).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = float(loss_fn(net, *val_tensors))
        if val < best - 1e-6:
            best, best_state, wait = val, copy.deepcopy(net.state_dict()), 0
        else:
            wait += 1
            if wait >= args.patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return {"best_val_loss": best, "epochs": epochs}


def train_one(method, meta, X, rows, args, seed):
    """Fit preprocessing and one teacher on `rows`; returns (preprocessor, net, history)."""
    torch.manual_seed(seed)
    tr, va = inner_split(meta, rows, seed)
    prep = Preprocessor().fit(X.iloc[tr], meta.gbm.iloc[tr].fillna(-1))
    x = {k: torch.tensor(prep.transform(X.iloc[r])) for k, r in (("tr", tr), ("va", va))}
    T = {k: torch.tensor(meta[HEADS].iloc[r].to_numpy(np.float32)) for k, r in (("tr", tr), ("va", va))}
    net = Net(x["tr"].shape[1], n_heads=len(HEADS), decoder=method == 5)
    history = {}
    if method == 5:
        history["pretrain"] = fit(net, mae_loss, (x["tr"],), (x["va"],), args)
    history["multitask"] = fit(net, multitask_loss, (x["tr"], T["tr"]), (x["va"], T["va"]), args)
    return prep, net, history


# ----------------------------------------------------------------------------- inference
class TrainedTeacher:
    """Fold and final teachers; logits(key, age, sex) -> {head: logits}, key = fold index or 'final'."""

    def __init__(self, bundle):
        self.bundle = bundle
        self.name = bundle["name"]
        self.heads = bundle["heads"]
        self.folds = bundle["folds"]

    def _load(self, key):
        prep_state, state = self.bundle["models"][key]
        prep = Preprocessor.from_state(prep_state)
        net = Net(int((~prep.const).sum()), n_heads=len(self.heads))
        net.load_state_dict({k: v for k, v in state.items() if not k.startswith("dec.")})
        return prep, net.eval()

    def logits(self, key, age, sex):
        prep, net = self._load(key)
        X = pd.DataFrame({"age": np.asarray(age, float), "sex": np.asarray(sex, float)})
        out = np.full((len(X), len(self.heads)), np.nan)
        ok = np.isfinite(X.to_numpy()).all(axis=1)
        if ok.any():
            with torch.no_grad():
                out[ok] = net.heads(net.enc(torch.tensor(prep.transform(X[ok])))).numpy()
        return {h: out[:, i] for i, h in enumerate(self.heads)}

    def embed(self, key, age, sex):
        """128-d teacher embedding."""
        prep, net = self._load(key)
        X = pd.DataFrame({"age": np.asarray(age, float), "sex": np.asarray(sex, float)})
        with torch.no_grad():
            return net.enc(torch.tensor(prep.transform(X))).numpy()


def load_teacher(name, root=OUT):
    with (Path(root) / name / "teacher.pkl").open("rb") as handle:
        return TrainedTeacher(pickle.load(handle))


# ----------------------------------------------------------------------------- runs
def run_method(method, args):
    torch.use_deterministic_algorithms(True)
    meta, X = load_data(args.labels)
    folds = make_folds(meta.idh.to_numpy(float), args.seed)
    name = f"utsw_m{method}"
    oof = np.full((len(meta), len(HEADS)), np.nan)
    models, histories = {}, {}
    for k in range(FOLDS):
        train, valid = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        prep, net, histories[k] = train_one(method, meta, X, train, args, args.seed + k)
        models[k] = (prep.state(), copy.deepcopy(net.state_dict()))
        with torch.no_grad():
            oof[valid] = net.heads(net.enc(torch.tensor(prep.transform(X.iloc[valid])))).numpy()
    prep, net, histories["final"] = train_one(method, meta, X, np.arange(len(meta)), args, args.seed + 100)
    models["final"] = (prep.state(), copy.deepcopy(net.state_dict()))
    save(name, method, meta, folds, oof, models, histories, args)


def run_logreg(args):
    """Per-head logistic regression on the same inputs and folds (reference for the MLP teachers)."""
    meta, X = load_data(args.labels)
    folds = make_folds(meta.idh.to_numpy(float), args.seed)
    oof = np.full((len(meta), len(HEADS)), np.nan)
    for k in range(FOLDS):
        train, valid = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        prep = Preprocessor().fit(X.iloc[train], meta.gbm.iloc[train].fillna(-1))
        Xtr, Xva = prep.transform(X.iloc[train]), prep.transform(X.iloc[valid])
        for h, head in enumerate(HEADS):
            y = meta[head].iloc[train].to_numpy()
            ok = ~np.isnan(y)
            oof[valid, h] = LogisticRegression(max_iter=1000).fit(Xtr[ok], y[ok]).decision_function(Xva)
    save("utsw_logreg", "logreg", meta, folds, oof, None, None, args)


def save(name, method, meta, folds, oof, models, histories, args):
    out = OUT / name
    out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"patient_id": meta.patient_id, "fold": folds})
    for h, head in enumerate(HEADS):
        frame[f"logit_{head}"] = oof[:, h]
    frame.to_csv(out / "oof.csv", index=False)
    rng = np.random.default_rng(args.seed)
    metrics = {}
    for h, head in enumerate(HEADS):
        y = meta[head].to_numpy(float)
        metrics[head] = {m: {"value": v, "ci": [lo, hi], "n": n, "n_pos": p}
                         for m, v, lo, hi, n, p in bootstrap(y, oof[:, h], rng) if m in ("auroc", "auprc", "ece")}
    summary = {"name": name, "method": method, "inputs": INPUTS, "heads": HEADS, "head_weights": HEAD_WEIGHTS,
               "seed": args.seed, "folds": FOLDS, "epochs_max": args.epochs, "patience": args.patience,
               "batch_size": args.batch_size, "oof_metrics": metrics, "histories": histories,
               "dropped_features": {k: m[0]["dropped"] for k, m in models.items()} if models else None,
               "labels": str(args.labels)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    if models is not None:
        bundle = {"name": name, "method": method, "heads": HEADS, "inputs": INPUTS, "models": models,
                  "folds": dict(zip(meta.patient_id, folds.tolist()))}
        with (out / "teacher.pkl").open("wb") as handle:
            pickle.dump(bundle, handle)
    print(name, {h: round(m["auroc"]["value"], 3) for h, m in metrics.items()})


def report():
    rows = []
    for path in sorted(OUT.glob("*/metrics.json")):
        s = json.loads(path.read_text())
        for head, m in s["oof_metrics"].items():
            a = m["auroc"]
            rows.append({"teacher": s["name"], "head": head, "auroc": a["value"], "ci_low": a["ci"][0],
                         "ci_high": a["ci"][1], "n": a["n"], "n_pos": a["n_pos"]})
    table = pd.DataFrame(rows)
    print(table.pivot(index="teacher", columns="head", values="auroc").round(3).to_string())
    table.to_csv(OUT / "report.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--method", type=int, choices=sorted(METHOD_NAMES))
    group.add_argument("--baseline", choices=["logreg"])
    group.add_argument("--report", action="store_true")
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.report:
        report()
    elif args.baseline:
        run_logreg(args)
    else:
        run_method(args.method, args)


if __name__ == "__main__":
    main()
