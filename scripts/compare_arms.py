#!/usr/bin/env python3
"""Compare three ways of predicting IDH, MGMT and LGG vs GBM from frozen MRI embeddings.

A  MRI alone: one logistic-regression probe per target, label loss only.
B  Distillation (arm "B:<teacher>"): the same probes, plus lambda * T^2 * KL to
   the teacher's soft logit for the matching head (T = 2). Inference uses MRI
   only. Heads the teacher does not output are not distilled.
C  Cascade (arm "C:<teacher>"): arm A's IDH and MGMT probabilities, plus age and
   sex, are fed to the frozen teacher. Teachers whose inputs are only age and
   sex (the UTSW teacher.py models) ignore the MRI predictions, so their C arm
   is the teacher alone and is written once, under encoder "none".

Teachers (--teachers):
  tcga_reduced  logistic regression on TCGA: IDH, MGMT, age, sex -> GBM.
  utsw_m4/m5    scripts/teacher.py multi-task MLPs trained on UTSW (age, sex ->
                GBM, IDH, 1p/19q, MGMT). Fold k's teacher was trained on the
                students' fold-k training patients only and supplies the fold-k
                soft targets and cascade, so no validation patient reaches a
                teacher that saw it.

Reference arms (age is a strong IDH/GBM predictor and MRI embeddings encode it):
AS  age + sex only (no MRI), same probe and protocol.
MA  MRI embedding + age + sex. MA - AS is what MRI adds beyond age and sex;
    encoders are ranked on it (ranking.csv / ranking.png).

Age strata (age_strata.csv/png): AUROC of every arm within age <50, >=50 and
40-55, with paired A-AS and MA-AS, so a model that only rediscovers age shows up
as no better than age+sex inside a stratum. --strata-only RUN_DIR recomputes
them for an existing run from its saved predictions.

Several encoders can be compared in one run (--encoders). AS does not depend
on the encoder, so its rows are written once, under encoder "none".

Reduced teacher: logistic regression trained on TCGA with only IDH, MGMT,
age and sex -> GBM. No missingness flags; it is applied only where all four
inputs are known.

Protocol: UTSW patient-level 5-fold CV stratified by IDH. Scalers, probes and
temperature scaling are fitted on training folds only. Probe C and the
distillation weight are chosen by validation-fold AUROC. Everything is then
refitted on all UTSW, frozen (saved), and UCSF-PDGM and UPenn-GBM are scored
once. Missing labels are masked out of every loss.
"""
import argparse
import csv
import hashlib
import json
import platform
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("idh", "mgmt", "gbm")
EXTERNAL = ("ucsf", "upenn")
C_GRID = (0.01, 0.1, 1.0, 10.0)
LAMBDA_GRID = (0.25, 0.5, 1.0)
DEFAULT_LAMBDA = 0.5
TEMPERATURE = 2.0
FOLDS = 5
BOOTSTRAPS = 1000
# Both external cohorts are part of BraTS 2021; BraTS-pretrained weights would leak.
BRATS_ENCODER_MARKERS = ("brat",)
DEFAULT_ENCODERS = ("utsw_resnet18_vicreg_epoch5", "resnet18_vicreg_untrained_seed42")
ALL_ENCODERS = ("utsw_resnet18_vicreg_epoch5", "resnet18_vicreg_untrained_seed42", "utsw_conv_autoencoder_epoch5",
                "neurovfm_pretrained_model_v1", "neurovfm_adapted_5epoch_model_v1")
TEACHERS_DEFAULT = ("tcga_reduced",)
# Age strata: does a model see more than patient age? 40-55 is where age is least informative for IDH.
AGE_STRATA = (("age<50", lambda a: a < 50), ("age>=50", lambda a: a >= 50),
              ("age40-55", lambda a: (a >= 40) & (a <= 55)))
MIN_PER_CLASS = 5  # a stratum is reported only with at least this many patients in each class
STRATA_SEED_OFFSET = 7  # strata bootstrap uses its own RNG so --strata-only reproduces a full run


# ----------------------------------------------------------------- utilities

def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def to_float(value):
    return float(value) if value not in ("", None) else np.nan


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def check_no_brats_leakage(encoders, cohorts):
    for encoder in encoders:
        if any(m in encoder.lower() for m in BRATS_ENCODER_MARKERS) and set(cohorts) & set(EXTERNAL):
            raise ValueError(f"{encoder} is BraTS-pretrained; UCSF-PDGM and UPenn-GBM are in BraTS 2021")


# ---------------------------------------------------------------------- data

def load_cohort(features_root, encoder, cohort, labels_path):
    """Embeddings joined to the label table by patient_id (embedding order)."""
    folder = Path(features_root) / encoder / cohort
    features = np.load(folder / "global_features.npy")
    with (folder / "samples.csv").open(newline="") as handle:
        ids = [row["patient_id"] for row in csv.DictReader(handle)]
    with Path(labels_path).open(newline="") as handle:
        labels = {row["patient_id"]: row for row in csv.DictReader(handle)}
    keep = [i for i, pid in enumerate(ids) if pid in labels]
    rows = [labels[ids[i]] for i in keep]
    data = {"ids": [ids[i] for i in keep], "X": features[keep].astype(np.float64)}
    for key in TARGETS + ("age", "sex"):
        data[key] = np.array([to_float(r[key]) for r in rows])
    data["files"] = {"features": sha256(folder / "global_features.npy"), "labels": sha256(labels_path)}
    return data


# ------------------------------------------------------------ reduced teacher

class ReducedTeacher:
    """Logistic regression on [idh, mgmt, age_z, sex] -> GBM, trained on TCGA."""

    def fit(self, tcga_path, seed):
        with Path(tcga_path).open(newline="") as handle:
            rows = [r for r in csv.DictReader(handle) if all(r[k] != "" for k in ("idh", "mgmt", "age", "sex", "gbm"))]
        age = np.array([float(r["age"]) for r in rows])
        self.age_mean, self.age_std = float(age.mean()), float(age.std())
        X = self.design(*(np.array([float(r[k]) for r in rows]) for k in ("idh", "mgmt", "age", "sex")))
        y = np.array([int(r["gbm"]) for r in rows])
        self.model = LogisticRegression(C=1.0, max_iter=1000, random_state=seed).fit(X, y)
        self.n_train, self.n_gbm = len(y), int(y.sum())
        return self

    def design(self, idh, mgmt, age, sex):
        return np.column_stack([idh, mgmt, (age - self.age_mean) / self.age_std, sex])

    def logit(self, idh, mgmt, age, sex):
        """GBM logit; NaN wherever an input is missing (no imputation)."""
        X = self.design(idh, mgmt, age, sex)
        out = np.full(len(X), np.nan)
        ok = np.isfinite(X).all(axis=1)
        if ok.any():
            out[ok] = self.model.decision_function(X[ok])
        return out

    # Common teacher interface: name, heads, soft(), cascade(), summary().
    name, heads = "tcga_reduced", ("gbm",)
    cascade_note = ""

    def soft(self, data, folds):
        """Soft GBM logits from true IDH/MGMT; TCGA-trained, so identical for every UTSW fold."""
        t = self.logit(data["idh"], data["mgmt"], data["age"], data["sex"])
        return {"gbm": {key: t for key in [*range(FOLDS), "final"]}}

    def cascade(self, data, probs, folds=None):
        return {"gbm": self.logit(probs["idh"], probs["mgmt"], data["age"], data["sex"])}

    def summary(self):
        return {"features": ["idh", "mgmt", "age_z", "sex"], "coef": self.model.coef_[0].tolist(),
                "intercept": float(self.model.intercept_[0]), "age_mean": self.age_mean,
                "age_std": self.age_std, "n_train": self.n_train, "n_gbm": self.n_gbm}


class UTSWTeacher:
    """A teacher.py model trained on UTSW (inputs age, sex). Fold k's teacher never saw fold-k patients,
    so it supplies the students' fold-k soft targets and the fold-k cascade; 'final' is used afterwards."""

    cascade_note = "no MRI input: teacher sees age and sex only"

    def __init__(self, name, root):
        import teacher  # local import; teacher.py imports this module
        self.trained = teacher.load_teacher(name, root)
        self.name = name
        self.heads = tuple(h for h in self.trained.heads if h in TARGETS)

    def _per_fold(self, data, folds):
        if any(self.trained.folds[p] != f for p, f in zip(data["ids"], folds)):
            raise ValueError(f"{self.name} folds differ from the student folds")
        return {key: self.trained.logits(key, data["age"], data["sex"]) for key in [*range(FOLDS), "final"]}

    def soft(self, data, folds):
        per_key = self._per_fold(data, folds)
        return {h: {key: per_key[key][h] for key in per_key} for h in self.heads}

    def cascade(self, data, probs, folds=None):
        if folds is None:
            out = self.trained.logits("final", data["age"], data["sex"])
            return {h: out[h] for h in self.heads}
        per_key = self._per_fold(data, folds)
        return {h: np.choose(folds, [per_key[k][h] for k in range(FOLDS)]) for h in self.heads}

    def summary(self):
        return {"name": self.name, "heads": list(self.trained.heads), "inputs": self.trained.bundle["inputs"],
                "method": self.trained.bundle["method"]}


def load_teachers(names, args):
    teachers = []
    for name in names:
        if name == "tcga_reduced":
            teachers.append(ReducedTeacher().fit(args.tcga, args.seed))
        else:
            teachers.append(UTSWTeacher(name, args.teacher_root))
    return teachers


# --------------------------------------------------------------------- probe

def masked_bce(z, y):
    mask = ~torch.isnan(y)
    if not mask.any():
        return z.sum() * 0.0
    return torch.nn.functional.binary_cross_entropy_with_logits(z[mask], y[mask])


def masked_kl(z, t, temperature):
    """T^2 * KL(sigmoid(t/T) || sigmoid(z/T)), averaged over rows with a teacher target."""
    mask = ~torch.isnan(t)
    if not mask.any():
        return z.sum() * 0.0
    p = torch.sigmoid(t[mask] / temperature)
    log_q = torch.nn.functional.logsigmoid(z[mask] / temperature)
    log_1q = torch.nn.functional.logsigmoid(-z[mask] / temperature)
    eps = 1e-12
    kl = p * (torch.log(p + eps) - log_q) + (1 - p) * (torch.log(1 - p + eps) - log_1q)
    return temperature ** 2 * kl.mean()


def probe_loss(w, b, X, y, C, t=None, lam=0.0, temperature=TEMPERATURE):
    """Masked label loss + lam * distillation + L2 scaled like sklearn (1 / (C * n_labeled))."""
    z = X @ w + b
    n_labeled = max(int((~torch.isnan(y)).sum()), 1)
    loss = masked_bce(z, y) + (w @ w) / (2.0 * C * n_labeled)
    if t is not None and lam > 0:
        loss = loss + lam * masked_kl(z, t, temperature)
    return loss


def fit_linear(X, y, C, t=None, lam=0.0):
    X, y = torch.as_tensor(X), torch.as_tensor(y)
    t = None if t is None else torch.as_tensor(t)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], lr=1.0, max_iter=500, tolerance_grad=1e-9,
                                  tolerance_change=1e-12, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = probe_loss(w, b, X, y, C, t, lam)
        loss.backward()
        return loss

    optimizer.step(closure)
    return w.detach().numpy(), float(b.detach())


def fit_temperature(z, y):
    """Scalar tau minimising masked BCE of z / tau."""
    z, y = torch.as_tensor(z), torch.as_tensor(y)
    log_tau = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_tau], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = masked_bce(z / torch.exp(log_tau), y)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_tau.detach()))


class Probe:
    """Standardise -> linear head -> temperature. Fitted on training rows only."""

    def __init__(self, C, lam=0.0):
        self.C, self.lam = C, lam

    def fit(self, X, y, t=None, seed=0):
        self.mean, self.std = X.mean(axis=0), X.std(axis=0) + 1e-8
        Xs = (X - self.mean) / self.std
        # Temperature from an inner 20% holdout of the labelled training rows.
        rng = np.random.default_rng(seed)
        labelled = np.flatnonzero(~np.isnan(y))
        holdout = []
        for cls in (0, 1):
            members = labelled[y[labelled] == cls]
            holdout.extend(rng.choice(members, size=max(1, len(members) // 5), replace=False) if len(members) > 1 else [])
        inner = np.setdiff1d(np.arange(len(y)), holdout)
        w, b = fit_linear(Xs[inner], y[inner], self.C, None if t is None else t[inner], self.lam)
        self.tau = fit_temperature(Xs[holdout] @ w + b, y[holdout]) if len(holdout) >= 2 else 1.0
        self.w, self.b = fit_linear(Xs, y, self.C, t, self.lam)
        return self

    def logit(self, X):
        return (((X - self.mean) / self.std) @ self.w + self.b) / self.tau

    def state(self):
        return {"C": self.C, "lam": self.lam, "tau": self.tau, "b": self.b}


# ------------------------------------------------------------------ protocol

def make_folds(idh, seed):
    strata = np.where(np.isnan(idh), 2, idh).astype(int)  # unknown IDH is its own stratum
    folds = np.zeros(len(idh), dtype=int)
    splitter = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=seed)
    for k, (_, valid) in enumerate(splitter.split(np.zeros(len(idh)), strata)):
        folds[valid] = k
    return folds


def out_of_fold(X, y, folds, C, lam, t, seed):
    """t: None, or soft targets keyed by fold (t[k] is used to train fold k)."""
    oof = np.full(len(y), np.nan)
    for k in range(FOLDS):
        train, valid = folds != k, folds == k
        probe = Probe(C, lam).fit(X[train], y[train], None if t is None else t[k][train], seed + k)
        oof[valid] = probe.logit(X[valid])
    return oof


def auroc(y, z):
    ok = ~np.isnan(y) & np.isfinite(z)
    if ok.sum() < 2 or len(np.unique(y[ok])) < 2:
        return np.nan
    return roc_auc_score(y[ok], z[ok])


def select(X, y, folds, t, lambdas, seed, c_grid=C_GRID):
    """Pick (C, lambda) by validation-fold AUROC; ties keep the first (default-first order)."""
    best = None
    for lam in lambdas:
        for C in c_grid:
            oof = out_of_fold(X, y, folds, C, lam, t, seed)
            score = auroc(y, oof)
            if best is None or score > best[0] + 1e-12:
                best = (score, C, lam, oof)
    return {"C": best[1], "lam": best[2], "cv_auroc": best[0]}, best[3]


# ------------------------------------------------------------------- metrics

def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return sum(abs(y[index == b].mean() - p[index == b].mean()) * (index == b).mean()
               for b in range(bins) if (index == b).any())


def metric_values(y, z):
    p = sigmoid(z)
    both = len(np.unique(y)) == 2
    values = {
        "auroc": roc_auc_score(y, z) if both else np.nan,
        "auprc": average_precision_score(y, p) if both else np.nan,
        "balanced_accuracy": balanced_accuracy_score(y, p >= 0.5) if both else np.nan,
        "ece": ece(y, p),
    }
    if (y == 1).any():
        values["recall_positive"] = float(((p >= 0.5) & (y == 1)).sum() / (y == 1).sum())
    return values


def bootstrap(y, z, rng):
    ok = ~np.isnan(y) & np.isfinite(z)
    y, z = y[ok], z[ok]
    point = metric_values(y, z)
    draws = {k: [] for k in point}
    for _ in range(BOOTSTRAPS):
        i = rng.integers(0, len(y), len(y))
        for k, v in metric_values(y[i], z[i]).items():
            if k in draws and np.isfinite(v):
                draws[k].append(v)
    return [(k, v, *(np.percentile(draws[k], [2.5, 97.5]) if draws[k] else (np.nan, np.nan)),
             len(y), int(y.sum())) for k, v in point.items()]


def paired_delta(y, z_ref, z_new, rng):
    """Paired patient-level bootstrap of AUROC(new) - AUROC(ref) on shared patients."""
    ok = ~np.isnan(y) & np.isfinite(z_ref) & np.isfinite(z_new)
    y, a, b = y[ok], z_ref[ok], z_new[ok]
    if len(np.unique(y)) < 2:
        return None
    point = roc_auc_score(y, b) - roc_auc_score(y, a)
    deltas = []
    for _ in range(BOOTSTRAPS):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            deltas.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    deltas = np.array(deltas)
    p_value = min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    return point, *np.percentile(deltas, [2.5, 97.5]), len(y), int(y.sum()), p_value



# ------------------------------------------------------------------- one run

def arm_features(arm, data):
    """Inputs of each probe arm: MRI (A, B:*), age+sex (AS) or both (MA)."""
    clinical = np.column_stack([data["age"], data["sex"]])
    if not np.isfinite(clinical).all():
        raise ValueError("Age/sex missing; AS and MA arms need complete age and sex")
    if arm == "AS":
        return clinical
    if arm == "MA":
        return np.hstack([data["X"], clinical])
    return data["X"]  # A and every B:<teacher>


def result_row(encoder, arm, cohort, target, metric, value, low, high, n, n_pos, p_value="", note=""):
    return {"encoder": encoder, "arm": arm, "cohort": cohort, "target": target, "metric": metric, "value": value,
            "ci_low": low, "ci_high": high, "n": n, "n_pos": n_pos, "p_value": p_value, "note": note}


def run_encoder(encoder, args, teachers, rng, emit_baseline):
    cohorts = {"utsw": load_cohort(args.features_root, encoder, "utsw", args.labels_utsw)}
    if not args.skip_external:
        cohorts["ucsf"] = load_cohort(args.features_root, encoder, "ucsf", args.labels_ucsf)
        cohorts["upenn"] = load_cohort(args.features_root, encoder, "upenn", args.labels_upenn)
    utsw = cohorts["utsw"]
    folds = make_folds(utsw["idh"], args.seed)
    lambdas = [DEFAULT_LAMBDA] + [l for l in LAMBDA_GRID if l != DEFAULT_LAMBDA]

    # 1. Model selection on UTSW validation folds only.
    chosen, utsw_logits, soft, notes = {}, {}, {}, {}
    for arm in ("A", "AS", "MA"):
        for target in TARGETS:
            chosen[(arm, target)], utsw_logits[(arm, target)] = select(
                arm_features(arm, utsw), utsw[target], folds, None, [0.0], args.seed)
    probs = {t: sigmoid(utsw_logits[("A", t)]) for t in ("idh", "mgmt")}
    comparisons = [("MA", "AS", target) for target in TARGETS]
    for teacher in teachers:
        b, c = f"B:{teacher.name}", f"C:{teacher.name}"
        teacher_soft = teacher.soft(utsw, folds)
        for target in teacher.heads:
            soft[(b, target)] = teacher_soft[target]
            # Probe C is taken from arm A; the distillation weight is tuned on the validation folds.
            chosen[(b, target)], utsw_logits[(b, target)] = select(
                utsw["X"], utsw[target], folds, teacher_soft[target], lambdas, args.seed, [chosen[("A", target)]["C"]])
            comparisons += [(b, "A", target), (c, "A", target), (c, "AS", target)]
            notes[(c, target)] = teacher.cascade_note
        for target, z in teacher.cascade(utsw, probs, folds).items():
            utsw_logits[(c, target)] = z

    # 2. Refit on all UTSW and freeze before any external patient is scored.
    frozen = {}
    for (arm, target), params in chosen.items():
        t = soft[(arm, target)]["final"] if (arm, target) in soft else None
        frozen[(arm, target)] = Probe(params["C"], params["lam"]).fit(arm_features(arm, utsw), utsw[target], t, args.seed)
    frozen_state = {f"{arm}_{target}": {**probe.state(), "cv_auroc_utsw": chosen[(arm, target)]["cv_auroc"]}
                    for (arm, target), probe in frozen.items()}
    np.savez(args.out / f"frozen_{encoder}.npz", **{f"{arm}_{target}_{k}": v for (arm, target), probe in frozen.items()
                                                    for k, v in (("w", probe.w), ("mean", probe.mean), ("std", probe.std))})

    # 3. Score every external cohort once with the frozen probes and final teachers.
    logits = {"utsw": utsw_logits}
    for name, data in cohorts.items():
        if name == "utsw":
            continue
        out = {(arm, target): probe.logit(arm_features(arm, data)) for (arm, target), probe in frozen.items()}
        external_probs = {t: sigmoid(out[("A", t)]) for t in ("idh", "mgmt")}
        for teacher in teachers:
            for target, z in teacher.cascade(data, external_probs).items():
                out[(f"C:{teacher.name}", target)] = z
        logits[name] = out

    # 4. Metrics with patient-level bootstrap CIs, and paired comparisons.
    rows, predictions = [], []
    for name, out in logits.items():
        data = cohorts[name]
        cohort_label = "utsw_cv" if name == "utsw" else name
        for (arm, target), z in out.items():
            if arm == "AS" and not emit_baseline:
                continue  # encoder-independent; written once
            if arm.startswith("C:") and not emit_baseline and notes.get((arm, target)):
                continue  # MRI-free cascade is also encoder-independent
            label = "none" if arm == "AS" or (arm.startswith("C:") and notes.get((arm, target))) else encoder
            for metric, value, low, high, n, n_pos in bootstrap(data[target], z, rng):
                rows.append(result_row(label, arm, cohort_label, target, metric, value, low, high, n, n_pos,
                                       note=notes.get((arm, target), "")))
            predictions += [{"encoder": label, "cohort": cohort_label, "patient_id": pid, "arm": arm, "target": target,
                             "logit": value} for pid, value in zip(data["ids"], z)]
        for new, ref, target in comparisons:
            result = paired_delta(data[target], out[(ref, target)], out[(new, target)], rng)
            if result:
                delta, low, high, n, n_pos, p_value = result
                rows.append(result_row(encoder, f"{new}-{ref}", cohort_label, target, "delta_auroc", delta, low, high,
                                       n, n_pos, p_value, "paired patient-level bootstrap"))
    config = {"chosen": {f"{a}_{t}": v for (a, t), v in chosen.items()}, "frozen": frozen_state,
              "embedding_dim": int(utsw["X"].shape[1]),
              "n_patients": {k: len(v["ids"]) for k, v in cohorts.items()},
              "input_sha256": {k: v["files"] for k, v in cohorts.items()},
              "utsw_soft_targets": {f"{a}_{t}": int(np.isfinite(s["final"]).sum()) for (a, t), s in soft.items()}}
    return rows, predictions, folds, utsw["ids"], config


def distillation_table(rows):
    """Per cohort/target/teacher/encoder: A vs B:<teacher>, and C:<teacher> vs AS."""
    def find(encoder, arm, cohort, target, metric):
        match = [r for r in rows if (r["encoder"], r["arm"], r["cohort"], r["target"], r["metric"]) ==
                 (encoder, arm, cohort, target, metric)]
        return match[0] if match else {}

    out = []
    for r in rows:
        if r["metric"] != "delta_auroc" or not r["arm"].startswith("B:") or not r["arm"].endswith("-A"):
            continue
        teacher = r["arm"][2:-2]
        e, cohort, target = r["encoder"], r["cohort"], r["target"]
        c_vs_as = find(e, f"C:{teacher}-AS", cohort, target, "delta_auroc")
        c_auc = find(e, f"C:{teacher}", cohort, target, "auroc") or find("none", f"C:{teacher}", cohort, target, "auroc")
        out.append({"cohort": cohort, "target": target, "teacher": teacher, "encoder": e,
                    "auroc_A": find(e, "A", cohort, target, "auroc").get("value", np.nan),
                    "auroc_B": find(e, f"B:{teacher}", cohort, target, "auroc").get("value", np.nan),
                    "delta_B_minus_A": r["value"], "B_ci_low": r["ci_low"], "B_ci_high": r["ci_high"], "B_p": r["p_value"],
                    "auroc_C": c_auc.get("value", np.nan), "delta_C_minus_AS": c_vs_as.get("value", np.nan),
                    "C_ci_low": c_vs_as.get("ci_low", np.nan), "C_ci_high": c_vs_as.get("ci_high", np.nan),
                    "auroc_AS": find("none", "AS", cohort, target, "auroc").get("value", np.nan)})
    return out


# ------------------------------------------------------------ ranking/plots

def ranking(rows):
    """Encoders ranked per cohort and target by MA - AS (what MRI adds beyond age and sex)."""
    def value(encoder, arm, cohort, target, metric="auroc"):
        match = [r for r in rows if (r["encoder"], r["arm"], r["cohort"], r["target"], r["metric"]) ==
                 (encoder, arm, cohort, target, metric)]
        return match[0] if match else None

    out = []
    deltas = [r for r in rows if r["arm"] == "MA-AS"]
    for cohort, target in sorted({(r["cohort"], r["target"]) for r in deltas}):
        group = sorted([r for r in deltas if (r["cohort"], r["target"]) == (cohort, target)], key=lambda r: -r["value"])
        baseline = value("none", "AS", cohort, target)
        for rank, r in enumerate(group, 1):
            a, ma = value(r["encoder"], "A", cohort, target), value(r["encoder"], "MA", cohort, target)
            out.append({"cohort": cohort, "target": target, "rank": rank, "encoder": r["encoder"],
                        "delta_auroc_MA_minus_AS": r["value"], "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                        "p_value": r["p_value"], "auroc_A_mri_only": a["value"] if a else np.nan,
                        "auroc_MA": ma["value"] if ma else np.nan, "auroc_AS": baseline["value"] if baseline else np.nan})
    return out


def plot(rows, path):
    """AUROC per encoder and arm; panels = cohort x target; AS shown as a band."""
    auc = [r for r in rows if r["metric"] == "auroc" and np.isfinite(r["value"])]
    cohorts = sorted({r["cohort"] for r in auc}, key=lambda c: (c != "utsw_cv", c))
    encoders = sorted({r["encoder"] for r in auc if r["encoder"] != "none"})
    # Bars: arms that depend on the encoder. Lines: encoder-free arms (AS band, MRI-free teacher cascades).
    arms = sorted({r["arm"] for r in auc if r["encoder"] != "none"},
                  key=lambda a: (a not in ("A", "MA"), a.startswith("C:"), a))
    references = sorted({r["arm"] for r in auc if r["encoder"] == "none" and r["arm"] != "AS"})
    fig, axes = plt.subplots(len(cohorts), len(TARGETS), figsize=(4.2 * len(TARGETS), 3.2 * len(cohorts)),
                             squeeze=False, sharey=True)
    width = 0.8 / len(arms)
    for i, cohort in enumerate(cohorts):
        for j, target in enumerate(TARGETS):
            ax = axes[i, j]
            base = [r for r in auc if (r["encoder"], r["arm"], r["cohort"], r["target"]) == ("none", "AS", cohort, target)]
            if base:
                ax.axhspan(base[0]["ci_low"], base[0]["ci_high"], color="grey", alpha=0.2, label="AS (age+sex) 95% CI")
                ax.axhline(base[0]["value"], color="grey", linewidth=1.0)
            for k, arm in enumerate(references):
                line = [r for r in auc if (r["encoder"], r["arm"], r["cohort"], r["target"]) == ("none", arm, cohort, target)]
                if line:
                    ax.axhline(line[0]["value"], color=f"C{len(arms) + k}", linestyle="--", linewidth=1.0,
                               label=f"{arm} (no MRI)")
            for k, arm in enumerate(arms):
                for e, encoder in enumerate(encoders):
                    match = [r for r in auc if (r["encoder"], r["arm"], r["cohort"], r["target"]) == (encoder, arm, cohort, target)]
                    if not match:
                        continue
                    r = match[0]
                    x = e - 0.4 + width * (k + 0.5)
                    ax.bar(x, r["value"], width, color=f"C{k}", label=arm if e == 0 else None)
                    ax.errorbar(x, r["value"], yerr=[[r["value"] - r["ci_low"]], [r["ci_high"] - r["value"]]],
                                color="black", capsize=1.5, linewidth=0.7)
            ax.axhline(0.5, color="black", linestyle=":", linewidth=0.7)
            ax.set_title(f"{cohort} | {target.upper()}", fontsize=9)
            ax.set_xticks(range(len(encoders)))
            ax.set_xticklabels([e.replace("_", "\n", 2) for e in encoders], fontsize=6)
            ax.set_ylim(0.3, 1.0)
            if j == 0:
                ax.set_ylabel("AUROC (95% CI)")
    unique = {}
    for ax in axes.flat:
        unique.update({label: handle for handle, label in zip(*ax.get_legend_handles_labels())})
    fig.legend(unique.values(), unique.keys(), loc="upper center", ncol=min(len(unique), 6), fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_ranking(ranked, path):
    """Delta AUROC (MA - AS) per encoder with CI; panels = cohort x target."""
    groups = sorted({(r["cohort"], r["target"]) for r in ranked}, key=lambda g: (g[0] != "utsw_cv", g))
    fig, axes = plt.subplots(1, len(groups), figsize=(3.6 * len(groups), 3.4), squeeze=False)
    for ax, (cohort, target) in zip(axes[0], groups):
        group = sorted([r for r in ranked if (r["cohort"], r["target"]) == (cohort, target)], key=lambda r: r["rank"])
        y = np.arange(len(group))[::-1]
        values = np.array([r["delta_auroc_MA_minus_AS"] for r in group])
        low = values - np.array([r["ci_low"] for r in group])
        high = np.array([r["ci_high"] for r in group]) - values
        ax.barh(y, values, xerr=[low, high], color=["C3" if r["ci_low"] > 0 else "C7" for r in group], capsize=2)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([r["encoder"] for r in group], fontsize=6)
        ax.set_title(f"{cohort} | {target.upper()}", fontsize=9)
        ax.set_xlabel("ΔAUROC, MRI+age+sex vs age+sex", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------- main

# --------------------------------------------------------------- age strata

def bootstrap_auroc(y, z, rng):
    point = roc_auc_score(y, z)
    draws = []
    for _ in range(BOOTSTRAPS):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            draws.append(roc_auc_score(y[i], z[i]))
    return point, *np.percentile(draws, [2.5, 97.5])


def age_strata(predictions, labels, rng):
    """AUROC of every arm within age strata, plus paired A-AS and MA-AS (does MRI beat age+sex there?).

    predictions: rows with encoder, cohort, patient_id, arm, target, logit.
    labels: {cohort label: {patient_id: label-table row}}.
    """
    logits = {}
    for p in predictions:
        value = float(p["logit"])
        if np.isfinite(value):  # patients without a prediction drop out of every series (shared patient set)
            logits.setdefault((p["cohort"], p["target"], p["encoder"], p["arm"]), {})[p["patient_id"]] = value
    rows = []
    for cohort, target in sorted({(c, t) for c, t, _, _ in logits}):
        table = labels[cohort]
        series = {(e, a): z for (c, t, e, a), z in logits.items() if (c, t) == (cohort, target)}
        ids = sorted(set.intersection(*(set(z) for z in series.values())))
        age = np.array([to_float(table[i]["age"]) for i in ids])
        y = np.array([to_float(table[i][target]) for i in ids])
        for stratum, member in AGE_STRATA:
            keep = member(age) & ~np.isnan(y)
            n_pos, n = int(y[keep].sum()), int(keep.sum())
            base = {"cohort": cohort, "target": target, "stratum": stratum, "n": n, "n_pos": n_pos, "p_value": ""}
            if min(n_pos, n - n_pos) < MIN_PER_CLASS:
                rows.append({**base, "encoder": "", "arm": "", "metric": "auroc", "value": np.nan, "ci_low": np.nan,
                             "ci_high": np.nan, "note": f"skipped: fewer than {MIN_PER_CLASS} patients in a class"})
                continue
            z_of = {key: np.array([z[i] for i in ids])[keep] for key, z in series.items()}
            for (encoder, arm), z in sorted(z_of.items()):
                value, low, high = bootstrap_auroc(y[keep], z, rng)
                rows.append({**base, "encoder": encoder, "arm": arm, "metric": "auroc", "value": value,
                             "ci_low": low, "ci_high": high, "note": ""})
            reference = z_of.get(("none", "AS"))
            for (encoder, arm), z in sorted(z_of.items()):
                if reference is None or arm not in ("A", "MA", "ST"):
                    continue
                delta, low, high, _, _, p_value = paired_delta(y[keep], reference, z, rng)
                rows.append({**base, "encoder": encoder, "arm": f"{arm}-AS", "metric": "delta_auroc", "value": delta,
                             "ci_low": low, "ci_high": high, "p_value": p_value, "note": "paired patient-level bootstrap"})
    return rows


def plot_age_strata(rows, path):
    """Arm A per encoder vs age+sex (AS), within each age stratum; panels = cohort x target."""
    auc = [r for r in rows if r["metric"] == "auroc" and r["arm"] in ("A", "AS") and np.isfinite(r["value"])]
    if not auc:
        return
    cohorts = sorted({r["cohort"] for r in auc}, key=lambda c: (c != "utsw_cv", c))
    series = [("none", "AS")] + sorted({(r["encoder"], "A") for r in auc if r["arm"] == "A"})
    strata = [s for s, _ in AGE_STRATA]
    width = 0.8 / len(series)
    fig, axes = plt.subplots(len(cohorts), len(TARGETS), figsize=(4.4 * len(TARGETS), 3.3 * len(cohorts)),
                             squeeze=False, sharey=True)
    for i, cohort in enumerate(cohorts):
        for j, target in enumerate(TARGETS):
            ax = axes[i, j]
            for k, (encoder, arm) in enumerate(series):
                for s, stratum in enumerate(strata):
                    match = [r for r in auc if (r["cohort"], r["target"], r["stratum"], r["encoder"], r["arm"]) ==
                             (cohort, target, stratum, encoder, arm)]
                    if not match:
                        continue
                    r = match[0]
                    x = s - 0.4 + width * (k + 0.5)
                    label = ("AS (age+sex)" if arm == "AS" else encoder) if s == 0 else None
                    ax.bar(x, r["value"], width, color="grey" if arm == "AS" else f"C{k - 1}", label=label)
                    ax.errorbar(x, r["value"], yerr=[[r["value"] - r["ci_low"]], [r["ci_high"] - r["value"]]],
                                color="black", capsize=1.5, linewidth=0.7)
            ax.axhline(0.5, color="black", linestyle=":", linewidth=0.7)
            ax.set_title(f"{cohort} | {target.upper()}", fontsize=9)
            ax.set_xticks(range(len(strata)))
            counts = {r["stratum"]: f"n={r['n']}, pos={r['n_pos']}" for r in rows
                      if (r["cohort"], r["target"]) == (cohort, target)}
            ax.set_xticklabels([f"{s}\n{counts.get(s, '')}" for s in strata], fontsize=7)
            ax.set_ylim(0.2, 1.0)
            if j == 0:
                ax.set_ylabel("AUROC (95% CI)")
    unique = {}
    for ax in axes.flat:
        unique.update({label: handle for handle, label in zip(*ax.get_legend_handles_labels())})
    fig.legend(unique.values(), unique.keys(), loc="upper center", ncol=min(len(unique), 6), fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_age_strata(predictions, args, out):
    """age_strata.csv / age_strata.png from per-patient predictions and the label tables."""
    labels = {}
    for cohort, path in (("utsw_cv", args.labels_utsw), ("ucsf", args.labels_ucsf), ("upenn", args.labels_upenn)):
        if any(p["cohort"] == cohort for p in predictions):
            with Path(path).open(newline="") as handle:
                labels[cohort] = {r["patient_id"]: r for r in csv.DictReader(handle)}
    rows = age_strata(predictions, labels, np.random.default_rng(args.seed + STRATA_SEED_OFFSET))
    write_csv(out / "age_strata.csv", rows, ["cohort", "target", "stratum", "encoder", "arm", "metric", "value",
                                            "ci_low", "ci_high", "n", "n_pos", "p_value", "note"])
    plot_age_strata(rows, out / "age_strata.png")
    return rows


def print_age_strata(rows):
    for r in rows:
        if r["metric"] == "delta_auroc" and r["arm"] == "A-AS":
            print(f"{r['cohort']:8} {r['target']:5} {r['stratum']:9} {r['encoder']:34} A-AS {r['value']:+.3f} "
                  f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] n={r['n']} pos={r['n_pos']}")
        elif r["note"].startswith("skipped"):
            print(f"{r['cohort']:8} {r['target']:5} {r['stratum']:9} skipped (n={r['n']}, pos={r['n_pos']})")


def write_csv(path, rows, fields):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoders", nargs="+", default=list(DEFAULT_ENCODERS),
                        help="Frozen encoders to compare; 'all' = the five non-BraT handoff encoders")
    parser.add_argument("--features-root", type=Path, default=ROOT / "outputs/features/compare_arms")
    parser.add_argument("--labels-utsw", type=Path, default=ROOT / "data/manifests/labels_utsw.csv")
    parser.add_argument("--labels-ucsf", type=Path, default=ROOT / "data/manifests/labels_ucsf.csv")
    parser.add_argument("--labels-upenn", type=Path, default=ROOT / "data/manifests/labels_upenn.csv")
    parser.add_argument("--tcga", type=Path, default=ROOT / "data/metadata/tcga_reduced_teacher.csv")
    parser.add_argument("--teachers", nargs="+", default=list(TEACHERS_DEFAULT),
                        help="tcga_reduced and/or teacher.py models under --teacher-root (e.g. utsw_m4 utsw_m5)")
    parser.add_argument("--teacher-root", type=Path, default=ROOT / "outputs/teachers")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/compare_arms/run_v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-external", action="store_true",
                        help="UTSW cross-validation only; keeps the one-time external test unused")
    parser.add_argument("--strata-only", type=Path, metavar="RUN_DIR",
                        help="Only (re)write age_strata.csv/png for an existing run from its predictions.csv; no refitting")
    args = parser.parse_args()

    if args.strata_only:
        with (args.strata_only / "predictions.csv").open(newline="") as handle:
            rows = write_age_strata(list(csv.DictReader(handle)), args, args.strata_only)
        print_age_strata(rows)
        return

    encoders = list(ALL_ENCODERS) if args.encoders == ["all"] else args.encoders
    check_no_brats_leakage(encoders, ["utsw"] if args.skip_external else ["utsw", *EXTERNAL])
    if (args.out / "results.csv").exists():
        raise SystemExit(f"{args.out} already has results; the external test runs once. Use a new --out.")
    args.out.mkdir(parents=True, exist_ok=True)
    set_seeds(args.seed)
    rng = np.random.default_rng(args.seed)

    teachers = load_teachers(args.teachers, args)
    rows, predictions, runs = [], [], {}
    for index, encoder in enumerate(encoders):
        enc_rows, enc_predictions, folds, ids, runs[encoder] = run_encoder(encoder, args, teachers, rng, emit_baseline=index == 0)
        rows += enc_rows
        predictions += enc_predictions
        if index == 0:
            write_csv(args.out / "folds.csv", [{"patient_id": p, "fold": f} for p, f in zip(ids, folds)], ["patient_id", "fold"])
        elif list(ids) != runs[encoders[0]]["utsw_ids"]:
            raise ValueError(f"{encoder} UTSW patients differ from {encoders[0]}; folds would not be shared")
        runs[encoder]["utsw_ids"] = list(ids)

    ranked = ranking(rows)
    distilled = distillation_table(rows)
    write_csv(args.out / "results.csv", rows, ["encoder", "arm", "cohort", "target", "metric", "value", "ci_low",
                                               "ci_high", "n", "n_pos", "p_value", "note"])
    write_csv(args.out / "ranking.csv", ranked, list(ranked[0]) if ranked else ["cohort"])
    write_csv(args.out / "distillation.csv", distilled, list(distilled[0]) if distilled else ["cohort"])
    write_csv(args.out / "predictions.csv", predictions, ["encoder", "cohort", "patient_id", "arm", "target", "logit"])
    plot(rows, args.out / "results.png")
    plot_ranking(ranked, args.out / "ranking.png")
    strata_rows = write_age_strata(predictions, args, args.out)
    for run in runs.values():
        run.pop("utsw_ids")
    config = {
        "args": {k: str(v) for k, v in vars(args).items()}, "encoders": encoders, "seed": args.seed,
        "seeds_set": ["random", "numpy", "torch", "torch.use_deterministic_algorithms", "numpy.default_rng (bootstrap)"],
        "grids": {"C": C_GRID, "lambda": LAMBDA_GRID, "default_lambda": DEFAULT_LAMBDA},
        "temperature_distillation": TEMPERATURE, "folds": FOLDS, "bootstraps": BOOTSTRAPS,
        "selection": "validation-fold AUROC on UTSW; reported utsw_cv metrics use the selected setting (selection-optimistic)",
        "comparisons": "MA-AS for every target; B:<t>-A, C:<t>-A, C:<t>-AS for each teacher head",
        "b_selection": "probe C fixed to arm A's choice for that target; distillation weight tuned on validation folds",
        "age_strata": {"strata": [name for name, _ in AGE_STRATA], "min_per_class": MIN_PER_CLASS,
                       "bootstrap_seed": args.seed + STRATA_SEED_OFFSET},
        "teachers": {t.name: {**t.summary(), **({"tcga_sha256": sha256(args.tcga)} if t.name == "tcga_reduced" else {})}
                     for t in teachers},
        "external_scored": not args.skip_external, "runs": runs,
        "code_sha256": sha256(__file__),
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                     "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__},
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2, default=float) + "\n")
    for r in ranked:
        print(f"{r['cohort']:8} {r['target']:5} #{r['rank']} {r['encoder']:34} "
              f"MA-AS {r['delta_auroc_MA_minus_AS']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  "
              f"A {r['auroc_A_mri_only']:.3f}  MA {r['auroc_MA']:.3f}  AS {r['auroc_AS']:.3f}")
    for r in distilled:
        print(f"{r['cohort']:8} {r['target']:5} {r['teacher']:13} {r['encoder']:34} A {r['auroc_A']:.3f}  "
              f"B {r['auroc_B']:.3f} (B-A {r['delta_B_minus_A']:+.3f} [{r['B_ci_low']:+.3f}, {r['B_ci_high']:+.3f}])  "
              f"C {r['auroc_C']:.3f} (C-AS {r['delta_C_minus_AS']:+.3f})")
    print_age_strata(strata_rows)


if __name__ == "__main__":
    main()
