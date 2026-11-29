#!/usr/bin/env python3
"""Fold-specific TMO-Net teacher targets for MRI distillation (tmonet_mri_distillation_plan.md section 3).

    python scripts/export_tmonet_targets.py --embed --gex G.parquet --methy M.parquet   # once: E.csv from the encoder
    python scripts/export_tmonet_targets.py --embed --neutralise exp_MGMT --gex G.parquet --methy M.parquet
    python scripts/export_tmonet_targets.py --teacher tmonet_pooled_embedding --embeddings E.csv
    python scripts/export_tmonet_targets.py --teacher tmonet_partial_pooled_alldata --gex G.parquet --methy M.parquet
    python scripts/export_tmonet_targets.py --plumbing-random        # random targets, tests only

G / M: DataFrames indexed by TCGA patient, columns as in genetics/TMO-NET/encoder/features.json, in
TMO-Net Zenodo units (genetics/TMO-NET/README.md). --embed runs the frozen encoder of the package
(genetics/TMO-NET/code/tmonet_model.py, label-free) and writes E.csv (patient_id, emb_0..emb_255).
Teacher labels: MGMT.promoter.status of genetics/TMO-NET/tcga_metadata/clinical_markers.csv (1 =
methylated, as in the package); scheme from tcga_metadata/cohort.csv; M3 markers from
tcga_metadata/clinical_encoded.csv.

For every split key (repeat r, outer fold k, inner fold i; i = -1 is the whole outer training
fold) the teacher probe (a clone of the package's StandardScaler + LogisticRegressionCV
pipeline) is refitted on TCGA molecular patients with known MGMT in the teacher's scheme,
excluding every MRI patient held out at that key (outer fold k, plus inner fold i). Targets are
written only for paired MRI patients in that key's training set; held-out patients' teacher
predictions are stored separately (heldout_p__*) for teacher evaluation and are never read by
scripts/train_mri_distillation.py. TCGA-LGG patients of the MRI development test split are never in the
teacher pool. --neutralise sets the named gex inputs to their mean over all samples before encoding
(teacher_embeddings_no_<name>.csv; the sensitivity teacher without exp_MGMT reads that file). The partial-arm teacher cannot be refitted per fold here (it was
fitted on all labelled patients); its targets are the same in every key and are flagged as not
independent.

v2 (tmonet_mri_distill_v2 plan): --package genetics/export_20261102/tmonet --out outputs/tmonet_mri_distill_v2
--extra-cohorts tcga_gbm adds the training-only TCGA-GBM MRI patients (paired when they have omics) to every
training set. tmonet_partial_pooled_refit / _crossfit retrain the partial arm (package finetune.train, 3 seeds,
7 epochs, LR 5.5e-5) per split key on the teacher pool minus that key's held-out MRI patients:
  refit:    one teacher per key; training-patient targets are in-sample (as the v1 probe teachers).
  crossfit: the key's paired training patients are split into CROSSFIT groups; each group's targets come from a
            teacher fitted without that group, so no student target was fitted on its own label. Held-out
            predictions average the CROSSFIT teachers (all fitted without the held-out patients).
Run with: --teacher tmonet_partial_pooled_crossfit --gex G.parquet --methy M.parquet
"""
import argparse
import csv
import types
import zlib
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_mri_distillation as tm  # noqa: E402

ROOT = tm.ROOT
PACKAGE = ROOT / "genetics/TMO-NET"
META = ROOT / "genetics/TMO-NET/tcga_metadata"  # labels / cohorts / hold-out (not shipped in later exports)
PAIRED_PREFIXES = ("TCGA-LGG:", "TCGA-GBM:")
PARTIAL_RECIPE = {"seeds": (0, 1000, 2000), "epochs": 7, "lr": 5.5e-5}  # pooled|embedding in meta.json
CROSSFIT = 5
# Labelled GBM/LGG patients with omics that the 2026-11-02 export's fits left out (both shipped pooled probes' scalers
# saw 520 / 613 patients; sum(embeddings) - n * scaler.mean_ matches exactly these two, to 4e-5, next pair 0.31).
# The partial teachers follow the shipped recipe and leave them out too (scripts/verify_tmonet_export.py).
EXPORT_EXCLUDED = frozenset({"TCGA-28-2510", "TCGA-R8-A6YH"})
TEACHERS = {  # scheme, feature set, probe file (None: marker-only logistic)
    "tmonet_pooled_embedding": ("pooled", "embedding", "probe__pooled__embedding"),
    "tmonet_lgg_embedding": ("LGG", "embedding", "probe__LGG__embedding"),
    "tmonet_pooled_embedding_no_expMGMT": ("pooled", "embedding", "probe__pooled__embedding"),
    "tmonet_pooled_embedding_markers": ("pooled", "embedding_markers", "probe__pooled__embedding_markers"),
    "markers_only_pooled": ("pooled", "markers", None),
    "tmonet_partial_pooled_alldata": ("pooled", "embedding", "partial"),
    "tmonet_partial_pooled_refit": ("pooled", "embedding", "partial_refit"),
    "tmonet_partial_pooled_crossfit": ("pooled", "embedding", "partial_crossfit"),
}


def set_package(path):
    global PACKAGE
    PACKAGE = Path(path).resolve()


def out_dir():
    return tm.OUT / "targets"


def _stub_lifelines():
    try:
        import lifelines.utils  # noqa: F401
    except ImportError:
        stub = types.ModuleType("lifelines.utils")
        stub.concordance_index = None
        sys.modules.setdefault("lifelines", types.ModuleType("lifelines"))
        sys.modules["lifelines.utils"] = stub


def package_training_code():
    """(tmonet_model, finetune) of PACKAGE/code. Needs the export's finetune.train(make_model, ...) signature."""
    import importlib.util
    import inspect
    _stub_lifelines()
    sys.path.insert(0, str(PACKAGE / "code"))
    import tmonet_model
    spec = importlib.util.spec_from_file_location("tmonet_finetune", PACKAGE / "code" / "finetune.py")
    finetune = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(finetune)
    if list(inspect.signature(finetune.train).parameters)[0] != "make_model":
        raise SystemExit(f"{PACKAGE}/code/finetune.py predates the seeded make_model trainer; use the 2026-11-02 export")
    if Path(tmonet_model.__file__).resolve().parent != PACKAGE / "code":
        raise SystemExit("another tmonet_model is already imported")
    return tmonet_model, finetune


def tcga_labels():
    """patient -> {'mgmt': '0'|'1'|'', 'cohort': 'GBM'|'LGG'} from the v1 package metadata."""
    with (META / "clinical_markers.csv").open(newline="") as handle:
        labels = {r["patient"][:12]: {"mgmt": r["MGMT.promoter.status"]} for r in csv.DictReader(handle)}
    with (META / "cohort.csv").open(newline="") as handle:
        for r in csv.DictReader(handle):
            labels.setdefault(r["patient"][:12], {"mgmt": ""})["cohort"] = r["cohort"]
    return labels


def lower_activations(tmm, g, m, patients):
    """Frozen pretrained encoder, its cached lower activations and its 256-d embedding (both label-free)."""
    import torch
    f = tmm.features()
    X = np.hstack([g.loc[patients, f["gex"]].values, m.loc[patients, f["methy"]].values]).astype(np.float32)
    enc = tmm.Encoder().eval()
    with torch.no_grad():
        H = torch.cat([enc.lower(torch.tensor(X[i:i + 256])) for i in range(0, len(X), 256)]).numpy()
        Z = torch.cat([enc.embed(torch.tensor(X[i:i + 256])) for i in range(0, len(X), 256)]).numpy()
    return enc, H, Z


def crossfit_groups(key, members, y, n_groups=CROSSFIT):
    """Deterministic, class-stratified assignment of `members` (MRI row indices) to n_groups groups."""
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    group = {}
    for c in (0, 1):
        cls = rng.permutation([i for i in members if y[i] == c])
        group.update({int(i): n % n_groups for n, i in enumerate(cls)})
    return group


def refit_partial_targets(args, rows, n_dev, paired, tcga_of, mri_ids, out, crossfit):
    """Per-key retrained partial teachers (module docstring, v2). Never reads a held-out patient's label."""
    import time
    if args.gex is None or args.methy is None:
        raise SystemExit("--gex and --methy are required for the partial teachers")
    tmm, finetune = package_training_code()
    g, m = read_omics(args.gex, args.methy)
    labels = tcga_labels()
    with ft_split() as handle:  # TCGA-LGG MRI patients outside development (test split): never in the teacher
        not_dev = {r["patient_id"].split(":", 1)[1][:12] for r in csv.DictReader(handle)
                   if r["cohort"] == "tcga_lgg" and r["split"] not in ("train", "validation")}
    pool = [p for p in sorted(labels) if labels[p]["mgmt"] in ("0", "1") and labels[p].get("cohort") in ("GBM", "LGG")
            and p in g.index and p in m.index and p not in not_dev and p not in EXPORT_EXCLUDED]
    have = [n for n, i in enumerate(paired) if tcga_of[i] in g.index and tcga_of[i] in m.index]
    patients = sorted(set(pool) | {tcga_of[paired[n]] for n in have})
    row = {p: j for j, p in enumerate(patients)}
    enc, H, Z = lower_activations(tmm, g, m, patients)
    pool_rows = np.array([row[p] for p in pool])
    y_pool = np.array([float(labels[p]["mgmt"]) for p in pool], np.float32)
    have_rows = np.array([row[tcga_of[paired[n]]] for n in have])
    y_mri = np.array([r["mgmt"] for r in rows])
    E = np.full((len(paired), 256), np.nan, np.float32)
    E[have] = Z[have_rows]
    has_omics = np.zeros(len(paired), bool)
    has_omics[have] = True
    arrays = {"ids": np.array([mri_ids[i] for i in paired]), "has_omics": has_omics}
    recipe = PARTIAL_RECIPE

    def teacher_logits(excluded):
        keep = np.array([p not in excluded for p in pool])
        models = fit_partial(tmm, finetune, enc, H[pool_rows[keep]], y_pool[keep], recipe["seeds"], recipe["epochs"],
                             recipe["lr"])
        return partial_logits(models, H[have_rows]), int(keep.sum())

    pool_sizes, t0 = [], time.perf_counter()
    for n_key, (key, tr, held) in enumerate(split_keys(rows, n_dev)):
        held_tcga = {tcga_of[i] for i in held if i in tcga_of}
        assert not held_tcga & {tcga_of[i] for i in tr if i in tcga_of}
        train = set(tr.tolist())
        in_train = np.array([paired[n] in train for n in range(len(paired))])
        z = np.full(len(paired), np.nan)
        if not crossfit:
            logit, n_pool = teacher_logits(held_tcga)
            z[have] = logit
            z_held = z.copy()
            pool_sizes.append(n_pool)
        else:
            members = [paired[n] for n in have if in_train[n]]
            group = crossfit_groups(key, members, y_mri)
            z_held_parts = []
            for j in range(CROSSFIT):
                out_group = {tcga_of[i] for i, gj in group.items() if gj == j}
                logit, n_pool = teacher_logits(held_tcga | out_group)
                pool_sizes.append(n_pool)
                for n_h, n in enumerate(have):
                    if group.get(paired[n]) == j:
                        z[n] = logit[n_h]
                z_held_parts.append(logit)
            z_held = np.full(len(paired), np.nan)
            z_held[have] = np.mean(z_held_parts, axis=0)
        prob, prob_held = 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(-z_held))
        arrays[f"p__{key}"] = np.where(in_train, prob, np.nan).astype(np.float32)
        arrays[f"emb__{key}"] = np.where(in_train[:, None], E, np.nan).astype(np.float32)
        if key.endswith("_i-1"):
            arrays[f"heldout_p__{key}"] = np.where(~in_train, prob_held, np.nan).astype(np.float32)
        if n_key % 10 == 0:
            print(f"{key}: {n_key + 1} keys, {time.perf_counter() - t0:.0f}s", flush=True)
    code = PACKAGE / "code"
    arrays["meta"] = np.array(json.dumps({
        "teacher": args.teacher, "scheme": "pooled", "feature_set": "embedding", "regime": "partial",
        "package": str(PACKAGE), "recipe": {**recipe, "seeds": list(recipe["seeds"]), "warmup_epochs": 5},
        "code_sha256": {f: hashlib.sha256((code / f).read_bytes()).hexdigest() for f in ("finetune.py", "tmonet_model.py")},
        "crossfit_groups": CROSSFIT if crossfit else None, "targets_out_of_sample": crossfit, "independent": True,
        "teacher_pool_max": max(pool_sizes), "teacher_pool_min": min(pool_sizes), "fits": len(pool_sizes),
        "excluded_mri_test_split_patients": len(not_dev), "export_excluded": sorted(EXPORT_EXCLUDED),
        "paired_with_omics": len(have),
        "extra_cohorts": args.extra_cohorts, "embedding": "frozen pretrained encoder (label-free)", "positive_class": 1,
        "refit": "per split key, excluding that key's held-out MRI patients" + ("; training targets cross-fitted" if crossfit else ""),
        "seconds": round(time.perf_counter() - t0), "created_utc": datetime.now(timezone.utc).isoformat()}))
    np.savez(out / f"{args.teacher}.npz", **arrays)
    print(json.loads(str(arrays["meta"])))


def fit_partial(tmm, finetune, enc, H, y, seeds, epochs, lr):
    """One partial (Upper) model per seed, exactly the package's recipe; returned in eval mode."""
    none = np.zeros((len(y), 0), np.float32)
    return [finetune.train(lambda: tmm.Upper(0, enc), H, none, y, "partial", lr, epochs, seed=s)[0].eval()
            for s in seeds]


def partial_logits(models, H):
    """Seed-averaged logits (the package Teacher's convention for partial models)."""
    import torch
    with torch.no_grad():
        h = torch.tensor(H)
        none = torch.zeros((len(h), 0))
        return np.mean([mdl(h, none).numpy() for mdl in models], axis=0).astype(np.float64)


def package_code():
    """Import genetics/TMO-NET/code. lifelines is imported there only for a survival metric; stub it if absent."""
    _stub_lifelines()
    import importlib.util
    sys.path.insert(0, str(PACKAGE / "code"))
    import tmonet_model
    # scripts/teacher.py (the UTSW molecular teacher) shadows the package's teacher.py, so load it by path.
    spec = importlib.util.spec_from_file_location("tmonet_teacher", PACKAGE / "code" / "teacher.py")
    teacher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(teacher)
    return tmonet_model, teacher


def read_omics(gex, methy):
    import pandas as pd
    g, m = pd.read_parquet(gex), pd.read_parquet(methy)
    f = json.loads((PACKAGE / "encoder/features.json").read_text())
    missing = {"gex": sorted(set(f["gex"]) - set(g.columns)), "methy": sorted(set(f["methy"]) - set(m.columns))}
    if missing["gex"] or missing["methy"]:  # never reorder, drop or zero-fill silently (plan section 1)
        raise SystemExit(f"omics tables lack {len(missing['gex'])} gex and {len(missing['methy'])} methy feature columns")
    # TCGA patient ids; Zenodo sample ids use dots (TCGA.02.0047.01 -> TCGA-02-0047).
    g.index, m.index = [str(i).replace(".", "-")[:12] for i in g.index], [str(i).replace(".", "-")[:12] for i in m.index]
    if g.index.duplicated().any() or m.index.duplicated().any():
        raise SystemExit("omics tables hold more than one sample per patient")
    return g, m


def ft_split():
    return tm.ft.SPLIT.open(newline="")


def fresh(template):
    """Unfitted copy with the package probe's hyperparameters. The probes were pickled with scikit-learn 1.5.2,
    whose Pipeline lacks attributes 1.6 expects, so the steps are cloned one by one into a new Pipeline."""
    from sklearn.pipeline import Pipeline
    if isinstance(template, Pipeline):
        return Pipeline([(name, clone(step)) for name, step in template.steps])
    return clone(template)


def split_keys(rows, n_dev=None):
    """(key, training MRI indices, held-out MRI indices) for every outer and inner split of the student CV.
    Rows after n_dev are extra-cohort patients: in every training set (all of them, a superset of what an
    IDH-wildtype student uses), never held out; the folds over rows[:n_dev] are unchanged."""
    n_dev = len(rows) if n_dev is None else n_dev
    y = np.array([r["mgmt"] for r in rows])
    cohort = np.array([r["cohort"] for r in rows])
    idh_mut = np.array([r["idh"] == "1" for r in rows])
    extra = np.arange(n_dev, len(rows))
    for r, split in enumerate(tm.outer_folds(y[:n_dev], cohort[:n_dev])):
        for k, (tr, va) in enumerate(split):
            yield f"r{r}_k{k}_i-1", tm.with_extra(tr, extra), va
            for i, (itr, iva) in enumerate(tm.inner_folds(tr, y, cohort, r, k)):
                yield f"r{r}_k{k}_i{i}", tm.with_extra(itr, extra), np.concatenate([va, iva])
            # IDH-mutant-excluded students build their inner folds after the exclusion, so they need their own
            # inner keys (the outer key i-1 is shared: same held-out patients, targets on a superset).
            wt = tr[~idh_mut[tr]]
            for i, (itr, iva) in enumerate(tm.inner_folds(wt, y, cohort, r, k)):
                yield f"r{r}_k{k}_i{i}_wt", tm.with_extra(itr, extra), np.concatenate([va, iva])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", choices=sorted(TEACHERS))
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--plumbing-random", action="store_true")
    parser.add_argument("--embed", action="store_true", help="write the label-free 256-d embeddings once")
    parser.add_argument("--gex", type=Path)
    parser.add_argument("--methy", type=Path)
    parser.add_argument("--neutralise", nargs="+", default=[], help="gex columns set to their mean before --embed")
    parser.add_argument("--package", type=Path, help="TMO-Net package folder (default: genetics/TMO-NET)")
    parser.add_argument("--out", type=Path, help="experiment folder (default: v1's); targets go to <out>/targets")
    parser.add_argument("--extra-cohorts", nargs="+", default=[], choices=["tcga_gbm"])
    args = parser.parse_args()
    if args.package:
        set_package(args.package)
    tm.configure(out=args.out)
    OUT = out_dir()
    rows = tm.development_rows()
    n_dev = len(rows)
    rows = rows + tm.extra_rows(args.extra_cohorts)
    mri_ids = [r["patient_id"] for r in rows]
    paired = [i for i, pid in enumerate(mri_ids) if pid.startswith(PAIRED_PREFIXES)]
    tcga_of = {i: mri_ids[i].split(":", 1)[1][:12] for i in paired}
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    if args.plumbing_random:
        arrays = {"ids": np.array([mri_ids[i] for i in paired])}
        for key, tr, _ in split_keys(rows, n_dev):
            p = np.full(len(paired), np.nan, np.float32)
            train = set(tr.tolist())
            for n, i in enumerate(paired):
                if i in train:
                    p[n] = rng.uniform(0.05, 0.95)
            arrays[f"p__{key}"] = p
            arrays[f"emb__{key}"] = rng.normal(size=(len(paired), 256)).astype(np.float32)
        arrays["meta"] = np.array(json.dumps({"teacher": "plumbing_random", "for_tests_only": True}))
        np.savez(OUT / "_plumbing_random.npz", **arrays)
        print("wrote targets/_plumbing_random.npz (tests only)")
        return

    if args.embed:
        tmm, _ = package_code()
        import torch
        g, m = read_omics(args.gex, args.methy)
        for col in args.neutralise:
            g[col] = g[col].mean()
        ids = [i for i in g.index if i in set(m.index)]
        f = tmm.features()
        X = np.hstack([g.loc[ids, f["gex"]].values, m.loc[ids, f["methy"]].values]).astype(np.float32)
        enc = tmm.Encoder().eval()
        with torch.no_grad():
            E = np.vstack([enc.embed(torch.tensor(X[i:i + 256])).numpy() for i in range(0, len(X), 256)])
        out = tm.OUT / ("teacher_embeddings.csv" if not args.neutralise else
                        f"teacher_embeddings_no_{'_'.join(c.replace('_', '') for c in args.neutralise)}.csv")
        with out.open("w", newline="") as handle:
            w = csv.writer(handle)
            w.writerow(["patient_id"] + [f"emb_{j}" for j in range(E.shape[1])])
            w.writerows([[p, *map(float, e)] for p, e in zip(ids, E)])
        print(json.dumps({"embeddings": str(out), "patients": len(ids), "dim": int(E.shape[1]), "finite": bool(np.isfinite(E).all())}))
        return
    if args.teacher is None:
        parser.error("--teacher is required")
    import joblib
    scheme, feature_set, probe_name = TEACHERS[args.teacher]
    if probe_name in ("partial_refit", "partial_crossfit"):
        refit_partial_targets(args, rows, n_dev, paired, tcga_of, mri_ids, OUT, crossfit=probe_name == "partial_crossfit")
        return
    if probe_name == "partial":  # all-data teacher as supplied; identical targets in every key
        _, teacher = package_code()
        g, m = read_omics(args.gex, args.methy)
        out = teacher.Teacher(scheme, "partial")(g, m)
        prob = dict(zip(out["index"], out["prob"]))
        p_all = np.array([prob.get(tcga_of[i], np.nan) for i in paired], np.float32)
        emb = dict(zip(out["index"], out["embedding"]))
        E_all = np.array([emb.get(tcga_of[i], np.full(256, np.nan)) for i in paired], np.float32)
        arrays = {"ids": np.array([mri_ids[i] for i in paired]), "has_omics": np.isfinite(p_all)}
        for key, tr, _ in split_keys(rows, n_dev):
            train = set(tr.tolist())
            in_train = np.array([i in train for i in paired])
            arrays[f"p__{key}"] = np.where(in_train, p_all, np.nan).astype(np.float32)
            arrays[f"emb__{key}"] = np.where(in_train[:, None], E_all, np.nan).astype(np.float32)
        arrays["meta"] = np.array(json.dumps({"teacher": args.teacher, "independent": False,
                                              "note": "partial arm fitted on all labelled TCGA patients; exploratory"}))
        np.savez(OUT / f"{args.teacher}.npz", **arrays)
        print(json.loads(str(arrays["meta"])))
        return
    if args.embeddings is None:
        parser.error("--embeddings is required (write it once with --embed)")
    if (args.teacher == "tmonet_pooled_embedding_no_expMGMT") != ("no_expMGMT" in args.embeddings.name):
        parser.error("the no_expMGMT teacher, and only it, reads teacher_embeddings_no_expMGMT.csv")
    features = json.loads((PACKAGE / "encoder/features.json").read_text())
    with args.embeddings.open(newline="") as handle:
        table = {r["patient_id"][:12]: r for r in csv.DictReader(handle)}
    emb_cols = [f"emb_{j}" for j in range(256)]
    labels = tcga_labels()
    with (META / "clinical_encoded.csv").open(newline="") as handle:
        encoded = {r["patient"][:12]: r for r in csv.DictReader(handle)}
    for p, r in table.items():  # M3 markers for marker teachers
        if p in encoded:
            r.update({c: encoded[p][c] for c in features["m3_columns"]})
    with ft_split() as handle:  # TCGA-LGG MRI patients outside development (test split): never in the teacher
        not_dev = {r["patient_id"].split(":", 1)[1][:12] for r in csv.DictReader(handle)
                   if r["cohort"] == "tcga_lgg" and r["split"] not in ("train", "validation")}
    pool = [p for p in table if p in labels and labels[p]["mgmt"] in ("0", "1") and p not in not_dev
            and (scheme == "pooled" or labels[p].get("cohort") == scheme)]

    def design(patients):
        e = np.array([[float(table[p][c]) for c in emb_cols] for p in patients])
        if feature_set == "embedding":
            return e
        m = np.array([[float(table[p][c]) for c in features["m3_columns"]] for p in patients])
        return m if feature_set == "markers" else np.hstack([e, m])

    X_pool, y_pool = design(pool), np.array([int(labels[p]["mgmt"]) for p in pool])
    template = joblib.load(PACKAGE / "frozen" / f"{probe_name}.joblib") if probe_name else \
        LogisticRegression(C=1.0, max_iter=2000)
    have = [n for n, i in enumerate(paired) if tcga_of[i] in table]
    E = np.full((len(paired), 256), np.nan, np.float32)
    E[have] = np.array([[float(table[tcga_of[paired[n]]][c]) for c in emb_cols] for n in have])
    X_paired = np.full((len(paired), X_pool.shape[1]), np.nan)
    X_paired[have] = design([tcga_of[paired[n]] for n in have])
    has_omics = np.zeros(len(paired), bool)
    has_omics[have] = True
    arrays = {"ids": np.array([mri_ids[i] for i in paired]), "has_omics": has_omics}
    for key, tr, held in split_keys(rows, n_dev):
        held_tcga = {tcga_of[i] for i in held if i in tcga_of}
        keep = np.array([p not in held_tcga for p in pool])
        model = fresh(template).fit(X_pool[keep], y_pool[keep])
        prob = np.full(len(paired), np.nan, np.float32)
        prob[have] = model.predict_proba(X_paired[have])[:, list(model.classes_).index(1)]
        train = set(tr.tolist())
        in_train = np.array([paired[n] in train for n in range(len(paired))])
        arrays[f"p__{key}"] = np.where(in_train, prob, np.nan).astype(np.float32)
        arrays[f"emb__{key}"] = np.where(in_train[:, None], E, np.nan).astype(np.float32)
        if key.endswith("_i-1"):
            arrays[f"heldout_p__{key}"] = np.where(~in_train, prob, np.nan).astype(np.float32)
    arrays["meta"] = np.array(json.dumps({
        "teacher": args.teacher, "scheme": scheme, "feature_set": feature_set, "probe_template": probe_name,
        "embeddings_file": str(args.embeddings), "embeddings_sha256": hashlib.sha256(args.embeddings.read_bytes()).hexdigest(),
        "teacher_pool": len(pool), "excluded_mri_test_split_patients": len(not_dev), "paired_with_embedding": len(have), "positive_class": 1,
        "extra_cohorts": args.extra_cohorts,
        "refit": "per split key, excluding that key's held-out MRI patients", "created_utc": datetime.now(timezone.utc).isoformat()}))
    np.savez(OUT / f"{args.teacher}.npz", **arrays)
    print(json.loads(str(arrays["meta"])))


if __name__ == "__main__":
    main()
