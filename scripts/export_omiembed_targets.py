#!/usr/bin/env python3
"""Fold-specific OmiEmbed teacher targets for MRI distillation, v1 method (configs/omiembed_mri_distill_grid.json).

    python scripts/export_omiembed_targets.py --embed --gex G.parquet --methy M.parquet
    python scripts/export_omiembed_targets.py --embed --neutralise exp_MGMT --gex G.parquet --methy M.parquet
    python scripts/export_omiembed_targets.py --teacher omiembed_pooled_embedding

The probe branch of scripts/export_tmonet_targets.py (v1), with the frozen OmiEmbed encoder (128-d latent mean,
genetics/export_20261102/omiembed) in place of TMO-Net's: the same split keys, TCGA labels, teacher pool rules
(each key's held-out MRI patients and the TCGA-LGG MRI test split excluded), unfitted clones of the same TMO-Net
package probe templates, and the same target layout read by scripts/train_mri_distillation.py:Targets. Marker
teachers use OmiEmbed's M13 markers. Writes outputs/omiembed_mri_distill_v1/{teacher_embeddings*.csv,targets/}.
"""
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_tmonet_targets as et  # noqa: E402
import train_mri_distillation as tm  # noqa: E402

ROOT = tm.ROOT
OMI = ROOT / "genetics/export_20261102/omiembed"
OUT = ROOT / "outputs/omiembed_mri_distill_v1"
GRID = ROOT / "configs/omiembed_mri_distill_grid.json"
DIM = 128
TEACHERS = {  # scheme, feature set, v1 probe template (None: marker-only logistic)
    "omiembed_pooled_embedding": ("pooled", "embedding", "probe__pooled__embedding"),
    "omiembed_lgg_embedding": ("LGG", "embedding", "probe__LGG__embedding"),
    "omiembed_pooled_embedding_no_expMGMT": ("pooled", "embedding", "probe__pooled__embedding"),
    "omiembed_pooled_embedding_markers_m13": ("pooled", "embedding_markers", "probe__pooled__embedding_markers"),
    "markers_only_pooled_m13": ("pooled", "markers", None),
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_registration():
    rec = json.loads((ROOT / "configs/omiembed_mri_distill_grid.sha256.json").read_text())
    if sha256(GRID) != rec["sha256"]:
        raise SystemExit("grid changed after its hash was recorded")
    grid = json.loads(GRID.read_text())
    if sha256(OMI / "encoder/omiembed_encoder_frozen.pt") != grid["teacher_inputs"]["encoder_sha256"]:
        raise SystemExit("OmiEmbed encoder differs from the registered one")
    return rec


def embed(args):
    import torch
    sys.path.insert(0, str(OMI / "code"))
    import omiembed_model as om
    g, m = et.read_omics(args.gex, args.methy)  # TMO-Net features.json: same gex / methy lists as OmiEmbed's
    f = om.features()
    assert f["gex"] == json.loads((et.PACKAGE / "encoder/features.json").read_text())["gex"]
    for col in args.neutralise:
        g[col] = g[col].mean()
    ids = [i for i in g.index if i in set(m.index)]
    X = om.prepare(g.loc[ids], m.loc[ids])
    enc = om.Encoder().eval()
    with torch.no_grad():
        E = np.vstack([enc.embed(torch.tensor(X[i:i + 256])).numpy() for i in range(0, len(X), 256)])
    name = "teacher_embeddings.csv" if not args.neutralise else \
        f"teacher_embeddings_no_{'_'.join(c.replace('_', '') for c in args.neutralise)}.csv"
    with (OUT / name).open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["patient_id"] + [f"emb_{j}" for j in range(E.shape[1])])
        w.writerows([[p, *map(float, e)] for p, e in zip(ids, E)])
    print(json.dumps({"embeddings": name, "patients": len(ids), "dim": int(E.shape[1]),
                      "finite": bool(np.isfinite(E).all())}))


def targets(teacher):
    import joblib
    scheme, feature_set, probe_name = TEACHERS[teacher]
    embeddings = OUT / ("teacher_embeddings_no_expMGMT.csv" if teacher.endswith("no_expMGMT") else "teacher_embeddings.csv")
    m13 = json.loads((OMI / "encoder/features.json").read_text())["m13_columns"]
    rows = tm.development_rows()
    mri_ids = [r["patient_id"] for r in rows]
    paired = [i for i, pid in enumerate(mri_ids) if pid.startswith(et.PAIRED_PREFIXES)]
    tcga_of = {i: mri_ids[i].split(":", 1)[1][:12] for i in paired}
    emb_cols = [f"emb_{j}" for j in range(DIM)]
    with embeddings.open(newline="") as handle:
        table = {r["patient_id"][:12]: r for r in csv.DictReader(handle)}
    with (et.META / "clinical_encoded.csv").open(newline="") as handle:
        encoded = {r["patient"][:12]: r for r in csv.DictReader(handle)}
    for p, r in table.items():
        if p in encoded:
            r.update({c: encoded[p][c] for c in m13})
    labels = et.tcga_labels()
    with et.ft_split() as handle:  # TCGA-LGG MRI patients outside development (test split): never in the teacher
        not_dev = {r["patient_id"].split(":", 1)[1][:12] for r in csv.DictReader(handle)
                   if r["cohort"] == "tcga_lgg" and r["split"] not in ("train", "validation")}
    pool = [p for p in table if p in labels and labels[p]["mgmt"] in ("0", "1") and p not in not_dev
            and (scheme == "pooled" or labels[p].get("cohort") == scheme)]
    if feature_set != "embedding":
        missing = [p for p in pool if p not in encoded]
        pool = [p for p in pool if p in encoded]
    else:
        missing = []

    def design(patients):
        e = np.array([[float(table[p][c]) for c in emb_cols] for p in patients])
        if feature_set == "embedding":
            return e
        mk = np.array([[float(table[p][c]) for c in m13] for p in patients])
        return mk if feature_set == "markers" else np.hstack([e, mk])

    X_pool, y_pool = design(pool), np.array([int(labels[p]["mgmt"]) for p in pool])
    template = joblib.load(et.PACKAGE / "frozen" / f"{probe_name}.joblib") if probe_name else \
        LogisticRegression(C=1.0, max_iter=2000)
    have = [n for n, i in enumerate(paired) if tcga_of[i] in table and (feature_set == "embedding" or tcga_of[i] in encoded)]
    E = np.full((len(paired), DIM), np.nan, np.float32)
    E[have] = np.array([[float(table[tcga_of[paired[n]]][c]) for c in emb_cols] for n in have])
    X_paired = np.full((len(paired), X_pool.shape[1]), np.nan)
    X_paired[have] = design([tcga_of[paired[n]] for n in have])
    has_omics = np.zeros(len(paired), bool)
    has_omics[have] = True
    arrays = {"ids": np.array([mri_ids[i] for i in paired]), "has_omics": has_omics}
    for key, tr, held in et.split_keys(rows):
        held_tcga = {tcga_of[i] for i in held if i in tcga_of}
        keep = np.array([p not in held_tcga for p in pool])
        model = et.fresh(template).fit(X_pool[keep], y_pool[keep])
        prob = np.full(len(paired), np.nan, np.float32)
        prob[have] = model.predict_proba(X_paired[have])[:, list(model.classes_).index(1)]
        train = set(tr.tolist())
        in_train = np.array([paired[n] in train for n in range(len(paired))])
        arrays[f"p__{key}"] = np.where(in_train, prob, np.nan).astype(np.float32)
        arrays[f"emb__{key}"] = np.where(in_train[:, None], E, np.nan).astype(np.float32)
        if key.endswith("_i-1"):
            arrays[f"heldout_p__{key}"] = np.where(~in_train, prob, np.nan).astype(np.float32)
    arrays["meta"] = np.array(json.dumps({
        "teacher": teacher, "scheme": scheme, "feature_set": feature_set, "probe_template": probe_name,
        "markers": "M13" if feature_set != "embedding" else None, "encoder": "OmiEmbed frozen (128-d latent mean)",
        "embeddings_file": str(embeddings.relative_to(ROOT)), "embeddings_sha256": sha256(embeddings),
        "teacher_pool": len(pool), "pool_without_markers_dropped": len(missing),
        "excluded_mri_test_split_patients": len(not_dev), "paired_with_embedding": len(have), "positive_class": 1,
        "refit": "per split key, excluding that key's held-out MRI patients", "grid_sha256": sha256(GRID),
        "created_utc": datetime.now(timezone.utc).isoformat()}))
    (OUT / "targets").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "targets" / f"{teacher}.npz", **arrays)
    print(json.loads(str(arrays["meta"])))


SUPPLIED = {  # amendment 1: fine-tuned teachers as supplied (v1's tmonet_partial_pooled_alldata method); encoder, regime
    "tmonet_partial_pooled_dev": ("tmonet", "partial"),
    "tmonet_full_pooled_dev": ("tmonet", "full"),
    "omiembed_partial_pooled_dev": ("omiembed", "partial"),
    "omiembed_full_pooled_dev": ("omiembed", "full"),
}


def supplied_teacher(encoder, regime, package):
    """The package's own Teacher (pooled scheme, embedding only, dev-only weights), loaded by path."""
    import importlib.util
    code = Path(package) / "code"
    et._stub_lifelines()
    sys.path.insert(0, str(code))
    spec = importlib.util.spec_from_file_location(f"{encoder}_teacher", code / "teacher.py")
    teacher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(teacher)
    if encoder == "tmonet":
        return teacher.Teacher("pooled", regime, markers=False, variant="dev")
    return teacher.Teacher("pooled", regime, markers=None)


def supplied_targets(name, package, gex, methy):
    encoder, regime = SUPPLIED[name]
    rows = tm.development_rows()
    mri_ids = [r["patient_id"] for r in rows]
    paired = [i for i, pid in enumerate(mri_ids) if pid.startswith(et.PAIRED_PREFIXES)]
    tcga_of = {i: mri_ids[i].split(":", 1)[1][:12] for i in paired}
    g, m = et.read_omics(gex, methy)
    want = sorted({tcga_of[i] for i in paired} & set(g.index) & set(m.index))
    out = supplied_teacher(encoder, regime, package)(g.loc[want], m.loc[want])
    prob = dict(zip(list(out["index"]), np.asarray(out["prob"], float)))
    emb = dict(zip(list(out["index"]), np.asarray(out["embedding"], np.float32)))
    dim = next(iter(emb.values())).shape[0]
    p_all = np.array([prob.get(tcga_of[i], np.nan) for i in paired], np.float32)
    E_all = np.array([emb.get(tcga_of[i], np.full(dim, np.nan)) for i in paired], np.float32)
    arrays = {"ids": np.array([mri_ids[i] for i in paired]), "has_omics": np.isfinite(p_all)}
    for key, tr, _ in et.split_keys(rows):
        train = set(tr.tolist())
        in_train = np.array([i in train for i in paired])
        arrays[f"p__{key}"] = np.where(in_train, p_all, np.nan).astype(np.float32)
        arrays[f"emb__{key}"] = np.where(in_train[:, None], E_all, np.nan).astype(np.float32)
        if key.endswith("_i-1"):
            arrays[f"heldout_p__{key}"] = np.where(~in_train, p_all, np.nan).astype(np.float32)
    weights = sorted(str(p.relative_to(ROOT)) for p in Path(package).glob(f"dev/{regime}/*pooled__embedding.pt"))
    arrays["meta"] = np.array(json.dumps({
        "teacher": name, "encoder": encoder, "regime": regime, "scheme": "pooled", "feature_set": "embedding",
        "package": str(Path(package).relative_to(ROOT)) if str(package).startswith(str(ROOT)) else str(package),
        "weights": {w: sha256(ROOT / w) for w in weights}, "paired_with_omics": int(np.isfinite(p_all).sum()),
        "independent": False, "targets_identical_in_every_key": True,
        "note": "dev-only fine-tuned teacher as supplied (fitted on TCGA development labels, including paired TCGA-LGG "
                "MRI patients); exploratory; heldout_p is in-sample for the teacher",
        "grid_sha256": sha256(GRID), "created_utc": datetime.now(timezone.utc).isoformat()}))
    (OUT / "targets").mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "targets" / f"{name}.npz", **arrays)
    print(json.loads(str(arrays["meta"])))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embed", action="store_true")
    parser.add_argument("--teacher", choices=sorted(TEACHERS) + sorted(SUPPLIED))
    parser.add_argument("--package", type=Path, help="fine-tuned teachers: the export folder holding code/ and dev/")
    parser.add_argument("--gex", type=Path)
    parser.add_argument("--methy", type=Path)
    parser.add_argument("--neutralise", nargs="+", default=[])
    args = parser.parse_args()
    check_registration()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.embed:
        embed(args)
    elif args.teacher in SUPPLIED:
        if not (args.package and args.gex and args.methy):
            parser.error("fine-tuned teachers need --package, --gex and --methy")
        supplied_targets(args.teacher, args.package.resolve(), args.gex, args.methy)
    elif args.teacher:
        targets(args.teacher)
    else:
        parser.error("--embed or --teacher")


if __name__ == "__main__":
    main()
