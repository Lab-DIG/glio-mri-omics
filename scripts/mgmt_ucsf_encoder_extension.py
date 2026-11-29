#!/usr/bin/env python3
"""Exploratory UCSF extension: all four frozen T1ce + FLAIR encoders (reports/ucsf_preregistration_amendment3.md).

    python scripts/mgmt_ucsf_encoder_extension.py check-m4                 # new code path reproduces M4's sealed logits
    python scripts/mgmt_ucsf_encoder_extension.py train --backbone resnet_ssl   # (and neurovfm_adapted, resnet_untrained)
    python scripts/mgmt_ucsf_encoder_extension.py qc                       # label-free checks
    python scripts/mgmt_ucsf_encoder_extension.py score                    # opens UCSF labels once

Final fit = M4's procedure (scripts/mgmt_freeze_neurovfm.py train) with only the backbone changed: S0 student of
train_mri_distillation.fit_predict on the 483 development patients, epochs by inner 3-fold CV (r=0, k=0, seed 0)
over EPOCH_CHOICES (ties to fewer), seeds 0-2, logits averaged. The training/inference code reads development
train + validation labels only. NeuroVFM pretrained = M4, reused (outputs/mgmt_frozen_neurovfm_v1/).
Writes outputs/mgmt_ucsf_encoder_extension/.
"""
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import mgmt_finetune as ft  # noqa: E402
import train_mri_distillation as tm  # noqa: E402

ROOT = ft.ROOT
OUT = ROOT / "outputs/mgmt_ucsf_encoder_extension"
CONFIG = ROOT / "configs/mgmt_ucsf_encoder_extension.json"
ADDENDUM = ROOT / "reports/ucsf_preregistration_amendment3.md"
ADDENDUM_HASH = ROOT / "reports/ucsf_preregistration_amendment3.sha256.json"
M4_DIR = ROOT / "outputs/mgmt_frozen_neurovfm_v1"
NEW = ("neurovfm_adapted", "resnet_ssl", "resnet_untrained")
ORDER = ("neurovfm_pretrained", "neurovfm_adapted", "resnet_ssl", "resnet_untrained")
LABEL = {"neurovfm_pretrained": "NeuroVFM, pretrained (C005 / M4)", "neurovfm_adapted": "NeuroVFM, locally adapted (C007)",
         "resnet_ssl": "ResNet-18, self-supervised (C001)", "resnet_untrained": "ResNet-18, untrained (C003)"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_registration():
    rec = json.loads(ADDENDUM_HASH.read_text())
    if sha256(ADDENDUM) != rec["sha256"] or sha256(CONFIG) != rec["config_sha256"]:
        raise SystemExit("addendum 3 or its config changed after the hash was recorded")
    cfg = json.loads(CONFIG.read_text())
    for name, e in cfg["encoders"].items():
        if sha256(ROOT / e["weights"]) != e["weights_sha256"]:
            raise SystemExit(f"{name}: checkpoint differs from the registered one")
    return rec, cfg


def ucsf_embeddings(backbone, cfg):
    folder = tm.FEATURES / backbone / "ucsf"
    schema = json.loads((folder / "feature_schema.json").read_text())
    e = cfg["encoders"][backbone]
    if schema["weights_sha256"] != e["weights_sha256"] or schema["code_sha256"] != cfg["embedding_export"]["script_sha256"]:
        raise SystemExit(f"{backbone}: UCSF embeddings were not made with the registered checkpoint / export code")
    if schema["labels_used"] or schema["masks_used"]:
        raise SystemExit(f"{backbone}: embeddings used labels or masks")
    with (folder / "samples.csv").open(newline="") as handle:
        ids = [r["patient_id"] for r in csv.DictReader(handle)]
    return ids, np.load(folder / "global_features.npy").astype(np.float32), schema


def fit(backbone, cfg, out):
    """The M4 final fit (mgmt_freeze_neurovfm.train), backbone as argument; returns UCSF ids and seed logits."""
    device = torch.device("cpu")
    rows = tm.development_rows()
    test_rows = [r for r in ft.labelled_rows() if r["split"] == "test"]
    ucsf_ids, x_ucsf, schema = ucsf_embeddings(backbone, cfg)
    dev_ids, test_ids = [r["patient_id"] for r in rows], [r["patient_id"] for r in test_rows]
    n, n_test = len(rows), len(test_rows)
    assert n == 483
    # same row layout as M4 (dev 483, dev-test 121, UCSF); only the 483 carry labels; dev-test logits are not kept
    x = np.vstack([tm.embeddings(backbone, dev_ids), tm.embeddings(backbone, test_ids), x_ucsf])
    y = np.concatenate([[r["mgmt"] for r in rows], np.full(n_test + len(ucsf_ids), -1)])
    cohort = np.concatenate([[r["cohort"] for r in rows], np.full(n_test + len(ucsf_ids), "none")])
    train_idx = np.arange(n)

    inner = {e: np.full(n, np.nan) for e in tm.EPOCH_CHOICES}
    for itr, iva in tm.inner_folds(train_idx, y, cohort, 0, 0):
        preds = tm.fit_predict(x, y, cohort, itr, iva, np.full(len(itr), np.nan, np.float32), None, 0.0, 0.0, 2.0,
                               max(tm.EPOCH_CHOICES), tm.STUDENT_SEEDS[0], device)
        for e, v in preds.items():
            inner[e][iva] = v
    scores = {e: tm.primary(y[:n], v, cohort[:n]) for e, v in inner.items()}
    epochs = max(scores, key=lambda e: (scores[e], -e))
    print(f"{backbone}: inner CV primary by epochs {scores} -> {epochs}", flush=True)

    captured = []
    base = tm.Student

    class Capture(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            captured.append(self)

    tm.Student = Capture
    eval_idx = np.arange(n + n_test, len(x))  # UCSF rows only (eval mode: rows are scored independently)
    z, weights = [], []
    try:
        for seed in tm.STUDENT_SEEDS:
            z.append(tm.fit_predict(x, y, cohort, train_idx, eval_idx, np.full(n, np.nan, np.float32), None, 0.0, 0.0,
                                    2.0, epochs, seed, device)[epochs])
            if out is not None:
                path = out / f"student_seed{seed}.pt"
                torch.save(captured.pop().state_dict(), path)
                weights.append({"file": path.name, "sha256": sha256(path)})
    finally:
        tm.Student = base
    meta = {"backbone": backbone, "n_train": n, "n_train_methylated": int(y[:n].sum()),
            "train_ids_sha256": hashlib.sha256("\n".join(dev_ids).encode()).hexdigest(),
            "inner_cv_primary_by_epochs": scores, "epochs": int(epochs), "student_seeds": list(tm.STUDENT_SEEDS),
            "ucsf_embeddings": {"file": str((tm.FEATURES / backbone / "ucsf/global_features.npy").relative_to(ROOT)),
                                "sha256": sha256(tm.FEATURES / backbone / "ucsf/global_features.npy"),
                                "weights_sha256": schema["weights_sha256"]},
            "weights": weights}
    if out is not None:
        mean, std = x[train_idx].mean(0), x[train_idx].std(0) + 1e-6
        np.savez(out / "standardisation.npz", mean=mean, std=std)
        meta["standardisation"] = {"file": "standardisation.npz", "sha256": sha256(out / "standardisation.npz")}
    return ucsf_ids, np.array(z), meta


def check_m4():
    _, cfg = check_registration()
    ids, z, meta = fit("neurovfm_pretrained", cfg, None)
    sealed = np.load(M4_DIR / "neurovfm_student_ucsf_logits_SEALED.npz")
    m4 = json.loads((M4_DIR / "seal_manifest.json").read_text())
    same_ids = sealed["ids"].tolist() == ids
    diff = float(np.max(np.abs(z - sealed["logits_by_seed"])))
    out = {"checked_utc": datetime.now(timezone.utc).isoformat(), "ids_identical": same_ids,
           "epochs_new": meta["epochs"], "epochs_m4": m4["epochs"],
           "inner_cv_identical": meta["inner_cv_primary_by_epochs"] == {int(k): v for k, v in m4["inner_cv_primary_by_epochs"].items()},
           "max_abs_diff_logits_by_seed": diff, "torch_threads": torch.get_num_threads()}
    out["passed"] = bool(same_ids and out["epochs_new"] == out["epochs_m4"] and diff < 1e-4)
    (OUT / "check_m4_reproduction.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    if not out["passed"]:
        raise SystemExit("new code path does not reproduce M4; stop")


def train(backbone):
    rec, cfg = check_registration()
    check = json.loads((OUT / "check_m4_reproduction.json").read_text()) if (OUT / "check_m4_reproduction.json").exists() else {}
    if not check.get("passed"):
        raise SystemExit("run check-m4 first")
    out = OUT / backbone
    if (out / "seal_manifest.json").exists():
        raise SystemExit(f"{out}/seal_manifest.json exists; fitted once")
    out.mkdir(parents=True, exist_ok=True)
    ids, z, meta = fit(backbone, cfg, out)
    path = out / f"{backbone}_ucsf_logits_SEALED.npz"
    np.savez(path, ids=np.array(ids), logits_by_seed=z, logits=z.mean(0))
    meta.update({"created_utc": datetime.now(timezone.utc).isoformat(), "script": "scripts/mgmt_ucsf_encoder_extension.py",
                 "script_sha256": sha256(__file__), "trainer_sha256": sha256(tm.__file__),
                 "addendum_sha256": rec["sha256"], "labels_read": "development train + validation only",
                 "ucsf_sealed": {"file": path.name, "sha256": sha256(path), "n": len(ids), "finite": bool(np.isfinite(z).all())}})
    (out / "seal_manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("backbone", "epochs", "inner_cv_primary_by_epochs", "ucsf_sealed")}, indent=2))


def sealed_logits():
    """{encoder: (ids, logits_by_seed (3, n), logits (n,), source dict)} with seal hashes verified."""
    m4 = json.loads((M4_DIR / "seal_manifest.json").read_text())
    f = M4_DIR / m4["ucsf_sealed"]["file"]
    if sha256(f) != m4["ucsf_sealed"]["sha256"]:
        raise SystemExit("M4 sealed logits changed")
    d = np.load(f)
    out = {"neurovfm_pretrained": (d["ids"].tolist(), d["logits_by_seed"], d["logits"],
                                   {"file": str(f.relative_to(ROOT)), "sha256": sha256(f), "epochs": m4["epochs"],
                                    "fit": "M4 (reused, amendment 2)"})}
    for b in NEW:
        m = json.loads((OUT / b / "seal_manifest.json").read_text())
        f = OUT / b / m["ucsf_sealed"]["file"]
        if sha256(f) != m["ucsf_sealed"]["sha256"]:
            raise SystemExit(f"{b}: sealed logits changed")
        d = np.load(f)
        out[b] = (d["ids"].tolist(), d["logits_by_seed"], d["logits"],
                  {"file": str(f.relative_to(ROOT)), "sha256": sha256(f), "epochs": m["epochs"], "fit": "new (addendum 3)"})
    ids = out["neurovfm_pretrained"][0]
    for b, v in out.items():
        assert v[0] == ids, f"{b}: UCSF patient order differs from M4"
        assert np.allclose(v[1].mean(0), v[2]), f"{b}: aggregated logits are not the seed mean"
    return out


def qc():
    check_registration()
    s = sealed_logits()
    m4 = s["neurovfm_pretrained"][2]
    out = {}
    for b, (ids, by_seed, z, src) in s.items():
        c = np.corrcoef(by_seed)
        out[b] = {"n": len(ids), "finite": bool(np.isfinite(by_seed).all()), "mean": float(z.mean()), "sd": float(z.std()),
                  "seed_correlation_min": float(c[np.triu_indices(3, 1)].min()),
                  "correlation_with_M4": float(np.corrcoef(z, m4)[0, 1]), "epochs": src["epochs"]}
    (OUT / "qc.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


def score():
    import score_mgmt_prereg as sp
    from mgmt_imaging_ci import ucsf_primary_population
    rec, cfg = check_registration()
    if not (OUT / "qc.json").exists():
        raise SystemExit("run qc first")
    result_path = OUT / "ucsf_results.json"
    if result_path.exists():
        raise SystemExit("ucsf_results.json exists; this opening happens once")
    s = sealed_logits()
    m4_manifest = json.loads((M4_DIR / "seal_manifest.json").read_text())
    eligible_ids, y, n_sealed = ucsf_primary_population(m4_manifest)
    all_ids = s["neurovfm_pretrained"][0]
    pos = {i: k for k, i in enumerate(all_ids)}
    rows = np.array([pos[i] for i in eligible_ids])
    scores = {b: s[b][2][rows] for b in ORDER}
    groups = np.zeros(len(rows), int)
    draws = sp.bootstrap(y, scores, groups, sp.pooled)
    levels = (0.95, 1 - 0.05 / 6)
    res = {"opened_utc": datetime.now(timezone.utc).isoformat(), "addendum_sha256": rec["sha256"],
           "status": "exploratory extension of external testing (addendum 3); no success criterion",
           "exams_scored": n_sealed, "eligible": len(rows), "methylated": int(y.sum()),
           "eligibility": cfg["eligibility"]["rule"],
           "bootstrap": {"draws": sp.DRAWS, "seed": sp.SEED, "statistic": "pooled AUROC", "paired": "same draws for all encoders"},
           "encoders": {}, "paired_vs_neurovfm_pretrained": {}}
    for b in ORDER:
        res["encoders"][b] = {"label": LABEL[b], "auroc": sp.pooled(y, scores[b], None),
                              "ci95": sp.ci(draws[b], 0.95), "ci99.17_six_models": sp.ci(draws[b], levels[1]),
                              "source": s[b][3]}
    for b in ORDER[1:]:
        d = draws[b] - draws["neurovfm_pretrained"]
        res["paired_vs_neurovfm_pretrained"][b] = {"delta": res["encoders"][b]["auroc"] - res["encoders"]["neurovfm_pretrained"]["auroc"],
                                                    "ci95": sp.ci(d, 0.95)}
    archived = json.loads((M4_DIR / "ucsf_results.json").read_text())["primary_index_ge_9"]
    a = archived["all"]["M4_neurovfm_student"]
    mine = res["encoders"]["neurovfm_pretrained"]
    res["check_m4_matches_archived"] = {
        "n": archived["n"] == len(rows) and archived["methylated"] == int(y.sum()),
        "max_abs_diff": float(max(abs(mine["auroc"] - a["auroc"]), *[abs(p - q) for p, q in zip(mine["ci95"], a["ci95"])]))}
    sp.write_once(result_path, res)
    write_predictions(s, all_ids, eligible_ids, y)


def write_predictions(s, all_ids, eligible_ids, y):
    import score_mgmt_prereg as sp
    from imaging.clinical import ucsf_identity
    index = {}
    with sp.UCSF_META.open(newline="") as handle:
        for r in csv.DictReader(handle):
            patient, status = ucsf_identity(r["ID"])
            if status == "preoperative":
                index["UCSF-PDGM:" + patient] = r["MGMT index"]
    label = dict(zip(eligible_ids, y.tolist()))
    fields = ["patient_id", "eligible_primary", "mgmt_index", "label_index_ge_9"]
    for b in ORDER:
        fields += [f"{b}_seed{k}" for k in tm.STUDENT_SEEDS] + [f"{b}_mean_logit"]
    with (OUT / "ucsf_predictions.csv").open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(fields)
        for k, pid in enumerate(all_ids):
            row = [pid, int(pid in label), index.get(pid, ""), label.get(pid, "")]
            for b in ORDER:
                row += [f"{v:.6f}" for v in s[b][1][:, k]] + [f"{s[b][2][k]:.6f}"]
            w.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("check-m4", "train", "qc", "score"))
    parser.add_argument("--backbone", choices=NEW)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "check-m4":
        check_m4()
    elif args.mode == "train":
        if not args.backbone:
            raise SystemExit("--backbone required")
        train(args.backbone)
    elif args.mode == "qc":
        qc()
    else:
        score()


if __name__ == "__main__":
    sys.exit(main())
