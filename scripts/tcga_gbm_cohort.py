"""TCGA-GBM (BraTS-TCGA-GBM package) as an extra cohort for scripts/mgmt_finetune.py, without editing it.

register() adds LABELS["tcga_gbm"] and wraps ft.paths_for; everything else in mgmt_finetune is untouched.
Patient ids are "TCGA-GBM:<TCGA patient>", as in data/manifests/labels_tcga_gbm.csv.
"""
import csv
import glob
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mgmt_finetune as ft  # noqa: E402

COHORT = "tcga_gbm"
IMAGES = ft.ROOT / "data/TCGA-GBM/Pre-operative_TCGA_GBM_NIfTI_and_Segmentations"
LABELS = ft.ROOT / "data/manifests/labels_tcga_gbm.csv"
SPLIT_V3 = ft.ROOT / "splits/mgmt_dev_split_v3.csv"


def register():
    if COHORT in ft.LABELS:
        return
    ft.LABELS[COHORT] = LABELS
    original = ft.paths_for

    def paths_for(cohort, patient_id):
        if cohort != COHORT:
            return original(cohort, patient_id)
        folder = IMAGES / patient_id.split(":", 1)[1]
        found = {s: glob.glob(str(folder / f"*_{n}.nii.gz")) for s, n in (("t1ce", "t1Gd"), ("flair", "flair"))}
        if any(len(v) != 1 for v in found.values()):
            raise ValueError(f"Expected one T1Gd and one FLAIR for {patient_id}")
        return {s: v[0] for s, v in found.items()}

    ft.paths_for = paths_for


def labelled():
    """Labelled TCGA-GBM rows (patient_id, cohort, mgmt, idh), in label-file order."""
    with LABELS.open(newline="") as handle:
        return [{"patient_id": r["patient_id"], "cohort": COHORT, "split": "train_extra", "mgmt": int(r["mgmt"]),
                 "idh": r["idh"]} for r in csv.DictReader(handle) if r["mgmt"] in ("0", "1")]


def write_split_v3():
    """v2 rows unchanged, then labelled TCGA-GBM rows with split 'train_extra'."""
    lines = ft.SPLIT.read_text().rstrip("\n").split("\n")
    extra = [f"{r['patient_id']},{COHORT},{r['mgmt']},train_extra" for r in labelled()]
    SPLIT_V3.write_text("\n".join(lines + extra) + "\n")


def load_images(rows, workers=6):
    """T1ce + FLAIR at ft.SIZE with ft's preprocessing, cached in its own file (never the shared cache)."""
    register()
    cache = ft.ROOT / f"outputs/mgmt_dev/cache/t1ce_flair_{'x'.join(map(str, ft.SIZE))}_{COHORT}.npz"
    ids = [r["patient_id"] for r in rows]
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        if d["ids"].tolist() == ids:
            return torch.from_numpy(d["x"].astype(np.float32))
    x = np.zeros((len(rows), 2, *ft.SIZE), np.float16)
    for i, volume in DataLoader(ft.Preprocess(rows), batch_size=None, num_workers=workers):
        x[i] = volume.numpy().astype(np.float16)
    np.savez(cache, x=x, ids=np.array(ids))
    return torch.from_numpy(x.astype(np.float32))
