#!/usr/bin/env python3
"""TCGA-LGG counterpart of scripts/export_t1ce_flair.py (tmonet_mri_distillation_plan.md section 4).

    python scripts/export_tcga_lgg_t1ce_flair.py --backbone resnet_ssl [--cohort tcga_gbm]

export_t1ce_flair.py is left unchanged (it only knows UTSW / UPenn / UCSF paths); this
wrapper reuses its weights, configs, preprocessing and output format, with TCGA-LGG
image paths from scripts/mgmt_finetune.py. Inference only: no labels, masks or weight
updates. Every patient in data/manifests/labels_tcga_lgg.csv is embedded. --cohort tcga_gbm embeds
the BraTS-TCGA-GBM package instead (scripts/tcga_gbm_cohort.py; labels_tcga_gbm.csv patient list).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_t1ce_flair as ex  # noqa: E402
import mgmt_finetune as ft  # noqa: E402

COHORT = "tcga_lgg"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", choices=sorted(ex.WEIGHTS), required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cohort", choices=("tcga_lgg", "tcga_gbm"), default="tcga_lgg")
    args = parser.parse_args()
    global COHORT
    COHORT = args.cohort
    if COHORT == "tcga_gbm":
        import tcga_gbm_cohort
        tcga_gbm_cohort.register()
    family = "resnet" if args.backbone.startswith("resnet") else "neurovfm"
    config = json.loads((ex.RESNET_CONFIG if family == "resnet" else ex.NEUROVFM_CONFIG).read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if family == "resnet":
        model = ex.ResNet18VICRegPair()
        model.encoder.load_state_dict(torch.load(ex.WEIGHTS[args.backbone], map_location="cpu", weights_only=True), strict=True)
    else:
        model = ex.load_encoder(ex.WEIGHTS[args.backbone])
    model.to(device).eval()
    with ft.LABELS[COHORT].open(newline="") as handle:
        ids = [r["patient_id"] for r in csv.DictReader(handle)]  # patient list only
    cases = [{"patient_id": pid, "paths": {s: ft.paths_for(COHORT, pid)[s] for s in ex.SEQUENCES}} for pid in ids]
    features = [None] * len(cases)
    with torch.inference_mode():
        for i, item in DataLoader(ex.Cases(cases, family, config), batch_size=None, num_workers=args.workers):
            if family == "resnet":
                features[i] = model.encode(item.unsqueeze(0).to(device))[0].squeeze(0).float().cpu().numpy()
            else:
                features[i] = torch.cat([model(t.to(device), c.to(device)).float().mean(0) for t, c in item]).cpu().numpy()
    array = np.stack(features).astype(np.float32)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite embeddings")
    out = ex.OUT / args.backbone / COHORT
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "global_features.npy", array)
    with (out / "samples.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "patient_id"])
        writer.writerows(enumerate(ids))
    (out / "feature_schema.json").write_text(json.dumps({
        "backbone": args.backbone, "cohort": COHORT, "sequences": list(ex.SEQUENCES), "shape": list(array.shape),
        "weights": str(ex.WEIGHTS[args.backbone].relative_to(ex.ROOT)), "weights_sha256": ex.sha256(ex.WEIGHTS[args.backbone]),
        "code_sha256": ex.sha256(Path(__file__)), "exporter_sha256": ex.sha256(Path(ex.__file__)),
        "labels_used": False, "masks_used": False}, indent=2) + "\n")
    print(json.dumps({"backbone": args.backbone, "cohort": COHORT, "shape": list(array.shape)}), flush=True)


if __name__ == "__main__":
    main()
