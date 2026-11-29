#!/usr/bin/env python3
"""Export T1ce + FLAIR embeddings from the version-2 backbones (reports/mgmt_plan.md).

    python scripts/export_t1ce_flair.py --backbone resnet_ssl --cohort utsw

Backbones:
  resnet_ssl           2-channel ResNet18-VICReg trained on the dev train split (512-d)
  resnet_untrained     seed-42 untrained 2-channel ResNet18 (512-d)
  neurovfm_adapted     NeuroVFM after limited T1ce/FLAIR adaptation (2 x 768 = 1,536-d)
  neurovfm_pretrained  original NeuroVFM weights (1,536-d)
Inference only: no labels, masks or weight updates. Every patient in the cohort's
label table is embedded (the table supplies the patient list only).
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from export_external_embeddings import image_paths  # noqa: E402
from imaging.neurovfm_ssl import load_encoder  # noqa: E402
from imaging.neurovfm_ssl import preprocess as neurovfm_preprocess  # noqa: E402
from imaging.ssl_t1ce_flair import SEQUENCES, ResNet18VICRegPair, preprocess_pair  # noqa: E402

MODELS = ROOT / "outputs/models"
WEIGHTS = {
    "resnet_ssl": MODELS / "mgmt_t1ce_flair_resnet18_vicreg/encoder_final.pt",
    "resnet_untrained": MODELS / "mgmt_t1ce_flair_resnet18_vicreg/encoder_untrained_seed42.pt",
    "neurovfm_adapted": MODELS / "mgmt_t1ce_flair_neurovfm/student_final.bin",
    "neurovfm_pretrained": ROOT / "external_models/full/neurovfm/pytorch_model.bin",
}
RESNET_CONFIG = ROOT / "configs/mgmt_t1ce_flair_resnet18_vicreg.json"
NEUROVFM_CONFIG = ROOT / "configs/mgmt_t1ce_flair_neurovfm.json"
OUT = ROOT / "outputs/features/mgmt_t1ce_flair"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Cases(Dataset):
    def __init__(self, cases, family, config):
        self.cases, self.family, self.config = cases, family, config

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, i):
        paths = self.cases[i]["paths"]
        if self.family == "resnet":
            return i, preprocess_pair(paths, self.config["input_size"])
        return i, [neurovfm_preprocess(paths[s], self.config["spacing"], self.config["max_shape"]) for s in SEQUENCES]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", choices=sorted(WEIGHTS), required=True)
    parser.add_argument("--cohort", choices=("utsw", "upenn", "ucsf"), required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    family = "resnet" if args.backbone.startswith("resnet") else "neurovfm"
    config = json.loads((RESNET_CONFIG if family == "resnet" else NEUROVFM_CONFIG).read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if family == "resnet":
        model = ResNet18VICRegPair()
        model.encoder.load_state_dict(torch.load(WEIGHTS[args.backbone], map_location="cpu", weights_only=True), strict=True)
    else:
        model = load_encoder(WEIGHTS[args.backbone])
    model.to(device).eval()

    with (ROOT / f"data/manifests/labels_{args.cohort}.csv").open(newline="") as handle:
        ids = [r["patient_id"] for r in csv.DictReader(handle)]
    cases = []
    for pid in ids:
        paths = image_paths(args.cohort, pid)
        if paths is None:
            raise ValueError(f"Missing images for {pid}")
        cases.append({"patient_id": pid, "paths": {s: paths[s] for s in SEQUENCES}})
    features = [None] * len(cases)
    with torch.inference_mode():
        for i, item in DataLoader(Cases(cases, family, config), batch_size=None, num_workers=args.workers):
            if family == "resnet":
                features[i] = model.encode(item.unsqueeze(0).to(device))[0].squeeze(0).float().cpu().numpy()
            else:
                features[i] = torch.cat([model(t.to(device), c.to(device)).float().mean(0) for t, c in item]).cpu().numpy()
    array = np.stack(features).astype(np.float32)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite embeddings")
    out = OUT / args.backbone / args.cohort
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "global_features.npy", array)
    with (out / "samples.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "patient_id"])
        writer.writerows(enumerate(ids))
    (out / "feature_schema.json").write_text(json.dumps({
        "backbone": args.backbone, "cohort": args.cohort, "sequences": list(SEQUENCES), "shape": list(array.shape),
        "weights": str(WEIGHTS[args.backbone].relative_to(ROOT)), "weights_sha256": sha256(WEIGHTS[args.backbone]),
        "code_sha256": sha256(Path(__file__)), "labels_used": False, "masks_used": False}, indent=2) + "\n")
    print(json.dumps({"backbone": args.backbone, "cohort": args.cohort, "shape": list(array.shape)}), flush=True)


if __name__ == "__main__":
    main()
