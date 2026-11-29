#!/usr/bin/env python3
"""Regression check of the 2026-11-02 TMO-Net export's training code (tmonet_mri_distill_v2 plan, step 2).

    python scripts/verify_tmonet_export.py [--package genetics/export_20261102/tmonet]

Retrains pooled / partial / embedding on the 520 development patients (TMO-Net cohort.csv with MGMT and omics, minus
holdout.csv and the two patients in export_tmonet_targets.EXPORT_EXCLUDED; sorted order) with the package's own finetune.train (3 seeds, 7 epochs, LR 5.5e-5, as in meta.json) and compares
the seed-averaged logits with the shipped dev-only weights dev/partial/upper__pooled__embedding.pt on every
labelled GBM/LGG patient. Passes when the max absolute logit difference is <= 1e-4. The per-key refit teacher of
scripts/export_tmonet_targets.py uses the same code path, so a pass is what licenses its targets.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_tmonet_targets as et  # noqa: E402

TOLERANCE = 1e-4


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package", type=Path, default=et.ROOT / "genetics/export_20261102/tmonet")
    parser.add_argument("--gex", type=Path, default=et.ROOT / "data/TCGA-TMONet-Zenodo/gex.parquet")
    parser.add_argument("--methy", type=Path, default=et.ROOT / "data/TCGA-TMONet-Zenodo/methy.parquet")
    parser.add_argument("--out", type=Path, default=et.ROOT / "outputs/tmonet_mri_distill_v2/audit/export_reproduction.json")
    args = parser.parse_args()
    et.set_package(args.package)
    import torch
    tmm, finetune = et.package_training_code()
    labels = et.tcga_labels()
    with (et.META / "holdout.csv").open(newline="") as handle:
        holdout = {r["patient"][:12] for r in csv.DictReader(handle)}
    g, m = et.read_omics(args.gex, args.methy)
    pool = [p for p in sorted(labels) if labels[p]["mgmt"] in ("0", "1") and labels[p].get("cohort") in ("GBM", "LGG")
            and p in g.index and p in m.index and p not in et.EXPORT_EXCLUDED]
    dev = [p for p in pool if p not in holdout]
    enc, H, _ = et.lower_activations(tmm, g, m, pool)
    y = np.array([float(labels[p]["mgmt"]) for p in pool], np.float32)
    in_dev = np.array([p in set(dev) for p in pool])
    seeds, epochs, lr = (0, 1000, 2000), 7, 5.5e-5
    refit = et.fit_partial(tmm, finetune, enc, H[in_dev], y[in_dev], seeds, epochs, lr)
    shipped = []
    for st in torch.load(args.package / "dev/partial/upper__pooled__embedding.pt", map_location="cpu"):
        u = tmm.Upper(0, enc)
        u.load_state_dict({k: v for k, v in st.items() if not k.startswith("dec.")})
        shipped.append(u.eval())
    z_refit, z_shipped = et.partial_logits(refit, H), et.partial_logits(shipped, H)
    diff = float(np.max(np.abs(z_refit - z_shipped)))
    result = {"package": str(args.package), "excluded": sorted(et.EXPORT_EXCLUDED), "n_pool": len(pool), "n_dev": int(in_dev.sum()),
              "n_dev_methylated": int(y[in_dev].sum()), "seeds": list(seeds), "epochs": epochs, "lr": lr,
              "max_abs_logit_diff": diff, "tolerance": TOLERANCE, "passed": diff <= TOLERANCE,
              "device": str(finetune.DEV)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
