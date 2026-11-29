#!/usr/bin/env python3
"""Build an axial FLAIR contact sheet for the processed TCGA-LGG cohort."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "data/manifests/tcga_lgg_cases.csv"
BASE = ROOT / "data/TCGA-LGG/Pre-operative_TCGA_LGG_NIfTI_and_Segmentations"
OUTPUT = ROOT / "reports/tcga_lgg_axial_contact_sheet.png"


def main():
    with CASES.open(newline="") as stream:
        cases = list(csv.DictReader(stream))
    if len(cases) != 65:
        raise ValueError("Expected 65 audited TCGA-LGG cases")
    columns = 7
    rows = (len(cases) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(18, 2.75 * rows), dpi=130)
    for axis, case in zip(axes.flat, cases):
        folder = BASE / case["source_patient_id"]
        flair = next(folder.glob("*_flair.nii.gz"))
        manual = list(folder.glob("*_GlistrBoost_ManuallyCorrected.nii.gz"))
        mask = manual[0] if manual else next(folder.glob("*_GlistrBoost.nii.gz"))
        image = nib.load(str(flair)).get_fdata(dtype=np.float32)
        labels = nib.load(str(mask)).get_fdata(dtype=np.float32)
        slice_index = int(np.argmax(np.count_nonzero(labels > 0, axis=(0, 1))))
        plane = image[:, :, slice_index]
        support = plane > 0
        high = float(np.percentile(plane[support], 99.5)) if support.any() else 1.0
        axis.imshow(plane.T, origin="lower", cmap="gray", vmin=0, vmax=max(high, 1e-6))
        axis.contour((labels[:, :, slice_index] > 0).T, levels=[0.5], colors=["#ffb000"], linewidths=0.7)
        axis.set_title(f"{case['source_patient_id']}  z={slice_index}", fontsize=8)
        axis.set_axis_off()
    for axis in list(axes.flat)[len(cases):]:
        axis.set_axis_off()
    fig.suptitle("TCGA-LGG: axial FLAIR at largest tumor mask area — visual QC pending", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT)
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
