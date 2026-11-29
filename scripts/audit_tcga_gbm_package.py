#!/usr/bin/env python3
"""Audit the TCIA processed BraTS-TCGA-GBM package (DOI 10.7937/K9/TCIA.2017.KLXWJJ1Q, CC BY 3.0).

    python scripts/audit_tcga_gbm_package.py

Checks the archive md5 against BraTS-TCGA-GBM.sums, one pre-operative session with t1 / t1Gd / t2 / flair
per patient, and image geometry against the BraTS-TCGA-LGG package already in use (shape, spacing,
orientation). Labels, first source that has the value:
  - MGMT, IDH: data/metadata/tcga_reduced_teacher.csv (cBioPortal lgggbm_tcga_pub, the source of
    labels_tcga_lgg.csv), then genetics/TMO-NET/tcga_metadata/clinical_markers.csv (agreement on overlap
    is reported);
  - age, sex: tcga_reduced_teacher.csv, then cBioPortal gbm_tcga (TCGA GBM provisional; fetched once to
    data/metadata/cbioportal_gbm_tcga_age_sex.csv).
Omics coverage: Zenodo gex + methy parquet. Writes data/manifests/labels_tcga_gbm.csv (patient_id, age,
sex, idh, mgmt, gbm, codel as in labels_tcga_lgg.csv, plus *_source columns) and
data/manifests/tcga_gbm_audit.json. Prints counts only.
"""
import csv
import glob
import hashlib
import json
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "data/PKG - BraTS-TCGA-GBM"
ARCHIVE = PKG / "BraTS-TCGA-GBM/Pre-operative_TCGA_GBM_NIfTI_and_Segmentations.zip"
EXTRACTED = ROOT / "data/TCGA-GBM/Pre-operative_TCGA_GBM_NIfTI_and_Segmentations"
LGG = ROOT / "data/TCGA-LGG/Pre-operative_TCGA_LGG_NIfTI_and_Segmentations"
TEACHER_TABLE = ROOT / "data/metadata/tcga_reduced_teacher.csv"
MARKERS = ROOT / "genetics/TMO-NET/tcga_metadata/clinical_markers.csv"
OMICS = ROOT / "data/TCGA-TMONet-Zenodo/gex.parquet"
AGE_SEX = ROOT / "data/metadata/cbioportal_gbm_tcga_age_sex.csv"
CBIO = "https://www.cbioportal.org/api/studies/gbm_tcga/clinical-data"
MODALITIES = ("t1", "t1Gd", "t2", "flair")


def geometry(path):
    img = nib.load(path)
    return {"shape": list(img.shape), "spacing": [round(float(z), 3) for z in img.header.get_zooms()[:3]],
            "orientation": "".join(nib.aff2axcodes(img.affine))}


def age_sex_gbm_tcga():
    if not AGE_SEX.exists():
        import requests
        values = {}
        for attribute in ("AGE", "SEX"):
            r = requests.get(CBIO, params={"clinicalDataType": "PATIENT", "attributeId": attribute, "pageSize": 10000},
                             timeout=300)
            r.raise_for_status()
            for row in r.json():
                values.setdefault(row["patientId"], {})[attribute] = row["value"]
        with AGE_SEX.open("w", newline="") as handle:
            w = csv.writer(handle)
            w.writerow(["patient_id", "age", "sex"])
            for pid, v in sorted(values.items()):
                w.writerow([pid, v.get("AGE", ""), {"Male": "1", "Female": "0"}.get(v.get("SEX", ""), "")])
        (AGE_SEX.with_suffix(".json")).write_text(json.dumps({
            "source": CBIO, "attributes": ["AGE", "SEX"], "codes": {"SEX": {"Male": "1", "Female": "0"}},
            "sha256": hashlib.sha256(AGE_SEX.read_bytes()).hexdigest()}, indent=2) + "\n")
    return {r["patient_id"]: r for r in csv.DictReader(AGE_SEX.open(newline=""))}


def main():
    expected = (PKG / "BraTS-TCGA-GBM.sums").read_text().split()[0]
    md5 = hashlib.md5(ARCHIVE.read_bytes()).hexdigest()
    if md5 != expected:
        raise SystemExit(f"archive md5 {md5} != {expected}")
    lgg_ref = geometry(glob.glob(str(LGG / "*" / "*_flair.nii.gz"))[0])
    patients = sorted(p.name for p in EXTRACTED.iterdir() if p.is_dir())
    problems, geometries = [], Counter()
    for pid in patients:
        for m in MODALITIES:
            found = glob.glob(str(EXTRACTED / pid / f"*_{m}.nii.gz"))
            if len(found) != 1:
                problems.append(f"{pid}: {len(found)} {m}")
                continue
            if m in ("t1Gd", "flair"):
                geometries[json.dumps(geometry(found[0]))] += 1
    table = {r["patient_id"]: r for r in csv.DictReader(TEACHER_TABLE.open(newline=""))}
    markers = {r["patient"][:12]: r for r in csv.DictReader(MARKERS.open(newline=""))}
    fallback = age_sex_gbm_tcga()
    idh_code = {"WT": "0", "Mutant": "1"}
    omics = set(pd.read_parquet(OMICS, columns=["exp_MGMT"]).index)
    rows, checks = [], Counter()
    for pid in patients:
        r, mk, fb = table.get(pid, {}), markers.get(pid, {}), fallback.get(pid, {})
        mk_mgmt, mk_idh = mk.get("MGMT.promoter.status", ""), idh_code.get(mk.get("IDH.status", ""), "")
        for name, a, b in (("mgmt", r.get("mgmt", ""), mk_mgmt), ("idh", r.get("idh", ""), mk_idh),
                           ("sex", r.get("sex", ""), fb.get("sex", ""))):
            if a != "" and b != "":
                checks[f"{name}_compared"] += 1
                checks[f"{name}_agree"] += int(a == b)
        if r.get("age", "") != "" and fb.get("age", "") != "":
            checks["age_compared"] += 1
            checks["age_agree_within_1y"] += int(abs(float(r["age"]) - float(fb["age"])) <= 1)
        row = {"patient_id": f"TCGA-GBM:{pid}", "gbm": r.get("gbm", "") or "1", "codel": ""}
        for name, first, second, sources in (("mgmt", r.get("mgmt", ""), mk_mgmt, ("lgggbm_tcga_pub", "tmonet_markers")),
                                             ("idh", r.get("idh", ""), mk_idh, ("lgggbm_tcga_pub", "tmonet_markers")),
                                             ("age", r.get("age", ""), fb.get("age", ""), ("lgggbm_tcga_pub", "gbm_tcga")),
                                             ("sex", r.get("sex", ""), fb.get("sex", ""), ("lgggbm_tcga_pub", "gbm_tcga"))):
            row[name] = first if first != "" else second
            row[f"{name}_source"] = sources[0] if first != "" else (sources[1] if second != "" else "")
        rows.append(row)
    fields = ["patient_id", "age", "sex", "idh", "mgmt", "gbm", "codel", "mgmt_source", "idh_source", "age_source", "sex_source"]
    rows = [{k: r[k] for k in fields} for r in rows]
    out = ROOT / "data/manifests/labels_tcga_gbm.csv"
    with out.open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    labelled = [r for r in rows if r["mgmt"] in ("0", "1")]
    pid_of = lambda r: r["patient_id"].split(":", 1)[1]  # noqa: E731
    summary = {
        "archive_md5": md5, "patients": len(patients), "file_problems": problems,
        "geometry_t1Gd_flair": {k: v for k, v in geometries.items()}, "lgg_reference_geometry": lgg_ref,
        "in_label_table": sum(pid in table for pid in patients),
        "mgmt_known": len(labelled), "mgmt_methylated": sum(r["mgmt"] == "1" for r in labelled),
        "idh_of_mgmt_known": dict(Counter(r["idh"] or "missing" for r in labelled)),
        "gbm_flag": "1 for every patient (TCGA-GBM; lgggbm_tcga_pub value where present)",
        "age_sex_known_of_mgmt_known": sum(r["age"] != "" and r["sex"] != "" for r in labelled),
        "source_agreement": dict(checks),
        "mgmt_source_of_known": dict(Counter(r["mgmt_source"] for r in labelled)),
        "zenodo_omics": {"all": sum(pid in omics for pid in patients),
                         "mgmt_known": sum(pid_of(r) in omics for r in labelled)},
        "labels_file": str(out.relative_to(ROOT)),
    }
    (ROOT / "data/manifests/tcga_gbm_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
