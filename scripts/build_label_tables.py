#!/usr/bin/env python3
"""Write per-cohort label tables (patient_id, age, sex, idh, mgmt, gbm, codel).

Codes: idh 1=mutant, mgmt 1=methylated, gbm 1=GBM / 0=historical LGG, codel 1=1p/19q co-deleted,
sex 1=male. Blank means missing; nothing is imputed. GBM follows the
historical-binary-v0.2 mapping (reports/label_mapping.md). Only verified
preoperative baseline exams are kept.
"""
import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from imaging.clinical import ucsf_identity, upenn_identity
from imaging.metadata import label, read_csv, write_csv
from imaging.review import ASTRO_PAIRS, OLIGO_PAIRS

FIELDS = ["patient_id", "age", "sex", "idh", "mgmt", "gbm", "codel"]
SEX = {"M": "1", "F": "0"}


def utsw_rows(path):
    rows = []
    for r in read_csv(path, delimiter="\t"):
        diagnosis, grade, idh, codel = r["Tumor Type"], r["Tumor Grade"], r["IDH"], r["1p19Q CODEL"]
        gbm = ""
        if diagnosis == "GLIOBLASTOMA" and grade == "4" and idh == "wild type":
            gbm = "1"
        elif (diagnosis, grade) in ASTRO_PAIRS and idh == "mutated" and codel == "non co-deleted":
            gbm = "0"
        elif (diagnosis, grade) in OLIGO_PAIRS and idh == "mutated" and codel == "co-deleted":
            gbm = "0"
        rows.append({
            "patient_id": "UTSW-Glioma:" + r["Subject ID"],
            "age": r["Age at Imaging"], "sex": SEX.get(r["Sex at birth"], ""),
            "idh": {"mutated": "1", "wild type": "0"}.get(idh, ""),
            "mgmt": {"methylated": "1", "unmethylated": "0"}.get(r["MGMT"], ""),
            "gbm": gbm,
            "codel": {"co-deleted": "1", "non co-deleted": "0"}.get(codel, ""),
        })
    return rows


def ucsf_rows(path, rules):
    rows = []
    for r in read_csv(path):
        patient, status = ucsf_identity(r["ID"])
        if status != "preoperative":
            continue
        idh = "" if r["IDH"] in ("", "unknown") else ("0" if r["IDH"] == "wildtype" else "1")
        harmonized = label({
            "diagnosis_original": r["Final pathologic diagnosis (WHO 2021)"],
            "grade_original": r["WHO CNS Grade"], "classification_version": "WHO 2021",
            "idh_status": r["IDH"],
        }, rules)
        rows.append({
            "patient_id": "UCSF-PDGM:" + patient,
            "age": r["Age at MRI"], "sex": SEX.get(r["Sex"], ""), "idh": idh,
            "mgmt": {"positive": "1", "negative": "0"}.get(r["MGMT status"], ""),
            "gbm": {"GBM": "1", "historical_LGG": "0"}.get(harmonized, ""),
            # "relative co-deletion" is not a definite call and stays missing.
            "codel": {"co-deletion": "1", "intact": "0"}.get(r["1p/19q"], ""),
        })
    return rows


def upenn_rows(path):
    rows = []
    for r in read_csv(path):
        patient, status = upenn_identity(r["ID"], r["Time_since_baseline_preop"])
        if status != "preoperative":
            continue
        idh = {"Mutated": "1", "Wildtype": "0"}.get(r["IDH1"], "")
        rows.append({
            "patient_id": "UPENN-GBM:" + patient,
            "age": r["Age_at_scan_years"], "sex": SEX.get(r["Gender"], ""), "idh": idh,
            "mgmt": {"Methylated": "1", "Unmethylated": "0"}.get(r["MGMT"], ""),
            # v0.2: study-inclusion GBM is accepted only with local IDH1 Wildtype.
            "gbm": "1" if idh == "0" else "",
            "codel": "",  # not reported for UPENN-GBM
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/manifests")
    args = parser.parse_args()
    meta = ROOT / "data/metadata"
    rules = read_csv(ROOT / "configs/label_mapping.csv")
    tables = {
        "utsw": utsw_rows(meta / "UTSW_Glioma_Metadata-2-1.tsv"),
        "ucsf": ucsf_rows(meta / "UCSF-PDGM-metadata_v5.csv", rules),
        "upenn": upenn_rows(meta / "UPENN-GBM_clinical_info_v2.1.csv"),
    }
    for name, rows in tables.items():
        ids = [r["patient_id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate patient in " + name)
        write_csv(args.output_dir / f"labels_{name}.csv", rows, FIELDS)
        counts = {k: sum(r[k] == "1" for r in rows) for k in ("idh", "mgmt", "gbm", "codel")}
        known = {k: sum(r[k] != "" for r in rows) for k in ("idh", "mgmt", "gbm", "codel")}
        print(name, len(rows), "positives", counts, "known", known)


if __name__ == "__main__":
    main()
