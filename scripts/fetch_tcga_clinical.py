#!/usr/bin/env python3
"""Fetch TCGA LGG+GBM age, sex, IDH and MGMT for the reduced teacher.

Source: cBioPortal study lgggbm_tcga_pub (Ceccarelli et al., Cell 2016).
The GBM label is taken from genetics/m4_A_logits.csv (y_gbm) so that it
matches the molecular branch. No images are read.
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
API = "https://www.cbioportal.org/api/studies/lgggbm_tcga_pub/clinical-data"
ATTRIBUTES = {"AGE": "PATIENT", "SEX": "PATIENT", "IDH_STATUS": "SAMPLE", "MGMT_PROMOTER_STATUS": "SAMPLE"}
CODES = {
    "SEX": {"Male": "1", "Female": "0"},
    "IDH_STATUS": {"Mutant": "1", "WT": "0"},
    "MGMT_PROMOTER_STATUS": {"Methylated": "1", "Unmethylated": "0"},
}


def fetch(attribute, data_type):
    params = {"clinicalDataType": data_type, "attributeId": attribute, "pageSize": 10000}
    response = requests.get(API, params=params, timeout=300)
    response.raise_for_status()
    values = {}
    for row in response.json():
        if data_type == "SAMPLE" and not row["sampleId"].endswith("-01"):
            continue  # primary tumor sample only
        patient = row["patientId"]
        if patient in values and values[patient] != row["value"]:
            values[patient] = None  # conflicting values become missing
        else:
            values[patient] = row["value"]
    return values


def code(attribute, value):
    if value is None:
        return ""
    if attribute == "AGE":
        return str(float(value))
    return CODES[attribute].get(value, "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=ROOT / "genetics/m4_A_logits.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "data/metadata/tcga_reduced_teacher.csv")
    args = parser.parse_args()
    values = {attribute: fetch(attribute, kind) for attribute, kind in ATTRIBUTES.items()}
    with args.labels.open(newline="") as handle:
        gbm = {row["Case_ID"]: row["y_gbm"] for row in csv.DictReader(handle)}
    fields = ["patient_id", "age", "sex", "idh", "mgmt", "gbm"]
    rows = []
    for patient in sorted(gbm):
        rows.append({
            "patient_id": patient,
            "age": code("AGE", values["AGE"].get(patient)),
            "sex": code("SEX", values["SEX"].get(patient)),
            "idh": code("IDH_STATUS", values["IDH_STATUS"].get(patient)),
            "mgmt": code("MGMT_PROMOTER_STATUS", values["MGMT_PROMOTER_STATUS"].get(patient)),
            "gbm": gbm[patient],
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    complete = sum(all(row[k] != "" for k in fields) for row in rows)
    provenance = {
        "source": API, "study": "lgggbm_tcga_pub", "attributes": ATTRIBUTES, "codes": CODES,
        "gbm_label_source": str(args.labels.relative_to(ROOT)),
        "gbm_label_source_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "patients": len(rows), "patients_with_all_fields": complete,
    }
    args.output.with_suffix(".provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"patients": len(rows), "complete": complete}, indent=2))


if __name__ == "__main__":
    main()
