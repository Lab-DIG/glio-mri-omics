#!/usr/bin/env python3
"""TMO-Net omics inputs from Zenodo 11258239 (TCGA_PanCancer_Dataset.zip) as parquet tables.

    python scripts/convert_tmonet_zenodo.py

Reads the expression and methylation CSVs straight from data/TCGA-TMONet-Zenodo/TCGA_PanCancer_Dataset.zip
(md5 checked against MD5SUM.txt), keeps the columns of genetics/TMO-NET/encoder/features.json in that order
(the 10 extra methylation probes, incl. the MGMT-STP27 pair, are dropped), maps sample ids
TCGA.02.0047.01 -> TCGA-02-0047 and writes data/TCGA-TMONet-Zenodo/{gex,methy}.parquet plus provenance.json.
Values are left in Zenodo units. Refuses missing feature columns, missing values or duplicate patients.
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/TCGA-TMONet-Zenodo"
ZIP = DATA / "TCGA_PanCancer_Dataset.zip"
FEATURES = ROOT / "genetics/TMO-NET/encoder/features.json"
TABLES = {"gex": "TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Expression_230109.csv",
          "methy": "TCGA_PanCancer_Dataset/TCGA_PanCancerAtlas_Methylation_230109.csv"}


def patient(sample):
    return str(sample).replace(".", "-")[:12]


def main():
    md5 = hashlib.md5(ZIP.read_bytes()).hexdigest()
    expected = (DATA / "MD5SUM.txt").read_text().split()[0]
    if md5 != expected:
        raise SystemExit(f"{ZIP} md5 {md5} != {expected}")
    features = json.loads(FEATURES.read_text())
    provenance = {"source": "https://zenodo.org/records/11258239 TCGA_PanCancer_Dataset.zip", "zip_md5": md5}
    with zipfile.ZipFile(ZIP) as z:
        for kind, member in TABLES.items():
            with z.open(member) as handle:
                df = pd.read_csv(handle, index_col=0)
            missing = sorted(set(features[kind]) - set(df.columns))
            if missing:
                raise SystemExit(f"{kind}: {len(missing)} features.json columns missing, e.g. {missing[:5]}")
            dropped = sorted(set(df.columns) - set(features[kind]))
            samples = df.index.astype(str)
            df = df[features[kind]].astype("float32")
            df.index = [patient(s) for s in samples]
            df.index.name = "patient"
            if df.index.duplicated().any():
                raise SystemExit(f"{kind}: duplicate patients {list(df.index[df.index.duplicated()][:5])}")
            if df.isna().any().any():
                raise SystemExit(f"{kind}: missing values")
            out = DATA / f"{kind}.parquet"
            df.to_parquet(out)
            provenance[kind] = {"member": member, "patients": len(df), "features": df.shape[1],
                                "dropped_columns": dropped, "sample_types": dict(pd.Series([s[-2:] for s in samples]).value_counts()),
                                "min": float(df.values.min()), "max": float(df.values.max()),
                                "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
            print(kind, provenance[kind]["patients"], provenance[kind]["features"], "dropped", dropped, flush=True)
    for kind in TABLES:
        provenance[kind]["sample_types"] = {k: int(v) for k, v in provenance[kind]["sample_types"].items()}
    (DATA / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    sys.exit(main())
