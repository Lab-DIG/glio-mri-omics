#!/usr/bin/env python3
"""Pairing, target-probe and teacher-package audit for TMO-Net -> MRI distillation
(tmonet_mri_distillation_plan.md sections 1-2).

    python scripts/audit_tmonet_pairs.py [--omics-dir DIR]

Writes outputs/tmonet_mri_distill_v1/audit/{pairs.csv,audit.json}. Reads MRI
availability, the development split and labels for the MRI cohorts (development
patients only for MGMT counts), the TMO-Net package metadata and weights shapes, and
the TCGA case list of the genetics branch (genetics/m4_A_logits.csv, Case_ID only).
Omics matrices are looked for in --omics-dir as gex.* / methy.* tables indexed by
TCGA patient; when absent, omics availability is recorded as unknown, not assumed.

v2 (tmonet_mri_distill_v2 plan, step 3):
    python scripts/audit_tmonet_pairs.py --v2 --include-tcga-gbm --package genetics/export_20261102/tmonet \
        --out outputs/tmonet_mri_distill_v2
counts the student-training universe of scripts/train_mri_distillation.py (483 development patients plus the
training-only TCGA-GBM patients) against the TMO-Net Zenodo gex / methy tables and the teacher pool of
scripts/export_tmonet_targets.py, and writes <out>/audit/{pairs_v2.csv,audit.json}.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mgmt_finetune as ft  # noqa: E402

ROOT = ft.ROOT
PACKAGE = ROOT / "genetics/TMO-NET"
OUT = ROOT / "outputs/tmonet_mri_distill_v1/audit"
# MGMT promoter / CpG-island probes on the 450K array, incl. the MGMT-STP27 pair (cg12434587, cg12981137).
MGMT_PROBES = ("cg12434587", "cg12981137", "cg02941816", "cg02330106", "cg01341123", "cg02022136", "cg25946389",
               "cg26201213", "cg23998405", "cg00618725", "cg14194875", "cg12575438", "cg02802904", "cg05068430")


def omics_ids(directory):
    """TCGA patient ids (12 characters) with gex and methy rows, or None if no tables were given."""
    if directory is None:
        return None
    found = {}
    for kind in ("gex", "methy"):
        files = sorted(Path(directory).glob(f"{kind}.*"))
        if not files:
            return None
        with open(files[0], newline="") as handle:
            reader = csv.reader(handle, delimiter="\t" if files[0].suffix in (".tsv", ".txt") else ",")
            next(reader)
            found[kind] = {row[0][:12] for row in reader}
    return found["gex"] & found["methy"]


def teacher_package():
    import joblib
    import torch
    features = json.loads((PACKAGE / "encoder/features.json").read_text())
    meta = json.loads((PACKAGE / "meta.json").read_text())
    state = torch.load(PACKAGE / "encoder/tmonet_encoder_frozen.pt", map_location="cpu", weights_only=True)
    input_dims = sorted({(k.split(".")[1], int(v.shape[1])) for k, v in state.items()
                         if k.endswith("FeatureEncoder.0.linear_layer.weight")})
    probes = {}
    for path in sorted((PACKAGE / "frozen").glob("*.joblib")):
        pipe = joblib.load(path)
        probes[path.stem] = {"steps": [s[0] for s in pipe.steps], "n_features_in": int(pipe.n_features_in_),
                             "classes": [int(c) for c in pipe.classes_]}
    methy = set(features["methy"])
    return {
        "inputs": {"gex": len(features["gex"]), "methy": len(features["methy"]), "m3_columns": features["m3_columns"]},
        "meta": meta,
        "encoder_modalities_in_weights": [{"modality_index": int(m), "input_dim": d} for m, d in input_dims],
        "encoder_note": "weights hold 4 input modalities (dims above); the package uses gex (6,016) and methy (6,607) only; "
                        "how the 256-d embedding is formed from the encoder outputs is not documented in the package",
        "frozen_probes": probes,
        "positive_class": "probes expose classes [0, 1]; 1 = methylated (confirmed by code/train_mgmt.py)",
        "mgmt_probe_audit": {"checked": list(MGMT_PROBES), "present_in_methy_inputs": [p for p in MGMT_PROBES if p in methy],
                             "exp_MGMT_in_gex_inputs": "exp_MGMT" in features["gex"],
                             "note": "no MGMT promoter / STP27 probe is an input, so no target-defining measurement enters "
                                     "the teacher; MGMT expression is a downstream correlate of methylation, not part of "
                                     "the label definition, and is kept (sensitivity arm: teacher without exp_MGMT)"},
        "package_code": {"teacher.py / tmonet_model.py present": (PACKAGE / "code/teacher.py").exists(),
                         "embedding": "256 = 4 x 64 latents (gex, methy, and mut / cna from the product of experts of gex + "
                                      "methy); checked deterministic (no dependence on the unloaded share_encoder)",
                         "positive_class": "1 = MGMT methylated (code/train_mgmt.py)",
                         "labels": "tcga_metadata/clinical_markers.csv MGMT.promoter.status (932 patients)",
                         "lifelines": "imported by third_party loss code only; stubbed when absent"},
        "missing_for_inference": [x for x, ok in (
            ("TMO-Net package code", (PACKAGE / "code/tmonet_model.py").exists()),
            ("TCGA gex + methy tables (parquet, features.json columns, TMO-Net Zenodo units)",
             any((ROOT / "data").glob("**/*gex*.parquet")))) if not ok],
    }


def audit_v2(args):
    import pandas as pd
    import export_tmonet_targets as et
    import train_mri_distillation as tm
    et.set_package(args.package)
    out = args.out / "audit"
    out.mkdir(parents=True, exist_ok=True)
    rows = tm.development_rows()
    n_dev = len(rows)
    rows += tm.extra_rows(["tcga_gbm"] if args.include_tcga_gbm else [])
    omics = set(pd.read_parquet(args.gex, columns=[]).index) & set(pd.read_parquet(args.methy, columns=[]).index)
    labels = et.tcga_labels()
    with (et.META / "holdout.csv").open(newline="") as handle:
        holdout = {r["patient"][:12] for r in csv.DictReader(handle)}
    table = []
    for n, r in enumerate(rows):
        tcga = r["patient_id"].split(":", 1)[1][:12] if r["patient_id"].startswith(et.PAIRED_PREFIXES) else ""
        table.append({"patient_id": r["patient_id"], "cohort": r["cohort"], "role": "development" if n < n_dev else "train_extra",
                      "mgmt": r["mgmt"], "idh": r["idh"], "tcga_patient": tcga, "omics": int(tcga in omics),
                      "tmonet_mgmt": labels.get(tcga, {}).get("mgmt", "") if tcga else "",
                      "in_tmonet_holdout": int(tcga in holdout), "export_excluded": int(tcga in et.EXPORT_EXCLUDED)})
    with (out / "pairs_v2.csv").open("w", newline="") as handle:
        w = csv.DictWriter(handle, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    paired = [t for t in table if t["omics"]]

    def counts(ts):
        return {"n": len(ts), "methylated": sum(t["mgmt"] == 1 for t in ts), "unmethylated": sum(t["mgmt"] == 0 for t in ts),
                "idh_mutant": sum(t["idh"] == "1" for t in ts), "idh_wildtype": sum(t["idh"] == "0" for t in ts),
                "idh_unknown": sum(t["idh"] not in ("0", "1") for t in ts)}
    with et.ft_split() as handle:
        not_dev = {r["patient_id"].split(":", 1)[1][:12] for r in csv.DictReader(handle)
                   if r["cohort"] == "tcga_lgg" and r["split"] not in ("train", "validation")}
    pool = [p for p in labels if labels[p]["mgmt"] in ("0", "1") and labels[p].get("cohort") in ("GBM", "LGG")
            and p in omics and p not in not_dev and p not in et.EXPORT_EXCLUDED]
    summary = {
        "universe": {"development": n_dev, "train_extra": len(rows) - n_dev,
                     "by_cohort": dict(Counter(t["cohort"] for t in table))},
        "paired_with_omics": {"total": counts(paired),
                              "by_cohort": {c: counts([t for t in paired if t["cohort"] == c])
                                            for c in sorted({t["cohort"] for t in paired})}},
        "paired_share_of_training_universe": round(len(paired) / len(rows), 4),
        "mri_vs_tmonet_mgmt_agreement": {"compared": sum(t["tmonet_mgmt"] in ("0", "1") for t in paired),
                                         "agree": sum(t["tmonet_mgmt"] == str(t["mgmt"]) for t in paired)},
        "paired_in_tmonet_holdout": sum(t["in_tmonet_holdout"] for t in paired),
        "paired_export_excluded": sum(t["export_excluded"] for t in paired),
        "teacher_pool": {"pooled_labelled_with_omics_minus_mri_test_split_minus_export_excluded": len(pool),
                         "methylated": sum(labels[p]["mgmt"] == "1" for p in pool),
                         "by_cohort": dict(Counter(labels[p]["cohort"] for p in pool)),
                         "mri_test_split_excluded": len(not_dev), "export_excluded": sorted(et.EXPORT_EXCLUDED)},
        "scoring": "train_extra patients only ever train; the primary metric is computed on UTSW + UPenn development "
                   "patients, so no TCGA patient is scored in the primary metric",
        "package": str(et.PACKAGE), "omics_tables": [str(args.gex), str(args.methy)],
    }
    (out / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--omics-dir", type=Path)
    parser.add_argument("--v2", action="store_true")
    parser.add_argument("--include-tcga-gbm", action="store_true")
    parser.add_argument("--package", type=Path, default=ROOT / "genetics/export_20261102/tmonet")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/tmonet_mri_distill_v2")
    parser.add_argument("--gex", type=Path, default=ROOT / "data/TCGA-TMONet-Zenodo/gex.parquet")
    parser.add_argument("--methy", type=Path, default=ROOT / "data/TCGA-TMONet-Zenodo/methy.parquet")
    args = parser.parse_args()
    if args.v2:
        return audit_v2(args)
    OUT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "genetics/m4_A_logits.csv").open(newline="") as handle:
        molecular = {r["Case_ID"]: r["y_gbm"] for r in csv.DictReader(handle)}  # TCGA case list and GBM flag only
    with_omics = omics_ids(args.omics_dir)
    tables = {c: {r["patient_id"]: r for r in csv.DictReader(p.open(newline=""))} for c, p in ft.LABELS.items()}
    split = {r["patient_id"]: r for r in csv.DictReader(ft.SPLIT.open(newline=""))}
    rows = []
    for cohort, table in tables.items():
        for pid, label in table.items():
            s = split.get(pid, {})
            tcga = pid.split(":", 1)[1][:12] if cohort == "tcga_lgg" else ""
            dev = s.get("split") in ("train", "validation")
            rows.append({
                "patient_id": pid, "cohort": cohort, "tcga_patient": tcga, "dev_split": s.get("split", ""),
                "mri_t1ce_flair": int(_has_mri(cohort, pid)),
                "in_tcga_molecular_cohort": int(tcga in molecular) if tcga else 0,
                "molecular_scheme": ("GBM" if molecular.get(tcga) == "1" else "LGG") if tcga in molecular else "",
                "omics_gex_methy": "" if with_omics is None or not tcga else int(tcga in with_omics),
                # Labels for development patients only (the development test was opened once already; not used here).
                "mgmt": label["mgmt"] if dev else "", "idh": label["idh"] if dev else ""})
    fields = list(rows[0])
    with (OUT / "pairs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    paired = [r for r in rows if r["in_tcga_molecular_cohort"] and r["mri_t1ce_flair"]]
    dev_paired = [r for r in paired if r["dev_split"] in ("train", "validation") and r["mgmt"] != ""]
    summary = {
        "mri_patients_by_cohort": dict(Counter(r["cohort"] for r in rows if r["mri_t1ce_flair"])),
        "paired_mri_molecular": {"total": len(paired), "by_scheme": dict(Counter(r["molecular_scheme"] for r in paired)),
                                 "by_split": dict(Counter(r["dev_split"] for r in paired))},
        "paired_development_mgmt": {"n": len(dev_paired), "methylated": sum(r["mgmt"] == "1" for r in dev_paired),
                                    "unmethylated": sum(r["mgmt"] == "0" for r in dev_paired),
                                    "idh_mutant": sum(r["idh"] == "1" for r in dev_paired),
                                    "idh_wildtype": sum(r["idh"] == "0" for r in dev_paired)},
        "gbm_pairs": sum(r["molecular_scheme"] == "GBM" for r in paired),
        "omics_matrices": "not on disk; pairing is by TCGA case list (genetics/m4_A_logits.csv) and must be confirmed "
                          "against the gex/methy tables" if with_omics is None else f"{len(with_omics)} patients with gex + methy",
        "population_decision": {
            "primary_population": "all labelled development patients (IDH-mutant not excluded)",
            "reason": "only LGG pairs exist; with IDH-mutant patients excluded only about 6 paired development patients "
                      "remain (about 1% of training), so distillation is studied on all patients and S0 uses the same "
                      "population",
            "teacher_scheme_primary": "pooled (paired patients are TCGA-LGG; LGG teacher as secondary)",
            "feature_set_primary": "embedding (markers later, with a marker-only control)",
            "decided_before_any_transfer_result": True},
        "teacher_package": teacher_package(),
    }
    (OUT / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "teacher_package"}, indent=2))


def _has_mri(cohort, pid):
    try:
        ft.paths_for(cohort, pid)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    main()
