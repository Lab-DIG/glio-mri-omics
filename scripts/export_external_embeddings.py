#!/usr/bin/env python3
"""Export frozen handoff-encoder embeddings for any approved cohort.

Supports the ResNet-18/VICReg and conv-autoencoder handoffs (512/256-d) and
both NeuroVFM handoffs (4 x 768 = 3,072-d). BraT handoffs are refused: they are
BraTS-pretrained and UCSF-PDGM / UPENN-GBM are in BraTS 2021.

Inference only: no labels, no masks, no weight updates. Unlike the training-side
exporters this does not require the UTSW training inventory, so it can embed
UCSF-PDGM and UPENN-GBM. Each handoff ZIP is checked against
handoff/encoders/SHA256SUMS.txt. The repository code that runs inference must be
identical (at the syntax-tree level) to the code bundled in the ZIP: the
preprocessing and model entry points plus every module-level definition, import
and constant they reach, and the bundled volumes.py. Edits elsewhere in the
module (for example a cohort whitelist) do not change embeddings; they are
allowed and listed in feature_schema.json.
"""
import argparse
import ast
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from imaging import neurovfm_ssl, ssl_baselines
from imaging.metadata import read_csv

HANDOFF = ROOT / "handoff/encoders"
MODALITIES = ("t1", "t1ce", "t2", "flair")
# Functions that run during inference, per handoff family (see prepare/encode/load_handoff).
INFERENCE_ENTRY_POINTS = {"ssl_baseline": ("preprocess", "make_model"), "neurovfm": ("preprocess", "load_encoder")}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def top_level_definitions(source):
    """Module-level name -> AST dump (functions, classes, imports, assignments); formatting and comments ignored."""
    definitions = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names = [node.name]
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [(a.asname or a.name).split(".")[0] for a in node.names]
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]
        else:
            continue
        for name in names:
            definitions[name] = (node, ast.dump(node))
    return definitions


def compare_inference_code(bundled, repo, entry_points):
    """Raise if any definition reachable from the entry points differs; return names that differ elsewhere."""
    old, new = top_level_definitions(bundled), top_level_definitions(repo)
    reached, todo = set(), list(entry_points)
    while todo:
        name = todo.pop()
        if name in reached or name not in old:
            continue
        reached.add(name)
        todo += [n.id for n in ast.walk(old[name][0]) if isinstance(n, ast.Name)]
    changed = sorted(n for n in reached if n not in new or new[n][1] != old[n][1])
    if changed:
        raise ValueError("Inference code differs from the handoff bundle: " + ", ".join(changed))
    return sorted(n for n in set(old) | set(new) if n not in reached and old.get(n, (None, None))[1] != new.get(n, (None, None))[1])


def image_paths(cohort, patient_id):
    """Four structural sequences in t1, t1ce, t2, flair order, or None if absent."""
    source = patient_id.split(":", 1)[1]
    if cohort == "utsw":
        folder = ROOT / "data/raw/UTSW-Glioma-v1" / source
        paths = {m: folder / f"brain_{m}.nii.gz" for m in MODALITIES}
    elif cohort == "ucsf":
        folder = ROOT / "data/UCSF-PDGM" / f"{source}_nifti"
        names = {"t1": "T1", "t1ce": "T1c", "t2": "T2", "flair": "FLAIR"}
        paths = {m: folder / f"{source}_{n}.nii.gz" for m, n in names.items()}
    else:
        exam = source + "_11"
        names = {"t1": "T1", "t1ce": "T1GD", "t2": "T2", "flair": "FLAIR"}
        folders = [ROOT / "data/UPENN-GBM/NIfTI-files/images_structural" / exam, ROOT / "data/UPENN-GBM" / exam]
        folder = next((f for f in folders if f.is_dir()), folders[0])
        paths = {m: folder / f"{exam}_{n}.nii.gz" for m, n in names.items()}
    if not all(p.is_file() for p in paths.values()):
        return None
    return {m: str(p) for m, p in paths.items()}


def load_handoff(name):
    """Return (family, model, preprocessing config, provenance) for a verified handoff ZIP."""
    if "brat" in name.lower():
        raise ValueError("BraT handoffs are BraTS-pretrained; not used for these cohorts")
    archive = HANDOFF / f"{name}.zip"
    expected = dict(reversed(line.split()) for line in (HANDOFF / "SHA256SUMS.txt").read_text().splitlines() if line.strip())
    archive_sha = sha256(archive.read_bytes())
    if expected.get(archive.name) != archive_sha:
        raise ValueError("Handoff ZIP checksum mismatch: " + archive.name)
    with zipfile.ZipFile(archive) as z:
        files = set(z.namelist())
        if f"{name}/neurovfm_ssl.py" in files:
            family, code, repo_code = "neurovfm", z.read(f"{name}/neurovfm_ssl.py"), ROOT / "src/imaging/neurovfm_ssl.py"
            config = json.loads(z.read(f"{name}/preprocessing.json"))
            weights = z.read(f"{name}/model/pytorch_model.bin")
            model = neurovfm_ssl.load_encoder(io.BytesIO(weights))
            details = {"model": "neurovfm_encoder", "checkpoint_epoch": None,
                       "feature_method": "mean of foreground patch tokens per series; four series concatenated"}
        else:
            family, code, repo_code = "ssl_baseline", z.read(f"{name}/src/imaging/ssl_baselines.py"), ROOT / "src/imaging/ssl_baselines.py"
            # preprocess() loads volumes through imaging.volumes.load_case; that module must be unchanged too.
            if ast.dump(ast.parse(z.read(f"{name}/src/imaging/volumes.py"))) != \
                    ast.dump(ast.parse((ROOT / "src/imaging/volumes.py").read_text())):
                raise ValueError("src/imaging/volumes.py differs from the handoff bundle")
            metadata = json.loads(z.read(f"{name}/metadata.json"))
            config = {"input_shape": metadata["input_shape"]}
            weights = z.read(f"{name}/encoder.pt")
            model = ssl_baselines.make_model(metadata["model"])
            model.encoder.load_state_dict(torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True), strict=True)
            details = {"model": metadata["model"], "checkpoint_epoch": metadata.get("checkpoint_epoch"),
                       "feature_method": metadata.get("feature_method")}
    other_changes = compare_inference_code(code.decode(), repo_code.read_text(), INFERENCE_ENTRY_POINTS[family])
    provenance = {**details, "family": family, "handoff_zip_sha256": archive_sha,
                  "encoder_weights_sha256": sha256(weights), "preprocessing": config,
                  "preprocessing_code_sha256": sha256(code),
                  "repo_code_sha256": sha256(repo_code.read_bytes()),
                  "inference_code_check": "repository inference definitions AST-identical to the handoff bundle",
                  "repo_changes_outside_inference": other_changes}
    return family, model.eval(), config, provenance


def prepare(family, config, paths):
    """CPU preprocessing for one patient (runs in DataLoader workers)."""
    if family == "neurovfm":
        return [neurovfm_ssl.preprocess(paths[m], config["spacing"], config["max_shape"]) for m in MODALITIES]
    return ssl_baselines.preprocess(paths, config["input_shape"][1:])


def encode(family, model, prepared, device):
    """GPU encoding for one patient -> 1-D float32 vector."""
    if family == "neurovfm":
        series = [model(tokens.to(device), coords.to(device)).float().mean(0) for tokens, coords in prepared]
        return torch.cat(series).cpu().numpy()
    feature, _ = model.encode(prepared.unsqueeze(0).to(device))
    return feature.squeeze(0).float().cpu().numpy()


class Cases(Dataset):
    """Preprocess one patient per item; failures are reported, not raised."""

    def __init__(self, cases, family, config):
        self.cases, self.family, self.config = cases, family, config

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        try:
            return index, prepare(self.family, self.config, self.cases[index]["paths"]), ""
        except ValueError as error:
            return index, None, str(error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", default="utsw_resnet18_vicreg_epoch5")
    parser.add_argument("--cohort", choices=("utsw", "ucsf", "upenn"), required=True)
    parser.add_argument("--labels", type=Path, help="Patient list; default data/manifests/labels_<cohort>.csv")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/features/compare_arms")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-patients", type=int, help="Smoke check only; output is marked partial")
    args = parser.parse_args()
    labels = args.labels or ROOT / f"data/manifests/labels_{args.cohort}.csv"
    family, model, config, provenance = load_handoff(args.encoder)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    cases, skipped = [], []
    for row in read_csv(labels):
        paths = image_paths(args.cohort, row["patient_id"])
        if paths is None:
            skipped.append({"patient_id": row["patient_id"], "reason": "missing structural image"})
        else:
            cases.append({"patient_id": row["patient_id"], "paths": paths})
    if args.max_patients:
        cases = cases[:args.max_patients]
    loader = DataLoader(Cases(cases, family, config), batch_size=None, num_workers=args.workers)
    features, kept = [], []
    with torch.inference_mode():
        for index, prepared, error in loader:
            if prepared is None:
                skipped.append({"patient_id": cases[index]["patient_id"], "reason": error})
                continue
            features.append(encode(family, model, prepared, device))
            kept.append(cases[index])
    if not kept:
        raise ValueError("No patients could be embedded")
    array = np.stack(features).astype(np.float32)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite embeddings")

    output = args.output_root / args.encoder / args.cohort
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "global_features.npy", array)
    with (output / "samples.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row", "cohort", "patient_id"])
        writer.writeheader()
        for index, case in enumerate(kept):
            writer.writerow({"row": index, "cohort": args.cohort, "patient_id": case["patient_id"]})
    with (output / "skipped.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["patient_id", "reason"])
        writer.writeheader()
        writer.writerows(skipped)
    schema = {
        "encoder": args.encoder, "cohort": args.cohort, **provenance, "modality_order": list(MODALITIES),
        "labels_file": str(labels), "global_features": {"file": "global_features.npy", "shape": list(array.shape)},
        "patients_embedded": len(kept), "patients_skipped": len(skipped), "partial_export": bool(args.max_patients),
        "clinical_targets_used": False, "masks_used": False, "weights_updated": False,
    }
    (output / "feature_schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    print(json.dumps({"encoder": args.encoder, "cohort": args.cohort, "embedded": len(kept),
                      "skipped": len(skipped), "shape": list(array.shape)}, indent=2))


if __name__ == "__main__":
    main()
