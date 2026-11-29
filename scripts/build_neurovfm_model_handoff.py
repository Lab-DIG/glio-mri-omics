#!/usr/bin/env python3
"""Build two inference-ready NeuroVFM model ZIPs without MRI or features."""
import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "external_models/full/neurovfm/pytorch_model.bin"
FULL = ROOT / "outputs/models/utsw_neurovfm_ssl_5ep_gpu_v1/latest.pt"
HISTORY = ROOT / "outputs/models/utsw_neurovfm_ssl_5ep_gpu_v1/history.json"
CONFIG = ROOT / "configs/utsw_full_neurovfm_ssl_5ep_v1.json"
LICENSE = ROOT / "external_models/full/neurovfm/LICENSE"
INFERENCE = ROOT / "scripts/infer_neurovfm_standalone.py"
ENCODER = ROOT / "src/imaging/neurovfm_ssl.py"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def make_adapted_encoder(path):
    checkpoint = torch.load(FULL, map_location="cpu", weights_only=False)
    if checkpoint.get("checkpoint_type") != "neurovfm_masked_jepa_v1" or checkpoint["epoch"] != 5 or checkpoint["global_step"] != 2500:
        raise ValueError("Full checkpoint is not the completed five-epoch run")
    if checkpoint["fingerprints"]["encoder_sha256"] != digest(ORIGINAL) or checkpoint["fingerprints"]["config_sha256"] != digest(CONFIG):
        raise ValueError("Training checkpoint provenance mismatch")
    state = {key.removeprefix("student."): value.cpu() for key, value in checkpoint["model"].items()
             if key.startswith("student.")}
    reference = torch.load(ORIGINAL, map_location="cpu", weights_only=True)
    if set(state) != set(reference) or len(state) != 136:
        raise ValueError("Adapted encoder does not match released encoder architecture")
    for key in state:
        if state[key].shape != reference[key].shape or not torch.isfinite(state[key]).all():
            raise ValueError(f"Invalid adapted encoder weight: {key}")
    torch.save(state, path)
    return {"epoch": checkpoint["epoch"], "global_step": checkpoint["global_step"]}


def readme(kind):
    adapted = kind == "adapted_5epoch"
    heading = "UTSW-adapted NeuroVFM encoder after five epochs" if adapted else "Pretrained NeuroVFM encoder baseline"
    provenance = ("The included `training/latest.pt` is the original full training checkpoint,\n"
                  "with student, EMA teacher, predictor, optimizer, and RNG state. The\n"
                  "inference file `model/pytorch_model.bin` contains its 136 student encoder\n"
                  "tensors only. Training used UTSW MRI without clinical or mask targets.\n"
                  "Final validation embeddings had mean pairwise cosine similarity 0.999263;\n"
                  "this raises a representation-collapse concern.\n" if adapted else
                  "`model/pytorch_model.bin` is the unadapted released encoder checkpoint.\n")
    return f"""# {heading}

This archive is ready for inference on 3D NIfTI MRI with Python and the
versions in `requirements.txt`. It contains model weights, the matching
PyTorch encoder and preprocessing code, a simple inference command, and
checksums. It contains no raw MRI, patient embeddings, split table, or
clinical targets.

{provenance}
Extract the ZIP, change into its top directory, and run one MRI series:

```bash
python infer.py --image /path/to/brain_t1.nii.gz --output t1_feature.json
```

For a patient vector, pass all four series:

```bash
python infer.py --t1 /path/to/brain_t1.nii.gz \\
  --t1ce /path/to/brain_t1ce.nii.gz \\
  --t2 /path/to/brain_t2.nii.gz \\
  --flair /path/to/brain_flair.nii.gz \\
  --output patient_feature.json
```

Single-series output has 768 values. Patient output concatenates T1, T1ce,
T2, and FLAIR in that order for 3,072 values. Preprocessing is RPI orientation,
2×2×4 mm resampling, at most 48×128×128 center crop, MRI percentile scaling,
and patch foreground filtering. The implementation uses ordinary PyTorch
attention and its numerical parity with upstream FlashAttention was not
measured. The five-epoch training objective was a simplified masked-feature
prediction objective, not an exact upstream Vol-JEPA continuation.

`MANIFEST.sha256` lists SHA256 values for the archive payload. The upstream
NeuroVFM MIT license is included as `LICENSE`.
"""


def build_zip(kind, weights, output, original_hash, full_hash, training):
    root_name = f"neurovfm_{kind}_model_v1"
    files = {
        "model/pytorch_model.bin": weights,
        "infer.py": INFERENCE,
        "neurovfm_ssl.py": ENCODER,
        "LICENSE": LICENSE,
    }
    if kind == "adapted_5epoch":
        files["training/latest.pt"] = FULL
        files["training/history.json"] = HISTORY
    preprocessing = {"spacing": [2.0, 2.0, 4.0], "max_shape": [48, 128, 128],
                     "patch_size": [4, 16, 16], "modality_order": ["t1", "t1ce", "t2", "flair"]}
    requirements = "torch==2.1.2\nnibabel==5.2.0\nnumpy==1.26.4\nscipy==1.11.4\n"
    hashes = {name: digest(path) for name, path in files.items()}
    generated = {
        "README.md": readme(kind).encode(),
        "preprocessing.json": (json.dumps(preprocessing, indent=2) + "\n").encode(),
        "requirements.txt": requirements.encode(),
        "MANIFEST.sha256": "".join(f"{value}  {name}\n" for name, value in sorted(hashes.items())).encode(),
        "provenance.json": (json.dumps({"schema_version": "neurovfm_model_handoff_v1", "kind": kind,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "inference_weights_sha256": hashes["model/pytorch_model.bin"],
            "released_encoder_sha256": original_hash,
            "full_training_checkpoint_sha256": full_hash if kind == "adapted_5epoch" else None,
            "training": training if kind == "adapted_5epoch" else None,
            "patient_data_included": False, "clinical_targets_included": False}, indent=2) + "\n").encode(),
    }
    temp = output.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp, "w", allowZip64=True) as z:
        for name, path in files.items():
            compression = zipfile.ZIP_STORED if path.suffix in {".bin", ".pt"} else zipfile.ZIP_DEFLATED
            z.write(path, f"{root_name}/{name}", compress_type=compression)
        for name, content in generated.items():
            z.writestr(f"{root_name}/{name}", content, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(temp) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f"Corrupt ZIP entry: {bad}")
        names = z.namelist()
        if any("features/" in name or "data/raw/" in name for name in names):
            raise ValueError("Unexpected data in model archive")
    temp.replace(output)
    return {"path": str(output), "size_bytes": output.stat().st_size,
            "sha256": digest(output), "inference_weights_sha256": hashes["model/pytorch_model.bin"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "handoff/encoders")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    original_hash = digest(ORIGINAL)
    full_hash = digest(FULL)
    adapted_weights = output_dir / "adapted_encoder_inference.bin"
    training = make_adapted_encoder(adapted_weights)
    results = [build_zip("pretrained", ORIGINAL, output_dir / "neurovfm_pretrained_model_v1.zip",
                         original_hash, full_hash, training),
               build_zip("adapted_5epoch", adapted_weights, output_dir / "neurovfm_adapted_5epoch_model_v1.zip",
                         original_hash, full_hash, training)]
    (output_dir / "handoff_archives.json").write_text(json.dumps(results, indent=2) + "\n")
    for result in results:
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
