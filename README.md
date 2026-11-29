# Glioma MRI research pipeline

Tools for MRI ingestion and quality control, self-supervised 3D encoders,
patient embedding export, molecular outcome probes, and MRI–molecular
teacher distillation. This is research code; experiment commands require
separately acquired cohort data and, where applicable, pretrained weights.

## Setup

Use Python 3.9+ in a dedicated environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests
python scripts/synthetic_smoke.py
```

The base requirements cover ingestion, volume processing and synthetic QC.
For training and statistical analyses, install compatible PyTorch and
Torchvision builds for your hardware, then install `requirements-ml.txt`.
Tests requiring optional packages may skip when those packages are absent.
The pinned base versions reflect the original workspace; use a compatible
Python version and package environment. Training scripts can additionally
require external model repositories; see `scripts/clone_backbones.sh` and
the imports in the relevant script.

## Code layout

| Path | Purpose |
| --- | --- |
| `src/imaging/` | Metadata, acquisition planning, volume processing and encoders |
| `scripts/` | Ingestion, QC, training, evaluation and packaging commands |
| `configs/` | Reusable cohort profiles and experiment settings |
| `tests/` | Synthetic and statistical regression tests |
| `web/` | Local expert review interface |
| `splits/README.md` | Patient split format and separation rules |

Run scripts from the repository root. Most command-line scripts support
`--help`; some fixed experiment drivers use paths and settings defined in
their source and should be reviewed before execution.

```bash
python scripts/imaging.py --help
python scripts/imaging.py audit
```

The acquisition command defaults to a dry-run planner. Cohort ingestion
requires reviewed metadata mappings. Prepare metadata, manifests, imaging
inventories and patient splits locally before running real experiments.
Do not interpret unavailable local inputs as a runnable public benchmark.

## Local research files and publication

`.gitignore` selects source code, tests, reusable configurations and these
instructions for publication. Patient data and labels, subject-level splits,
individual scan configurations, generated integrity records, model weights,
external repositories, exports, handoff bundles, reports, logs, caches and
working notes remain on disk and are excluded from version control.
The original detailed workspace README is preserved as `README.local.md`.

Some experiment drivers refer to excluded reports, frozen artifacts,
external model packages or local paths. Restore those dependencies in your
own workspace to reproduce those experiments. Excluded files are not
provided by cloning the public code.

To create a clean source copy using the same selection rules:

```bash
python scripts/prepare_publication.py
```

The copy is written to `outputs/publish-ready/`; an existing destination is
never overwritten. The command also writes a file and checksum manifest
beside the copy. The copy has a fresh Git repository with the selected
files staged. Review `git diff --cached` there, commit with your own Git
identity, add your chosen remote and push. This command does not contact
any remote service.
