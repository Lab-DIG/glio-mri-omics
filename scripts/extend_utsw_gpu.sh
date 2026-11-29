#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
MONAI_PYTHON=/home/badboy-005/anaconda3/envs/monai/bin/python
extra_epochs=${1:-1}
if [[ ! "$extra_epochs" =~ ^[1-9][0-9]*$ ]]; then
  echo "Usage: bash scripts/extend_utsw_gpu.sh [positive number of extra epochs]" >&2
  exit 2
fi

resnet_output=outputs/models/utsw_resnet18_vicreg_gpu_v1
autoencoder_output=outputs/models/utsw_conv_autoencoder_gpu_v1

# Finish the initial GPU launcher before extending either checkpoint.
"$MONAI_PYTHON" - "$resnet_output" "$autoencoder_output" <<'PY'
import json
import sys
from pathlib import Path

for name in sys.argv[1:]:
    output = Path(name)
    history = output / "history.json"
    checkpoint = output / "latest.pt"
    if not history.exists() or not checkpoint.exists():
        raise SystemExit(f"{name}: initial GPU epoch has not finished; wait for scripts/run_utsw_gpu.sh")
    if json.loads(history.read_text()).get("status") != "complete":
        raise SystemExit(f"{name}: current GPU run is still in progress")
PY

nvidia-smi -L
"$MONAI_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0))'

"$MONAI_PYTHON" scripts/continue_ssl_gpu.py \
  --config configs/utsw_full_resnet18_vicreg_v1.json \
  --split-file splits/utsw_full_v1.csv \
  --inventory data/manifests/utsw_full_imaging_inventory.csv \
  --checkpoint "$resnet_output/latest.pt" \
  --output "$resnet_output" \
  --extra-epochs "$extra_epochs" --allow-automated-qc

"$MONAI_PYTHON" scripts/continue_ssl_gpu.py \
  --config configs/utsw_full_conv_autoencoder_v1.json \
  --split-file splits/utsw_full_v1.csv \
  --inventory data/manifests/utsw_full_imaging_inventory.csv \
  --checkpoint "$autoencoder_output/latest.pt" \
  --output "$autoencoder_output" \
  --extra-epochs "$extra_epochs" --allow-automated-qc
