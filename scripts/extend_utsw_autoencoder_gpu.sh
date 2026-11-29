#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
MONAI_PYTHON=/home/badboy-005/anaconda3/envs/monai/bin/python
output=outputs/models/utsw_conv_autoencoder_gpu_v1
extra_epochs=${1:-1}
if [[ ! "$extra_epochs" =~ ^[1-9][0-9]*$ ]]; then
  echo "Usage: bash scripts/extend_utsw_autoencoder_gpu.sh [positive number of extra epochs]" >&2
  exit 2
fi

checkpoint_epoch=$("$MONAI_PYTHON" - "$output" <<'PY'
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
history = output / "history.json"
checkpoint = output / "latest.pt"
if not history.exists() or not checkpoint.exists():
    raise SystemExit("The autoencoder GPU checkpoint is missing")
record = json.loads(history.read_text())
if record.get("status") != "complete":
    raise SystemExit("The autoencoder GPU run is still in progress")
print(record["epochs"][-1]["epoch"])
PY
)

nvidia-smi -L
"$MONAI_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0))'

# Retain the current model so a later epoch cannot overwrite the best result.
snapshot="$output/epoch_${checkpoint_epoch}.pt"
if [[ ! -e "$snapshot" ]]; then
  cp -p --reflink=auto "$output/latest.pt" "$snapshot"
fi

"$MONAI_PYTHON" scripts/continue_ssl_gpu.py \
  --config configs/utsw_full_conv_autoencoder_v1.json \
  --split-file splits/utsw_full_v1.csv \
  --inventory data/manifests/utsw_full_imaging_inventory.csv \
  --checkpoint "$output/latest.pt" \
  --output "$output" \
  --extra-epochs "$extra_epochs" --allow-automated-qc
