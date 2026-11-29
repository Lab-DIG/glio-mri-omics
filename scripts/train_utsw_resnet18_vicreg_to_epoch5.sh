#!/usr/bin/env bash
set -euo pipefail

# Continue the completed ResNet-18 + VICReg GPU epoch 3 through epoch 5 total.
cd "$(dirname "$0")/.."
MONAI_PYTHON=/home/badboy-005/anaconda3/envs/monai/bin/python
output=outputs/models/utsw_resnet18_vicreg_gpu_v1
target_epoch=5

if [[ $# -ne 0 ]]; then
  echo "Usage: bash scripts/train_utsw_resnet18_vicreg_to_epoch5.sh" >&2
  exit 2
fi

read_epoch() {
  "$MONAI_PYTHON" - "$output" <<'PY'
import json
import sys
from pathlib import Path

import torch

output = Path(sys.argv[1])
history_path = output / "history.json"
checkpoint_path = output / "latest.pt"
if not history_path.is_file() or not checkpoint_path.is_file():
    raise SystemExit("ResNet GPU history or checkpoint is missing")
record = json.loads(history_path.read_text())
if record.get("status") != "complete":
    raise SystemExit("Previous ResNet GPU run is unfinished")
epoch = record["epochs"][-1]["epoch"]
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
if checkpoint.get("model_name") != "resnet18_vicreg" or checkpoint.get("epoch") + 1 != epoch:
    raise SystemExit("ResNet checkpoint and history disagree; training stopped to protect the model")
print(epoch)
PY
}

current_epoch=$(read_epoch)
if (( current_epoch < 3 )); then
  echo "Expected the completed GPU epoch 3 checkpoint; found epoch $current_epoch" >&2
  exit 1
fi
if (( current_epoch >= target_epoch )); then
  echo "ResNet-18 + VICReg is already at epoch $current_epoch; target epoch $target_epoch is complete."
  exit 0
fi

exec 9>"$output/to_epoch5.lock"
flock -n 9 || { echo "The ResNet continuation is already active" >&2; exit 1; }
nvidia-smi -L
"$MONAI_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0))'
echo "Live batch status is printed here and saved to $output/progress.json"
echo "ResNet-18 + VICReg extension: $((current_epoch - 3))/2 epochs complete; stopping at epoch 5"

while (( current_epoch < target_epoch )); do
  snapshot="$output/epoch_${current_epoch}.pt"
  if [[ ! -e "$snapshot" ]]; then
    cp -p --reflink=auto "$output/latest.pt" "$snapshot"
  fi
  echo "Training ResNet-18 + VICReg epoch $((current_epoch + 1)) of $target_epoch"
  "$MONAI_PYTHON" scripts/continue_ssl_gpu.py \
    --config configs/utsw_full_resnet18_vicreg_v1.json \
    --split-file splits/utsw_full_v1.csv \
    --inventory data/manifests/utsw_full_imaging_inventory.csv \
    --checkpoint "$output/latest.pt" \
    --output "$output" \
    --extra-epochs 1 --allow-automated-qc
  next_epoch=$(read_epoch)
  if (( next_epoch != current_epoch + 1 )); then
    echo "Expected epoch $((current_epoch + 1)), found $next_epoch; stopping" >&2
    exit 1
  fi
  current_epoch=$next_epoch
  echo "ResNet-18 + VICReg extension: $((current_epoch - 3))/2 epochs complete"
done

"$MONAI_PYTHON" - "$output/history.json" <<'PY'
import json
import sys
from pathlib import Path

epochs = json.loads(Path(sys.argv[1]).read_text())["epochs"]
for row in epochs:
    print(f"Epoch {row['epoch']}: train={row['train_loss']:.5f}, "
          f"validation={row['validation_loss']:.5f}, "
          f"feature_std={row['feature_std_mean']:.5f}, "
          f"pairwise_cosine={row['pairwise_cosine_mean']:.5f}")
print("VICReg validation uses random intensity views, so one epoch's loss can be noisy.")
PY
