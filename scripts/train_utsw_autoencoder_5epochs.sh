#!/usr/bin/env bash
set -euo pipefail

# Continue the completed UTSW autoencoder epoch 3 through epoch 5 total.
# Each epoch is a separate resumable run, with the preceding checkpoint saved.
cd "$(dirname "$0")/.."
MONAI_PYTHON=/home/badboy-005/anaconda3/envs/monai/bin/python
output=outputs/models/utsw_conv_autoencoder_gpu_v1
target_epoch=5

if [[ $# -ne 0 ]]; then
  echo "Usage: bash scripts/train_utsw_autoencoder_5epochs.sh" >&2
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
    raise SystemExit("Autoencoder GPU history or checkpoint is missing")
record = json.loads(history_path.read_text())
if record.get("status") != "complete":
    raise SystemExit("Previous autoencoder GPU run is unfinished")
epoch = record["epochs"][-1]["epoch"]
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
if checkpoint.get("model_name") != "conv_autoencoder" or checkpoint.get("epoch") + 1 != epoch:
    raise SystemExit("Autoencoder checkpoint and history disagree; training stopped to protect the model")
print(epoch)
PY
}

current_epoch=$(read_epoch)
if (( current_epoch < 3 )); then
  echo "Expected the completed GPU epoch 3 checkpoint; found epoch $current_epoch" >&2
  exit 1
fi
if (( current_epoch >= target_epoch )); then
  echo "Autoencoder is already at epoch $current_epoch; target epoch $target_epoch is complete."
  exit 0
fi

# Prevent two copies of this script from training the same checkpoint.
exec 9>"$output/five_epoch_run.lock"
flock -n 9 || { echo "The five-epoch autoencoder run is already active" >&2; exit 1; }
nvidia-smi -L
"$MONAI_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0))'
echo "Live batch status is printed here and saved to $output/progress.json"
echo "Autoencoder extension: $((current_epoch - 3))/2 epochs complete; stopping at epoch 5"

while (( current_epoch < target_epoch )); do
  echo "Training autoencoder epoch $((current_epoch + 1)) of $target_epoch"
  bash scripts/extend_utsw_autoencoder_gpu.sh 1
  next_epoch=$(read_epoch)
  if (( next_epoch != current_epoch + 1 )); then
    echo "Expected epoch $((current_epoch + 1)), found $next_epoch; stopping" >&2
    exit 1
  fi
  current_epoch=$next_epoch
  echo "Autoencoder extension: $((current_epoch - 3))/2 epochs complete; stopping at epoch 5"
done

"$MONAI_PYTHON" - "$output/history.json" <<'PY'
import json
import sys
from pathlib import Path

epochs = json.loads(Path(sys.argv[1]).read_text())["epochs"]
for row in epochs:
    if row["epoch"] >= 3:
        print(f"Epoch {row['epoch']}: train={row['train_loss']:.5f}, validation={row['validation_loss']:.5f}")
best = min((row for row in epochs if row["epoch"] >= 3), key=lambda row: row["validation_loss"])
print(f"Lowest validation reconstruction loss: epoch {best['epoch']} ({best['validation_loss']:.5f})")
PY
