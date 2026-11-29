#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
MONAI_PYTHON=/home/badboy-005/anaconda3/envs/monai/bin/python

nvidia-smi -L
"$MONAI_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0))'

"$MONAI_PYTHON" scripts/continue_ssl_gpu.py \
  --config configs/utsw_full_resnet18_vicreg_v1.json \
  --split-file splits/utsw_full_v1.csv \
  --inventory data/manifests/utsw_full_imaging_inventory.csv \
  --checkpoint outputs/models/utsw_resnet18_vicreg_v1/latest.pt \
  --output outputs/models/utsw_resnet18_vicreg_gpu_v1 \
  --extra-epochs 1 --allow-automated-qc

"$MONAI_PYTHON" scripts/continue_ssl_gpu.py \
  --config configs/utsw_full_conv_autoencoder_v1.json \
  --split-file splits/utsw_full_v1.csv \
  --inventory data/manifests/utsw_full_imaging_inventory.csv \
  --checkpoint outputs/models/utsw_conv_autoencoder_v1/latest.pt \
  --output outputs/models/utsw_conv_autoencoder_gpu_v1 \
  --extra-epochs 1 --allow-automated-qc
