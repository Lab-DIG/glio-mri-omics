#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
MONAI_PYTHON=/home/badboy-005/anaconda3/envs/monai/bin/python
output=outputs/models/utsw_brat_ssl_v1

nvidia-smi -L
"$MONAI_PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA is unavailable"; print(torch.cuda.get_device_name(0))'

resume=()
if [[ -f "$output/latest.pt" ]]; then
  resume=(--resume "$output/latest.pt")
fi

"$MONAI_PYTHON" scripts/train_brat_ssl.py \
  --config configs/utsw_full_brat_ssl_v1.json \
  --split-file splits/utsw_full_v1.csv \
  --inventory data/manifests/utsw_full_imaging_inventory.csv \
  --weights external_models/full/brat/brat_4m_densenet169.bin \
  --output "$output" \
  --allow-automated-qc "${resume[@]}"
