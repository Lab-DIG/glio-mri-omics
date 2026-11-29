#!/usr/bin/env bash
set -euo pipefail

# Run from a networked shell. The coding sandbox cannot resolve github.com.
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
destination="$repo_root/external_models/full"
mkdir -p "$destination"

clone_at() {
  local name="$1" url="$2" commit="$3"
  local target="$destination/$name"
  if [[ -e "$target" ]]; then
    echo "Already exists: $target" >&2
    return 1
  fi
  git init -q "$target"
  git -C "$target" remote add origin "$url"
  git -C "$target" fetch --depth 1 origin "$commit"
  git -C "$target" checkout --detach -q FETCH_HEAD
  test "$(git -C "$target" rev-parse HEAD)" = "$commit"
  echo "$name: $commit"
}

clone_at brat https://github.com/maximek3/brat.git e4d0bc5a7e390ab142f670ecddb594972b2c012e
clone_at neurovfm https://github.com/MLNeurosurg/neurovfm.git eb41760f200e3a542fd7bce627513d9a625f0997
clone_at neuro_jepa https://github.com/NYUMedML/Neuro-JEPA.git 2df20d3e0c441d5b591910dac112ddb788dc276b
