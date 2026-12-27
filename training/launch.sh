#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
split=${1:?choose full or temporal}
: "${PHG_TRAIN_PKL:?set absolute path to train.pkl}"
: "${MASTER_ADDR:?set coordinator address}" "${NODE_RANK:?set node rank starting at 0}"
[[ "$PHG_TRAIN_PKL" = /* && -f "$PHG_TRAIN_PKL" ]]
[[ -f qwen3-moe-30b-model-8-gene-expert/config.json && -f qwen3-moe-30b-tokenizer-8-gene-expert/tokenizer.json ]]
case "$split" in
  full) config=fsdp_8x8.yaml; extra=();;
  temporal) config=fsdp_4x8.yaml; extra=(--cpu_offload --grad_accum_steps 2);;
  *) echo "Unknown split: $split" >&2; exit 2;;
esac
exec accelerate launch --config_file "$here/$split/$config" --machine_rank "$NODE_RANK" \
  --main_process_ip "$MASTER_ADDR" --main_process_port "${MASTER_PORT:-29500}" \
  "$here/$split/train.py" "${extra[@]}"
