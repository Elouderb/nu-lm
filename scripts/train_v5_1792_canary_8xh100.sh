#!/usr/bin/env bash
# =============================================================================
# RON-v5 (`ron_v5_post120u_1792`, Post-Transformer 120U Quad-Triad + Weyl-MLA + 2.0x Asym FFN)
# 503.93M params / 495.51 MB deployed / 51.92 MB 4-Algebra FFN (0.3082 BPW) / 4x GQA (28x MHA) KV cut
# $75 15B-Token Canary Gate | 1x 8x H100 SXM5 (80 GB) | WSD open-ended flat
# =============================================================================
set -euo pipefail

export TRITON_DEFAULT_FP_FUSION=1
export PYTHONUNBUFFERED=1
export NCCL_IB_DISABLE=0

PRESET="${PRESET:-ron_v5_post120u_1792}"
INST_FLAGS=""
if [[ "${USE_INSTITUTIONAL:-1}" == "1" ]]; then
  INST_FLAGS="--include-institutional --institutional-repo institutional/institutional-books-hl-enriched-text"
fi

# 1. Stream 15B Stage-1 + 1B Cooldown + 150M Agent SFT (skip if already present)
if [[ ! -f data/cp_stage1_15b/meta.json ]]; then
  python3 prepare_curated.py \
    --mode common_pile --stage 1 --tokenizer smollm2 ${INST_FLAGS} \
    --tokens 15000000000 --val-tokens 10000000 \
    --shard-tokens 500000000 --cleanup-cache \
    --out-dir data/cp_stage1_15b
fi
if [[ ! -f data/cp_stage2_1b/meta.json ]]; then
  python3 prepare_curated.py \
    --mode common_pile --stage 2 --tokenizer smollm2 ${INST_FLAGS} \
    --tokens 1000000000 --val-tokens 5000000 \
    --shard-tokens 500000000 --cleanup-cache \
    --out-dir data/cp_stage2_1b
fi
if [[ ! -f data/agent_sft_150m/meta.json ]]; then
  python3 prepare_curated.py \
    --mode agent_sft --tokenizer smollm2 \
    --tokens 150000000 --val-tokens 3000000 --agent-ratio 0.35 \
    --out-dir data/agent_sft_150m
fi

# 2. Phase 1 Canary: 15B tokens WSD FLAT (2,097,152 tok/step -> 7,153 steps)
torchrun --standalone --nproc_per_node=8 train.py \
  --preset "${PRESET}" \
  --data-dir data/cp_stage1_15b \
  --seq-len 2048 --batch-size 16 --grad-accum 8 \
  --steps 7153 --lr 6e-4 --schedule wsd --decay-frac 0.0 \
  --eval-every 500 --eval-batches 32 --save-every 1000 --save-opt \
  --save-dir checkpoints/canary_v5_1792_flat \
  --out-json results/canary_v5_1792_flat.json

# 3. Quick Canary Branch: 1B Cooldown -> 150M Agent SFT -> Verifiable GRPO
torchrun --standalone --nproc_per_node=8 train.py \
  --preset "${PRESET}" \
  --resume "checkpoints/canary_v5_1792_flat/${PRESET}_s42_latest.pt" \
  --data-dir data/cp_stage2_1b \
  --seq-len 2048 --batch-size 16 --grad-accum 8 \
  --steps 500 --lr 6e-4 --schedule wsd --decay-frac 1.0 --min-lr-ratio 0.1 \
  --eval-every 100 --eval-batches 32 \
  --save-dir checkpoints/canary_v5_1792_cool

torchrun --standalone --nproc_per_node=8 train.py \
  --preset "${PRESET}" \
  --resume "checkpoints/canary_v5_1792_cool/${PRESET}_s42.pt" \
  --data-dir data/agent_sft_150m \
  --seq-len 2048 --batch-size 8 --grad-accum 2 \
  --steps 600 --lr 3e-5 --schedule cosine --min-lr-ratio 0.1 \
  --eval-every 100 --eval-batches 32 \
  --save-dir checkpoints/canary_v5_1792_sft

python3 rl_grpo.py \
  --ckpt "checkpoints/canary_v5_1792_sft/${PRESET}_s42.pt" \
  --steps 400 --group-size 8 --max-new-tokens 256 --lr 5e-6 \
  --save-ckpt "checkpoints/canary_v5_1792_grpo/${PRESET}_grpo.pt"

echo "RON-v5 Canary complete! Resume from checkpoints/canary_v5_1792_flat/${PRESET}_s42_latest.pt to continue to 100B."
