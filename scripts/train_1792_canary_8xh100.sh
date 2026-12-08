#!/usr/bin/env bash
# =============================================================================
# RON-v3 (`ron_v2_twin12_1792`, 567M / 550 MB) — $75 15B-Token Canary Gate
# Hardware: 1x 8x H100 SXM5 (80 GB) | Est. wall time: ~4.5 hrs | ~$65-$75 spot
#
# Uses WSD open-ended flat pretrain so if you love the canary results, you can
# resume seamlessly from `checkpoints/canary_1792/ron_v2_twin12_1792_s42_latest.pt`
# straight to 100B tokens with ZERO wasted compute!
# =============================================================================
set -euo pipefail

export TRITON_DEFAULT_FP_FUSION=1
export PYTHONUNBUFFERED=1
export NCCL_IB_DISABLE=0

# Set HF_TOKEN (or run `huggingface-cli login`) before running so --include-institutional
# can stream your curated 24.74B Harvard IDI Institutional Books allowlist (160k vols, 98.6 OCR).
# To run without Institutional Books (ungated common-pile only), set USE_INSTITUTIONAL=0.
INST_FLAGS=""
if [[ "${USE_INSTITUTIONAL:-1}" == "1" ]]; then
  INST_FLAGS="--include-institutional --institutional-repo institutional/institutional-books-hl-enriched-text"
fi

# 1. Stream 15B Stage-1 Common-Pile + Curated Institutional Books + Wiki + Docs + arXiv (30 GB NVMe shards)
python3 prepare_curated.py \
  --mode common_pile --stage 1 --tokenizer smollm2 ${INST_FLAGS} \
  --tokens 15000000000 --val-tokens 10000000 \
  --shard-tokens 500000000 --cleanup-cache \
  --out-dir data/cp_stage1_15b

# 2. Stream 1B Stage-2 Cooldown + 150M Agent+Chat SFT
python3 prepare_curated.py \
  --mode common_pile --stage 2 --tokenizer smollm2 ${INST_FLAGS} \
  --tokens 1000000000 --val-tokens 5000000 \
  --shard-tokens 500000000 --cleanup-cache \
  --out-dir data/cp_stage2_1b

python3 prepare_curated.py \
  --mode agent_sft --tokenizer smollm2 \
  --tokens 150000000 --val-tokens 3000000 --agent-ratio 0.35 \
  --out-dir data/agent_sft_150m

# 3. Phase 1 Canary: 15B tokens WSD FLAT (batch = 16 * 8 * 2048 * 8 GPUs = 2,097,152 tok/step -> 7,153 steps)
torchrun --standalone --nproc_per_node=8 train.py \
  --preset ron_v2_twin12_1792 \
  --data-dir data/cp_stage1_15b \
  --seq-len 2048 --batch-size 16 --grad-accum 8 \
  --steps 7153 --lr 6e-4 --schedule wsd --decay-frac 0.0 \
  --eval-every 500 --eval-batches 32 --save-every 1000 --save-opt \
  --save-dir checkpoints/canary_1792_flat \
  --out-json results/canary_1792_flat.json

# 4. Quick Canary Branch: 1B Cooldown -> 150M Agent SFT -> Verifiable Tool/Math GRPO
torchrun --standalone --nproc_per_node=8 train.py \
  --preset ron_v2_twin12_1792 \
  --resume checkpoints/canary_1792_flat/ron_v2_twin12_1792_s42_latest.pt \
  --data-dir data/cp_stage2_1b \
  --seq-len 2048 --batch-size 16 --grad-accum 8 \
  --steps 500 --lr 6e-4 --schedule wsd --decay-frac 1.0 --min-lr-ratio 0.1 \
  --eval-every 100 --eval-batches 32 \
  --save-dir checkpoints/canary_1792_cool

torchrun --standalone --nproc_per_node=8 train.py \
  --preset ron_v2_twin12_1792 \
  --resume checkpoints/canary_1792_cool/ron_v2_twin12_1792_s42.pt \
  --data-dir data/agent_sft_150m \
  --seq-len 2048 --batch-size 8 --grad-accum 2 \
  --steps 600 --lr 3e-5 --schedule cosine --min-lr-ratio 0.1 \
  --eval-every 100 --eval-batches 32 \
  --save-dir checkpoints/canary_1792_sft

python3 rl_grpo.py \
  --ckpt checkpoints/canary_1792_sft/ron_v2_twin12_1792_s42.pt \
  --steps 400 --group-size 8 --max-new-tokens 256 --lr 5e-6 \
  --save-ckpt checkpoints/canary_1792_grpo/ron_v2_twin12_1792_grpo.pt

echo "Canary complete! Resume from checkpoints/canary_1792_flat/ron_v2_twin12_1792_s42_latest.pt to continue to 100B."
