#!/usr/bin/env bash
# =============================================================================
# RON-v3 (`ron_v2_twin12_1792`, 567M -> 592 MB w/ MoLA) — Full 5-Phase 100B Run
# Hardware: 1x 8x H100 SXM5 (80 GB) | Est. wall time: ~42 hrs | ~$575 spot
#
# Can resume straight from the Canary flat checkpoint by passing:
#   RESUME_FLAT=checkpoints/canary_1792_flat/ron_v2_twin12_1792_s42_latest.pt bash scripts/train_1792_100b_8xh100.sh
# =============================================================================
set -euo pipefail

export TRITON_DEFAULT_FP_FUSION=1
export PYTHONUNBUFFERED=1

RESUME_ARGS=""
if [[ -n "${RESUME_FLAT:-}" ]]; then
  RESUME_ARGS="--resume-train ${RESUME_FLAT}"
fi

# Data prep (skip if already sharded on NVMe; uses curated 24.74B Institutional Books when USE_INSTITUTIONAL=1)
INST_FLAGS=""
if [[ "${USE_INSTITUTIONAL:-1}" == "1" ]]; then
  INST_FLAGS="--include-institutional --institutional-repo institutional/institutional-books-hl-enriched-text"
fi
if [[ ! -f data/cp_stage1_80b/meta.json ]]; then
  python3 prepare_curated.py --mode common_pile --stage 1 --tokenizer smollm2 ${INST_FLAGS} \
    --tokens 80000000000 --val-tokens 10000000 --shard-tokens 500000000 --cleanup-cache --out-dir data/cp_stage1_80b
fi
if [[ ! -f data/cp_stage2_20b/meta.json ]]; then
  python3 prepare_curated.py --mode common_pile --stage 2 --tokenizer smollm2 ${INST_FLAGS} \
    --tokens 20000000000 --val-tokens 10000000 --shard-tokens 500000000 --cleanup-cache --out-dir data/cp_stage2_20b
fi
if [[ ! -f data/cp_stage3_10b/meta.json ]]; then
  python3 prepare_curated.py --mode common_pile --stage 3 --tokenizer smollm2 \
    --tokens 10000000000 --val-tokens 10000000 --shard-tokens 500000000 --cleanup-cache --out-dir data/cp_stage3_10b
fi
if [[ ! -f data/agent_sft_1.5b/meta.json ]]; then
  python3 prepare_curated.py --mode agent_sft --tokenizer smollm2 \
    --tokens 1500000000 --val-tokens 10000000 --agent-ratio 0.35 --out-dir data/agent_sft_1.5b
fi

# Phase 1: 80B tokens WSD FLAT @ 2048 ctx (2,097,152 tok/step -> 38,147 steps)
torchrun --standalone --nproc_per_node=8 train.py \
  --preset ron_v2_twin12_1792 ${RESUME_ARGS} \
  --data-dir data/cp_stage1_80b \
  --seq-len 2048 --batch-size 16 --grad-accum 8 \
  --steps 38147 --lr 6e-4 --schedule wsd --decay-frac 0.0 \
  --eval-every 1000 --eval-batches 32 --save-every 2000 --save-opt \
  --save-dir checkpoints/ron1792_p1_80b

# Phase 2a: 10B Cooldown @ 2048 ctx (lr 6e-4 -> 2e-4)
torchrun --standalone --nproc_per_node=8 train.py \
  --preset ron_v2_twin12_1792 \
  --resume checkpoints/ron1792_p1_80b/ron_v2_twin12_1792_s42_latest.pt \
  --data-dir data/cp_stage2_20b \
  --seq-len 2048 --batch-size 16 --grad-accum 8 \
  --steps 4768 --lr 6e-4 --schedule wsd --decay-frac 1.0 --min-lr-ratio 0.33 \
  --eval-every 500 --eval-batches 32 --save-every 1000 \
  --save-dir checkpoints/ron1792_p2a_90b

# Phase 2b: 10B 8K Context Extension (ABF-RoPE base=500,000, lr 2e-4 -> 6e-5)
torchrun --standalone --nproc_per_node=8 train.py \
  --preset ron_v2_twin12_1792 \
  --resume checkpoints/ron1792_p2a_90b/ron_v2_twin12_1792_s42.pt \
  --data-dir data/cp_stage2_20b \
  --seq-len 8192 --rope-base 500000 --batch-size 4 --grad-accum 8 --grad-ckpt \
  --steps 4768 --lr 2e-4 --schedule cosine --min-lr-ratio 0.30 \
  --eval-every 500 --eval-batches 16 --save-every 1000 \
  --save-dir checkpoints/ron1792_p2b_100b_8k

# Phase 3: 10B Frozen-Base Continuous BF16 Operator-MoLA v2 (8x rank-64 experts + H_256 Triadic Router)
torchrun --standalone --nproc_per_node=8 train.py \
  --preset ron_v2_twin12_1792 \
  --resume checkpoints/ron1792_p2b_100b_8k/ron_v2_twin12_1792_s42.pt \
  --wrap-mola --mola-experts 8 --mola-rank 64 \
  --data-dir data/cp_stage3_10b \
  --seq-len 4096 --rope-base 500000 --batch-size 8 --grad-accum 4 \
  --steps 9536 --lr 4e-4 --schedule cosine --min-lr-ratio 0.1 \
  --eval-every 500 --eval-batches 24 --save-every 2000 \
  --save-dir checkpoints/ron1792_p3_mola

# Phase 4: Masked Multi-Turn Chat + Agent Tool-Calling SFT (SmolTalk + UltraData-SFT-Agent-2609)
torchrun --standalone --nproc_per_node=8 train.py \
  --preset ron_v2_twin12_1792 \
  --resume checkpoints/ron1792_p3_mola/ron_v2_twin12_1792_s42.pt \
  --data-dir data/agent_sft_1.5b \
  --seq-len 4096 --rope-base 500000 --batch-size 4 --grad-accum 4 \
  --steps 3000 --lr 2e-5 --schedule cosine --min-lr-ratio 0.1 \
  --eval-every 250 --eval-batches 32 \
  --save-dir checkpoints/ron1792_p4_sft

# Phase 5: Verifiable Math + Python + Tool-Call GRPO RL
python3 rl_grpo.py \
  --ckpt checkpoints/ron1792_p4_sft/ron_v2_twin12_1792_s42.pt \
  --steps 2500 --group-size 8 --max-new-tokens 512 --lr 5e-6 \
  --save-ckpt checkpoints/ron1792_p5_grpo/ron_v2_twin12_1792_final.pt
