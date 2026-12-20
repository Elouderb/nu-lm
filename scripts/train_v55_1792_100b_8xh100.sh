#!/usr/bin/env bash
# =============================================================================
# RON-v5.6 (`ron_v56_hex6d_1792`, 541.4M params / 567.0 MB deployed)
# Full Stack: 2x Looped Mid-CSA Hex-6 [MLA->GDA->KDA->CSA->KDA->KDA]x2 (-50% KV)
#           + 5D Causal_Nilp8 + Fused Triton & Recompute Kernels + RGOA-NS v2.6 + RON-Hankel-V3
# Full 5-Phase 100B Run | 1x 8x H100 SXM5 (80 GB)
#
# Optional 75B RGOA-equivalent pretrain budget:
#   P1_STEPS=26226 bash scripts/train_v55_1792_100b_8xh100.sh
# Optional 4-GDA co-champion sibling:
#   PRESET=ron_v56_hex6c_1792 bash scripts/train_v55_1792_100b_8xh100.sh
# Resume seamlessly from Canary checkpoint:
#   RESUME_FLAT=checkpoints/canary_v56_1792/ron_v56_hex6d_1792_s42_latest.pt bash scripts/train_v55_1792_100b_8xh100.sh
# =============================================================================
set -euo pipefail

export TRITON_DEFAULT_FP_FUSION=1
export PYTHONUNBUFFERED=1

PRESET="${PRESET:-ron_v56_hex6d_1792}"
TOKENIZER="${TOKENIZER:-ron_hankel_v3}"
OPTIMIZER="${OPTIMIZER:-rgoa_ns}"
P1_STEPS="${P1_STEPS:-38147}"  # 38147 = 80B tok @ 2.097M tok/step (use 26226 for 55B -> 75B total)

RESUME_ARGS=""
if [[ -n "${RESUME_FLAT:-}" ]]; then
  RESUME_ARGS="--resume-train ${RESUME_FLAT}"
fi

# Phase 0: Ensure production Space-Cured RON-Hankel-V3 Rust DFA tokenizer (V=49,152) is built
if [[ "${TOKENIZER}" == "ron_hankel_v3" && ! -f tokenizer_cache/ron_hankel_v3/tokenizer.json ]]; then
  python3 scripts/build_ron_hankel_tokenizer.py --vocab-size 49152
fi

INST_FLAGS=""
if [[ "${USE_INSTITUTIONAL:-1}" == "1" ]]; then
  INST_FLAGS="--include-institutional --institutional-repo institutional/institutional-books-hl-enriched-text"
fi
if [[ ! -f data/cp_stage1_80b_hv3/meta.json ]]; then
  python3 prepare_curated.py --mode common_pile --stage 1 --tokenizer "${TOKENIZER}" ${INST_FLAGS} \
    --tokens 80000000000 --val-tokens 10000000 --shard-tokens 500000000 --cleanup-cache --out-dir data/cp_stage1_80b_hv3
fi
if [[ ! -f data/cp_stage2_20b_hv3/meta.json ]]; then
  python3 prepare_curated.py --mode common_pile --stage 2 --tokenizer "${TOKENIZER}" ${INST_FLAGS} \
    --tokens 20000000000 --val-tokens 10000000 --shard-tokens 500000000 --cleanup-cache --out-dir data/cp_stage2_20b_hv3
fi
if [[ ! -f data/cp_stage3_10b_hv3/meta.json ]]; then
  python3 prepare_curated.py --mode common_pile --stage 3 --tokenizer "${TOKENIZER}" ${INST_FLAGS} \
    --tokens 10000000000 --val-tokens 10000000 --shard-tokens 500000000 --cleanup-cache --out-dir data/cp_stage3_10b_hv3
fi
if [[ ! -f data/agent_sft_1.5b_hv3/meta.json ]]; then
  python3 prepare_curated.py --mode agent_sft --tokenizer "${TOKENIZER}" \
    --tokens 1500000000 --val-tokens 10000000 --agent-ratio 0.35 --out-dir data/agent_sft_1.5b_hv3
fi

# Phase 1: 80B tokens WSD FLAT @ 2048 ctx (RGOA-NS v2.6 + Tier-1 BF16/TernaryCache/ChunkedCE + torch.compile)
torchrun --standalone --nproc_per_node=8 train.py \
  --preset "${PRESET}" ${RESUME_ARGS} \
  --tokenizer "${TOKENIZER}" --optimizer "${OPTIMIZER}" --compile --bf16-params --ternary-cache \
  --data-dir data/cp_stage1_80b_hv3 \
  --seq-len 2048 --batch-size 16 --grad-accum 8 \
  --steps "${P1_STEPS}" --lr 6e-4 --schedule wsd --decay-frac 0.0 \
  --eval-every 1000 --eval-batches 32 --save-every 2000 --save-opt \
  --save-dir checkpoints/ron_v55_1792_p1_80b

# Phase 2a: 10B Cooldown @ 2048 ctx
torchrun --standalone --nproc_per_node=8 train.py \
  --preset "${PRESET}" \
  --tokenizer "${TOKENIZER}" --optimizer "${OPTIMIZER}" --compile --bf16-params --ternary-cache \
  --resume "checkpoints/ron_v55_1792_p1_80b/${PRESET}_s42_latest.pt" \
  --data-dir data/cp_stage2_20b_hv3 \
  --seq-len 2048 --batch-size 16 --grad-accum 8 \
  --steps 4768 --lr 6e-4 --schedule wsd --decay-frac 1.0 --min-lr-ratio 0.33 \
  --eval-every 500 --eval-batches 32 --save-every 1000 --save-opt \
  --save-dir checkpoints/ron_v55_1792_p2a_90b

# Phase 2b: 10B 8K Context Extension (ABF-RoPE base=500,000, O(T) Flash MultiResCSA)
torchrun --standalone --nproc_per_node=8 train.py \
  --preset "${PRESET}" \
  --tokenizer "${TOKENIZER}" --optimizer "${OPTIMIZER}" --compile --bf16-params --ternary-cache \
  --resume "checkpoints/ron_v55_1792_p2a_90b/${PRESET}_s42.pt" \
  --data-dir data/cp_stage2_20b_hv3 \
  --seq-len 8192 --rope-base 500000 --batch-size 4 --grad-accum 8 --grad-ckpt \
  --steps 4768 --lr 2e-4 --schedule cosine --min-lr-ratio 0.30 \
  --eval-every 500 --eval-batches 16 --save-every 1000 --save-opt \
  --save-dir checkpoints/ron_v55_1792_p2b_100b_8k

# Phase 3: 10B Frozen-Base BF16 Operator-MoLA v2 (8x rank-64 Lie-Shift + H_256 Triadic Router)
torchrun --standalone --nproc_per_node=8 train.py \
  --preset "${PRESET}" \
  --tokenizer "${TOKENIZER}" --optimizer "${OPTIMIZER}" --compile --bf16-params --ternary-cache \
  --resume "checkpoints/ron_v55_1792_p2b_100b_8k/${PRESET}_s42.pt" \
  --wrap-mola --mola-experts 8 --mola-rank 64 \
  --data-dir data/cp_stage3_10b_hv3 \
  --seq-len 4096 --rope-base 500000 --batch-size 8 --grad-accum 4 \
  --steps 9536 --lr 4e-4 --schedule cosine --min-lr-ratio 0.1 \
  --eval-every 500 --eval-batches 24 --save-every 2000 \
  --save-dir checkpoints/ron_v55_1792_p3_mola

# Phase 4: Masked Multi-Turn Chat + Agent Tool-Calling SFT
torchrun --standalone --nproc_per_node=8 train.py \
  --preset "${PRESET}" \
  --tokenizer "${TOKENIZER}" --optimizer "${OPTIMIZER}" --compile --bf16-params --ternary-cache \
  --resume "checkpoints/ron_v55_1792_p3_mola/${PRESET}_s42.pt" \
  --data-dir data/agent_sft_1.5b_hv3 \
  --seq-len 4096 --rope-base 500000 --batch-size 4 --grad-accum 4 \
  --steps 3000 --lr 2e-5 --schedule cosine --min-lr-ratio 0.1 \
  --eval-every 250 --eval-batches 32 \
  --save-dir checkpoints/ron_v55_1792_p4_sft

# Phase 5: Verifiable Math + Python + Tool-Call GRPO RL
python3 rl_grpo.py \
  --ckpt "checkpoints/ron_v55_1792_p4_sft/${PRESET}_s42.pt" \
  --steps 2500 --group-size 8 --max-new-tokens 512 --lr 5e-6 \
  --save-ckpt "checkpoints/ron_v55_1792_p5_grpo/${PRESET}_final.pt"
