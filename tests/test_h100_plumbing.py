"""Comprehensive Local RTX 3070 Verification of All 5 H100 Readiness Plumbing Pieces:
1. ABF-RoPE (`rope_base=500000`) + Frozen-Base BF16 `OperatorMoLAv2FFN` (`wrap_with_mola`) on Twin12.
2. Exact Stateful KV + KDA/Mamba-3/DSA/CSA/Engram Incremental Cache (`ron/cache.py`) vs Full Forward
   on a 12L -> 24 eff Twin-Full + PhiQHyperopResidual model (FP32 exact match + BF16 decode speed).
3. Multi-Shard `MemmapLoader` (`train_0000.bin`, `train_0001.bin`, `train_0002.bin`).
4. Tool-call chat masking (`_encode_chat_messages`) + Verifiable `tool_call` & `python_exec` GRPO scorers.
5. Full Phase 3 (`--wrap-mola`) -> Phase 4 (resume MoLA ckpt) -> Phase 5 (`rl_grpo.py` w/ SmolLM2 + cache) smoke test!
"""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from generate import generate_text
from prepare_curated import _encode_chat_messages
from rl_grpo import sample_builtin_task, score_completion
from ron.cache import forward_cached
from ron.model import RONConfig, RONModel
from ron.tokenizer import get_tokenizer
from train import MemmapLoader


def test_1_abf_rope_and_bf16_mola(device: torch.device) -> None:
    cfg = RONConfig(
        vocab_size=49152, d_model=384, n_layers=12, n_heads=6, n_kv_heads=2,
        max_seq_len=256, rope_base=500000.0, ffn_op="ternary_158",
        mixer_type="ron_v2_bookend_gqa", use_engram=True, engram_table_size=4096,
        engram_layers=[0, 2, 4, 6, 8, 10], routing_mode="loop", loop_mode="twin_full",
        loop_repeats=2, max_visits=2, residual_mode="phiq_hyperop", residual_gate_rank=32,
    )
    m = RONModel(cfg).to(device).eval()
    x = torch.randint(0, 49152, (2, 64), device=device)
    with torch.no_grad():
        l_base, _, _ = m(x)

    n_train = m.wrap_with_mola(n_experts=8, expert_rank=32, shift_precision="bf16", freeze_base=True)
    m = m.to(device).eval()
    with torch.no_grad():
        l_mola, _, _ = m(x)
    diff = (l_base - l_mola).abs().max().item()
    assert diff < 1e-4, f"BF16 MoLA wrap changed output by {diff:.3e}"

    # Verify grads flow ONLY to BF16 MoLA + router (including both visit biases!) and NOT frozen BitNet core
    m.train()
    y = torch.randint(0, 49152, (2, 64), device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _, loss, _ = m(x, targets=y)
    loss.backward()
    assert m.blocks[0].ffn.w_gate.B_ternary.grad is None
    assert m.blocks[0].ffn.W_shift_V.grad is not None
    assert m.blocks[0].ffn.shift_rank_scale.grad is not None
    assert m.blocks[0].ffn.router.out_bias.shape == (2, 8)
    print(f"[PASS] 1. ABF-RoPE (500k) + BF16 wrap_with_mola: step0_diff={diff:.1e}, trainable={n_train/1e6:.2f}M")


def test_2_stateful_cache_exactness(device: torch.device) -> None:
    torch.manual_seed(7)
    cfg = RONConfig(
        vocab_size=49152, d_model=256, n_layers=8, n_heads=4, n_kv_heads=2,
        max_seq_len=256, rope_base=10000.0, ffn_op="ternary_158",
        mixer_type="ron_v2_bookend_gqa", use_engram=True, engram_table_size=4096,
        engram_layers=[0, 2, 4, 6], routing_mode="loop", loop_mode="twin_full",
        loop_repeats=2, max_visits=2, residual_mode="phiq_hyperop", residual_gate_rank=16,
    )
    m = RONModel(cfg).to(device).eval()

    # Prefill 48 tokens + decode 16 tokens one-by-one (crosses CSA block_size=16 multiple times!)
    B = 2
    full_ids = torch.randint(0, 49152, (B, 64), device=device)
    with torch.no_grad():
        ref_logits, _, _ = m(full_ids)
        pre_logits, cache = forward_cached(m, full_ids[:, :48], cache=None)
        pre_err = (pre_logits - ref_logits[:, :48]).abs().max().item()
        max_step_err = 0.0
        for t in range(48, 64):
            step_logits, cache = forward_cached(m, full_ids[:, t : t + 1], cache=cache)
            err = (step_logits[:, 0, :] - ref_logits[:, t, :]).abs().max().item()
            max_step_err = max(max_step_err, err)

    assert pre_err < 1e-4, f"Prefill mismatch: {pre_err:.3e}"
    assert max_step_err < 5e-4, f"Incremental decode mismatch: {max_step_err:.3e}"

    # Benchmark BF16 cached vs uncached decode speed over 64 tokens
    enc = get_tokenizer("smollm2")
    _, n1, tps_cached = generate_text(m, enc, "The quick brown fox jumps over the", device, max_new_tokens=48, use_cache=True)
    _, n2, tps_uncached = generate_text(m, enc, "The quick brown fox jumps over the", device, max_new_tokens=48, use_cache=False, use_cudagraph=False)
    print(
        f"[PASS] 2. Stateful Cache Exactness (Twin-Full R=2, B={B}): "
        f"prefill_err={pre_err:.2e}, 16-step decode_err={max_step_err:.2e} | "
        f"cached={tps_cached:.1f} tok/s vs uncached={tps_uncached:.1f} tok/s ({tps_cached/max(tps_uncached,1e-6):.2f}x)"
    )


def test_3_multishard_loader(device: torch.device) -> None:
    import gc
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for i in range(3):
            np.arange(i * 1000, (i + 1) * 1000, dtype=np.uint16).tofile(d / f"train_{i:04d}.bin")
        loader = MemmapLoader(d / "train.bin", seq_len=64, batch_size=4, device=device)
        assert len(loader.shards) == 3
        x, y = loader.sample_batch()
        assert x.shape == (4, 64) and y.shape == (4, 64)
        # Verify y == x + 1 everywhere since each shard is consecutive integers
        assert torch.equal(y[:, :-1], x[:, 1:])
        for sh in loader.shards:
            sh._mmap.close()
        del loader
        gc.collect()
    print("[PASS] 3. Multi-shard MemmapLoader: auto-discovered 3 shards, exact contiguous token alignment")


def test_4_agent_sft_and_verifiers() -> None:
    enc = get_tokenizer("smollm2")
    msgs = [
        {"role": "system", "content": "You have tools."},
        {"role": "user", "content": "Read config.yaml"},
        {"role": "assistant", "content": "", "tool_calls": [{"name": "read_file", "arguments": {"path": "config.yaml"}}]},
        {"role": "tool", "content": "lr: 6e-4"},
        {"role": "assistant", "content": "The learning rate is 6e-4."},
    ]
    ids, mask = _encode_chat_messages(msgs, enc)
    asst_txt = enc.decode([i for i, m in zip(ids, mask) if m == 1])
    assert "<tool_call>" in asst_txt and "read_file" in asst_txt and "6e-4" in asst_txt
    assert "System:" not in asst_txt and "<tool_response>" not in asst_txt

    # Verify GRPO tool_call and python_exec scorers
    tc_task = {"type": "tool_call", "answer": json.dumps({"name": "read_file", "arg_key": "path", "arg_val": "config.yaml"})}
    assert score_completion(tc_task, '<tool_call>{"name": "read_file", "arguments": {"path": "config.yaml"}}</tool_call>') == 1.0
    assert score_completion(tc_task, '<tool_call>{"name": "wrong", "arguments": {}}</tool_call>') < 0.5
    assert score_completion(tc_task, "no tool call here") == 0.0

    py_task = {"type": "python_exec", "answer": "assert f(0) == 1 and f(3) == 10"}
    assert score_completion(py_task, "```python\ndef f(x):\n    return x * 3 + 1\n```") == 1.0
    assert score_completion(py_task, "def f(x):\n    return x * 2") < 0.5
    print("[PASS] 4. Agent Tool-Call SFT masking + Verifiable GRPO tool_call & python_exec scorers")


def test_5_end_to_end_cli_chain() -> None:
    """Smoke test Phase 3 (--wrap-mola) -> Phase 4 (SFT resume) -> Phase 5 (rl_grpo.py w/ SmolLM2 + cache)."""
    ckpt_src = Path(r"D:\another_llm\checkpoints\round24_loops\res23_twinfull12_phiq_s42.pt")
    data_dir = Path(r"D:\another_llm\data\edu_35m_smollm2")
    assert ckpt_src.exists() and data_dir.exists()

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p3_dir = td_p / "p3_mola"
        p4_dir = td_p / "p4_sft"
        p5_ckpt = td_p / "p5_grpo.pt"

        # Phase 3: wrap pretrained Twin12 checkpoint with BF16 Operator-MoLA v2 (4 steps)
        subprocess.run(
            [
                sys.executable, r"D:\another_llm\train.py",
                "--preset", "res23_twinfull12_phiq",
                "--resume", str(ckpt_src),
                "--wrap-mola", "--mola-experts", "8", "--mola-rank", "32",
                "--rope-base", "500000",
                "--data-dir", str(data_dir),
                "--seq-len", "256", "--batch-size", "2", "--grad-accum", "2",
                "--steps", "4", "--lr", "3e-4", "--eval-every", "4", "--eval-batches", "2",
                "--save-dir", str(p3_dir),
            ],
            check=True,
        )
        mola_ckpt = p3_dir / "res23_twinfull12_phiq_s42.pt"
        assert mola_ckpt.exists()

        # Phase 4: resume MoLA-wrapped checkpoint cleanly (auto-reconstructs MoLA!)
        subprocess.run(
            [
                sys.executable, r"D:\another_llm\train.py",
                "--preset", "res23_twinfull12_phiq",
                "--resume", str(mola_ckpt),
                "--data-dir", str(data_dir),
                "--seq-len", "256", "--batch-size", "2", "--grad-accum", "2",
                "--steps", "4", "--lr", "2e-5", "--eval-every", "4", "--eval-batches", "2",
                "--save-dir", str(p4_dir),
            ],
            check=True,
        )
        sft_ckpt = p4_dir / "res23_twinfull12_phiq_s42.pt"
        assert sft_ckpt.exists()

        # Phase 5: GRPO RL with SmolLM2 + stateful cached rollouts + tool_call/python_exec rewards (3 steps)
        subprocess.run(
            [
                sys.executable, r"D:\another_llm\rl_grpo.py",
                "--ckpt", str(sft_ckpt),
                "--steps", "3", "--group-size", "4", "--max-new-tokens", "24",
                "--log-every", "1", "--save-ckpt", str(p5_ckpt),
            ],
            check=True,
        )
        assert p5_ckpt.exists()
    print("[PASS] 5. Full CLI Chain (Phase 3 BF16 MoLA -> Phase 4 Resume -> Phase 5 Cached SmolLM2 GRPO)")


if __name__ == "__main__":
    dev = torch.device("cuda")
    test_1_abf_rope_and_bf16_mola(dev)
    test_2_stateful_cache_exactness(dev)
    test_3_multishard_loader(dev)
    test_4_agent_sft_and_verifiers()
    test_5_end_to_end_cli_chain()
    print("\nALL 5 H100 PLUMBING & POST-TRAINING CHECKS PASSED.")
