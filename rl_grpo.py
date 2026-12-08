"""Verifiable-Reward GRPO (Group Relative Policy Optimization) RL Trainer for RON-v2.

Implements DeepSeek-R1-style GRPO on top of any trained SFT RON checkpoint:
  1. Samples G completions per prompt from the live policy (using CUDA-Graphed rollout).
  2. Scores every completion with exact programmatic verifiers (math, format constraints,
     JSON validity, or custom `--tasks-jsonl` ground-truth answers).
  3. Computes group-relative advantages A_i = (r_i - mean(r)) / (std(r) + 1e-6).
  4. Optimizes the clipped GRPO surrogate + unbiased Schulman k3 KL penalty against
     the frozen SFT reference model strictly over completion tokens.

Usage:
  python rl_grpo.py --ckpt checkpoints/ron_v2_chat/ron_v2_assistant_chat_s42.pt \
                    --steps 200 --group-size 4 --save-ckpt checkpoints/ron_v2_rl/ron_v2_grpo.pt
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ron.cache import forward_cached
from ron.model import RONConfig, RONModel
from ron.tokenizer import get_tokenizer


# ---------------------------------------------------------------------------
# Procedural + Custom Verifiable Task Suite (zero reward-model hacking!)
# ---------------------------------------------------------------------------

def sample_builtin_task(rng: random.Random) -> Dict[str, str]:
    """Generate fresh verifiable math, tool-call, Python-coding, or instruction-following tasks."""
    kind = rng.choice(["arith", "word_math", "tool_call", "python_exec", "bullets", "json_kv"])
    if kind == "arith":
        op = rng.choice(["+", "-", "*"])
        if op == "*":
            a, b = rng.randint(2, 19), rng.randint(2, 15)
            ans = a * b
        elif op == "+":
            a, b = rng.randint(10, 250), rng.randint(10, 250)
            ans = a + b
        else:
            a = rng.randint(30, 300)
            b = rng.randint(5, a - 1)
            ans = a - b
        return {
            "type": "math",
            "prompt": f"User: Compute {a} {op} {b}. Put the final number in \\boxed{{answer}}.\nAssistant:",
            "answer": str(ans),
        }
    if kind == "word_math":
        a, b, c = rng.randint(3, 15), rng.randint(2, 8), rng.randint(1, 10)
        ans = a * b + c
        return {
            "type": "math",
            "prompt": (
                f"User: A box holds {a} apples. If you have {b} boxes and {c} extra apples, "
                f"how many apples do you have in total? Put the final number in \\boxed{{answer}}.\nAssistant:"
            ),
            "answer": str(ans),
        }
    if kind == "tool_call":
        spec = rng.choice([
            ("read_file", "path", rng.choice(["config.yaml", "main.py", "README.md"]), "Read the file {val}."),
            ("search_docs", "query", rng.choice(["RoPE scaling", "BitNet ternary", "CUDA graph"]), "Search the documentation for '{val}'."),
            ("run_python", "code", rng.choice(["print(2**10)", "print(sum(range(10)))"]), "Execute Python code: {val}"),
        ])
        tname, arg_k, arg_v, instr = spec
        return {
            "type": "tool_call",
            "prompt": (
                f"System: Available tools: read_file(path), search_docs(query), run_python(code). "
                f"Call a tool using <tool_call>{{\"name\": \"...\", \"arguments\": {{...}}}}</tool_call>.\n\n"
                f"User: {instr.format(val=arg_v)}\nAssistant:"
            ),
            "answer": json.dumps({"name": tname, "arg_key": arg_k, "arg_val": arg_v}),
        }
    if kind == "python_exec":
        c = rng.randint(2, 9)
        return {
            "type": "python_exec",
            "prompt": (
                f"User: Write a Python function `def f(x):` that returns `x * {c} + 1`. "
                f"Output only valid Python code.\nAssistant:"
            ),
            "answer": f"assert f(0) == 1 and f(3) == {3 * c + 1} and f(-2) == {-2 * c + 1}",
        }
    if kind == "bullets":
        n = rng.randint(2, 4)
        topic = rng.choice(["water", "plants", "gravity", "computers", "planets", "music", "books"])
        return {
            "type": "bullets",
            "prompt": f"User: List exactly {n} short bullet points starting with '- ' about {topic}.\nAssistant:",
            "answer": str(n),
        }
    # json_kv
    k1 = rng.choice(["name", "topic", "item"])
    k2 = rng.choice(["score", "count", "year"])
    return {
        "type": "json_kv",
        "prompt": f"User: Reply with a valid JSON object containing the keys \"{k1}\" and \"{k2}\".\nAssistant:",
        "answer": f"{k1},{k2}",
    }


def score_completion(task: Dict[str, str], completion: str) -> float:
    """Return exact verifiable reward in [0.0, 1.0]."""
    ttype = task.get("type", "exact")
    ans = str(task.get("answer", "")).strip()
    text = completion.strip()
    if not text:
        return 0.0

    if ttype == "math":
        r = 0.0
        boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
        if boxed:
            r += 0.2  # format bonus for using \boxed{}
            cand = re.findall(r"-?\d+", boxed[-1])
            if cand and cand[-1] == ans:
                return 1.0
        nums = re.findall(r"-?\d+", text)
        if nums and nums[-1] == ans:
            return max(r, 0.85)
        if ans in nums:
            return max(r, 0.35)
        return r

    if ttype == "bullets":
        target_n = int(ans)
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        bullets = [ln for ln in lines if ln.startswith("- ") or ln.startswith("* ")]
        if len(bullets) == target_n and len(lines) == target_n:
            return 1.0
        if len(bullets) == target_n:
            return 0.7
        if bullets:
            return max(0.1, 0.5 - 0.15 * abs(len(bullets) - target_n))
        return 0.0

    if ttype == "json_kv":
        req_keys = [k.strip() for k in ans.split(",") if k.strip()]
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            return 0.0
        try:
            obj = json.loads(m.group(0))
            if not isinstance(obj, dict):
                return 0.1
            hits = sum(1 for k in req_keys if k in obj)
            return 0.3 + 0.7 * (hits / max(len(req_keys), 1))
        except Exception:
            return 0.1

    if ttype == "tool_call":
        exp = json.loads(ans)
        m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.DOTALL)
        if not m:
            return 0.0
        r = 0.25  # valid tag wrapper
        try:
            obj = json.loads(m.group(1))
        except Exception:
            return r
        if not isinstance(obj, dict):
            return r
        r = 0.45  # valid JSON dict inside <tool_call>
        if obj.get("name") == exp["name"]:
            r += 0.25
        args = obj.get("arguments")
        if isinstance(args, dict) and exp["arg_key"] in args:
            r += 0.15
            if str(args[exp["arg_key"]]).strip() == str(exp["arg_val"]).strip():
                r += 0.15
        return min(1.0, r)

    if ttype == "python_exec":
        code = text
        m_fence = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL)
        if m_fence:
            code = m_fence.group(1).strip()
        if "def " not in code:
            return 0.0
        script = f"{code}\n\n{ans}\n"
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                capture_output=True,
                timeout=2.0,
                text=True,
            )
            return 1.0 if proc.returncode == 0 else 0.15
        except Exception:
            return 0.05

    if ttype == "contains":
        return 1.0 if ans.lower() in text.lower() else 0.0

    # exact
    return 1.0 if text.lower() == ans.lower() else 0.0


def load_custom_tasks(path: Path) -> List[Dict[str, str]]:
    tasks = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "prompt" in obj and "answer" in obj:
                tasks.append(obj)
    if not tasks:
        raise RuntimeError(f"No valid tasks in {path}")
    return tasks


# ---------------------------------------------------------------------------
# Fast Batched Rollout & Exact Completion Log-Prob Computation
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_group_rollouts(
    model: RONModel,
    prompt_ids: List[int],
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    eot_token: int,
    vocab_limit: int,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """Sample `G` completions in parallel for one prompt.

    Returns:
      seq_ids    : [G, L_total] full prompt + completion token IDs (padded with eot_token)
      comp_mask  : [G, L_total - 1] bool mask == True strictly on completion target positions
      comp_lens  : list of actual generated lengths per rollout
    """
    model.eval()
    max_ctx = model.cfg.max_seq_len
    p_len = len(prompt_ids)
    max_gen = min(max_new_tokens, max(1, max_ctx - p_len))

    seq = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0).expand(group_size, -1).clone()
    finished = torch.zeros(group_size, dtype=torch.bool, device=device)
    comp_lens = [max_gen] * group_size
    use_cache = model.cfg.routing_mode in ("static", "loop")
    cache = None

    for t in range(max_gen):
        if use_cache:
            inp = seq if t == 0 else seq[:, -1:]
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits, cache = forward_cached(model, inp, cache=cache)
            else:
                logits, cache = forward_cached(model, inp, cache=cache)
        else:
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits, _, _ = model(seq, sync_stats=False)
            else:
                logits, _, _ = model(seq, sync_stats=False)
        nxt_logits = logits[:, -1, :].float()
        if nxt_logits.shape[-1] > vocab_limit:
            nxt_logits[:, vocab_limit:] = float("-inf")
        nxt_logits = nxt_logits / max(temperature, 1e-4)

        if 0.0 < top_p < 1.0:
            sorted_l, sorted_i = torch.sort(nxt_logits, descending=True, dim=-1)
            probs_s = F.softmax(sorted_l, dim=-1)
            cum = torch.cumsum(probs_s, dim=-1)
            drop = cum > top_p
            drop[:, 1:] = drop[:, :-1].clone()
            drop[:, 0] = False
            sorted_l[drop] = float("-inf")
            nxt_logits = torch.full_like(nxt_logits, float("-inf"))
            nxt_logits.scatter_(-1, sorted_i, sorted_l)

        probs = F.softmax(nxt_logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1).squeeze(-1)  # [G]
        nxt = torch.where(finished, torch.full_like(nxt, eot_token), nxt)
        seq = torch.cat([seq, nxt.unsqueeze(-1)], dim=1)

        newly_done = (~finished) & (nxt == eot_token)
        for g in range(group_size):
            if newly_done[g]:
                comp_lens[g] = t + 1
        finished = finished | newly_done
        if finished.all():
            break

    total_len = seq.shape[1]
    comp_mask = torch.zeros((group_size, total_len - 1), dtype=torch.bool, device=device)
    for g in range(group_size):
        # Target at index (p_len - 1 + k) predicts completion token k
        end = min(p_len - 1 + comp_lens[g], total_len - 1)
        comp_mask[g, p_len - 1 : end] = True

    model.train()
    return seq, comp_mask, comp_lens


def compute_token_logprobs(
    model: RONModel,
    seq_ids: torch.Tensor,
    amp_dtype: Optional[torch.dtype],
) -> torch.Tensor:
    """Compute per-token log p(seq[t+1] | seq[:t+1]) of shape [B, L-1] in float32."""
    x = seq_ids[:, :-1]
    y = seq_ids[:, 1:]
    if amp_dtype is not None:
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            logits, _, _ = model(x, sync_stats=False)
    else:
        logits, _, _ = model(x, sync_stats=False)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verifiable-Reward GRPO RL trainer for RON-v2")
    parser.add_argument("--ckpt", type=str, required=True, help="Starting SFT checkpoint (.pt)")
    parser.add_argument("--save-ckpt", type=str, default=None, help="Output RL checkpoint path (.pt)")
    parser.add_argument("--tasks-jsonl", type=str, default=None, help="Optional JSONL of custom verifiable tasks")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--group-size", type=int, default=4, help="Completions sampled per prompt (G)")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--kl-beta", type=float, default=0.04, help="KL penalty weight against frozen SFT ref")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="GRPO/PPO ratio clip epsilon")
    parser.add_argument("--ppo-epochs", type=int, default=2, help="Policy gradient steps per rollout batch")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = RONConfig(**ckpt["cfg"])
    tok_name = ckpt.get("tokenizer", "smollm2" if cfg.vocab_size == 49152 else "gpt2")
    enc = get_tokenizer(tok_name)

    def _build_from_ckpt(freeze: bool = False) -> RONModel:
        m = RONModel(cfg).to(device)
        if ckpt.get("wrapped_mola") is not None:
            wm = ckpt["wrapped_mola"]
            m.wrap_with_mola(
                n_experts=wm["n_experts"], expert_rank=wm["expert_rank"],
                shift_precision=wm.get("shift_precision", "bf16"), freeze_base=False,
            )
            m = m.to(device)
        m.load_state_dict(ckpt["model_state_dict"])
        if freeze:
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
        else:
            m.train()
        return m

    policy = _build_from_ckpt(freeze=False)
    ref_model = _build_from_ckpt(freeze=True)

    opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=(device.type == "cuda"))
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

    custom_tasks = load_custom_tasks(Path(args.tasks_jsonl)) if args.tasks_jsonl else None
    print(f"RON-v2 GRPO Trainer | ckpt={args.ckpt} | G={args.group_size} | kl_beta={args.kl_beta} | lr={args.lr}")

    t0 = time.perf_counter()
    rew_hist: List[float] = []
    kl_hist: List[float] = []
    updated_steps = 0

    for step in range(1, args.steps + 1):
        task = rng.choice(custom_tasks) if custom_tasks else sample_builtin_task(rng)
        prompt_ids = enc.encode_ordinary(task["prompt"])
        if len(prompt_ids) >= cfg.max_seq_len - 8:
            prompt_ids = prompt_ids[-(cfg.max_seq_len - 8) :]

        seq_ids, comp_mask, comp_lens = sample_group_rollouts(
            policy,
            prompt_ids,
            group_size=args.group_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            eot_token=enc.eot_token,
            vocab_limit=enc.n_vocab,
            device=device,
            amp_dtype=amp_dtype,
        )

        # Decode completions and compute exact verifiable rewards
        p_len = len(prompt_ids)
        rewards = []
        for g in range(args.group_size):
            c_ids = seq_ids[g, p_len : p_len + comp_lens[g]].tolist()
            if c_ids and c_ids[-1] == enc.eot_token:
                c_ids = c_ids[:-1]
            c_txt = enc.decode(c_ids)
            rewards.append(score_completion(task, c_txt))

        r_t = torch.tensor(rewards, dtype=torch.float32, device=device)
        rew_hist.append(float(r_t.mean().item()))

        # Compute old & ref log-probs once (no grad)
        with torch.no_grad():
            old_lp = compute_token_logprobs(policy, seq_ids, amp_dtype)
            ref_lp = compute_token_logprobs(ref_model, seq_ids, amp_dtype)

        # Group-relative advantage (skip zero-variance groups unless KL-regularizing)
        r_std = r_t.std(unbiased=False)
        if r_std.item() < 1e-6:
            adv = torch.zeros_like(r_t)
        else:
            adv = (r_t - r_t.mean()) / (r_std + 1e-6)
            updated_steps += 1

        mask_f = comp_mask.float()
        tok_denom = mask_f.sum().clamp(min=1.0)
        last_kl = 0.0

        for _ in range(args.ppo_epochs):
            opt.zero_grad(set_to_none=True)
            new_lp = compute_token_logprobs(policy, seq_ids, amp_dtype)
            log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
            ratio = torch.exp(log_ratio)
            adv_tok = adv.unsqueeze(-1)

            surr1 = ratio * adv_tok
            surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_tok
            pg_loss = -(torch.minimum(surr1, surr2) * mask_f).sum() / tok_denom

            # Exact unbiased Schulman k3 KL(pi || pi_ref) >= 0
            log_ref_diff = (ref_lp - new_lp).clamp(-10.0, 10.0)
            kl_tok = torch.exp(log_ref_diff) - log_ref_diff - 1.0
            kl_loss = (kl_tok * mask_f).sum() / tok_denom

            loss = pg_loss + args.kl_beta * kl_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            last_kl = float(kl_loss.detach().item())

        kl_hist.append(last_kl)

        if step % args.log_every == 0 or step == args.steps:
            w = min(len(rew_hist), args.log_every)
            avg_r = sum(rew_hist[-w:]) / w
            avg_kl = sum(kl_hist[-w:]) / w
            dt = time.perf_counter() - t0
            print(
                f"  grpo step {step:4d}/{args.steps} | mean_reward={avg_r:.3f} | "
                f"kl={avg_kl:.4f} | active_groups={updated_steps}/{step} | wall={dt:.1f}s",
                flush=True,
            )

    if args.save_ckpt:
        out_p = Path(args.save_ckpt)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "preset": f"{ckpt.get('preset', 'ron_v2')}_grpo",
            "tokenizer": tok_name,
            "seed": args.seed,
            "step": args.steps,
            "val_ce": ckpt.get("val_ce", 0.0),
            "val_ppl": ckpt.get("val_ppl", 0.0),
            "grpo_mean_reward": sum(rew_hist) / max(len(rew_hist), 1),
            "cfg": asdict(cfg),
            "summary": policy.honest_summary(),
            "wrapped_mola": ckpt.get("wrapped_mola"),
            "model_state_dict": policy.state_dict(),
        }
        torch.save(payload, out_p)
        print(f"[grpo] Saved RL checkpoint -> {out_p}")


if __name__ == "__main__":
    main()
