"""Interactive & batch text generator for trained RON checkpoints.

Supports:
  - Single checkpoint sampling:
      python generate.py --ckpt checkpoints/ron_wide_10L_s42.pt --prompt "Once upon a time,"
  - Side-by-side comparison across multiple checkpoints:
      python generate.py --compare checkpoints/stage1_dense_s42.pt checkpoints/ron_wide_10L_s42.pt
  - Interactive prompt REPL:
      python generate.py --ckpt checkpoints/ron_wide_10L_s42.pt --interactive
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import tiktoken
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ron.cache import RONInferenceCache, forward_cached
from ron.model import RONConfig, RONModel
from ron.tokenizer import RONTokenizer, get_tokenizer


DEFAULT_PROMPTS = [
    "Once upon a time, there was a little girl named Lily who loved to",
    "One sunny morning, a small brown dog found a shiny red ball in the garden.",
    "Tom was very excited because today was his birthday, and his mom had",
    "In a quiet forest lived a tiny blue bird who could not fly yet.",
]


def load_checkpoint(path: Path, device: torch.device) -> Tuple[RONModel, Dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = RONConfig(**ckpt["cfg"])
    model = RONModel(cfg).to(device)
    if ckpt.get("wrapped_mola") is not None:
        wm = ckpt["wrapped_mola"]
        model.wrap_with_mola(
            n_experts=wm["n_experts"], expert_rank=wm["expert_rank"],
            shift_precision=wm.get("shift_precision", "bf16"), freeze_base=False,
        )
        model = model.to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def _sample_next_token(
    logits: torch.Tensor,
    generated_ids: List[int],
    temperature: float,
    top_k: int,
    top_p: float,
    rep_penalty: float,
    generator: torch.Generator,
) -> int:
    logits = logits.float().clone()
    if rep_penalty != 1.0 and generated_ids:
        for tid in set(generated_ids[-64:]):
            if logits[tid] > 0:
                logits[tid] /= rep_penalty
            else:
                logits[tid] *= rep_penalty

    if temperature <= 0.0:
        return int(torch.argmax(logits).item())

    logits = logits / temperature

    if top_k > 0 and top_k < logits.numel():
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[-1]] = float("-inf")

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        mask = cumprobs > top_p
        mask[1:] = mask[:-1].clone()
        mask[0] = False
        sorted_logits[mask] = float("-inf")
        logits = torch.full_like(logits, float("-inf"))
        logits.scatter_(0, sorted_idx, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    next_id = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(next_id.item())


@torch.no_grad()
def generate_text(
    model: RONModel,
    enc: RONTokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 160,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.92,
    rep_penalty: float = 1.1,
    seed: int = 42,
    stop_on_eot: bool = True,
    use_cudagraph: bool = True,
    use_cache: bool = True,
) -> Tuple[str, int, float]:
    prompt_ids = enc.encode_ordinary(prompt)
    if not prompt_ids:
        prompt_ids = [enc.eot_token]
    ids = list(prompt_ids)
    max_ctx = model.cfg.max_seq_len
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Fast stateful KV + KDA/Mamba-3 incremental cache path (O(T) decode instead of O(T^2)!)
    if use_cache and model.cfg.routing_mode in ("static", "loop"):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        prefill = torch.tensor([ids[-max_ctx:]], dtype=torch.long, device=device)
        if amp_dtype is not None:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits, cache = forward_cached(model, prefill, cache=None)
        else:
            logits, cache = forward_cached(model, prefill, cache=None)
        next_logits = logits[0, -1, :]

        generated = 0
        for _ in range(max_new_tokens):
            if next_logits.shape[0] > enc.n_vocab:
                next_logits = next_logits.clone()
                next_logits[enc.n_vocab :] = float("-inf")
            next_id = _sample_next_token(
                next_logits,
                ids[len(prompt_ids) :],
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                rep_penalty=rep_penalty,
                generator=gen,
            )
            if stop_on_eot and next_id == enc.eot_token:
                break
            ids.append(next_id)
            generated += 1
            if stop_on_eot and generated >= 8:
                tail = enc.decode(ids[-8:])
                if "<|endoftext|>" in tail:
                    break
            if generated < max_new_tokens:
                step_tok = torch.tensor([[next_id]], dtype=torch.long, device=device)
                if amp_dtype is not None:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        logits, cache = forward_cached(model, step_tok, cache=cache)
                else:
                    logits, cache = forward_cached(model, step_tok, cache=cache)
                next_logits = logits[0, -1, :]

        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = max(time.perf_counter() - t0, 1e-6)
        text = enc.decode(ids)
        if stop_on_eot and "<|endoftext|>" in text:
            text = text.split("<|endoftext|>")[0].rstrip()
        return text, generated, generated / dt

    # Fallback: fixed-shape CUDA-Graphed full-window forward (for legacy/dynamic models)
    # (eliminates Windows WDDM kernel-launch overhead -> ~8-15x faster generation!)
    can_graph = (
        use_cudagraph
        and device.type == "cuda"
        and model.cfg.routing_mode in ("static", "loop")
        and model.cfg.moe_experts <= 1
    )
    cg_cache = getattr(model, "_gen_cg_cache", None)
    if can_graph and cg_cache is None:
        static_ctx = torch.zeros((1, max_ctx), dtype=torch.long, device=device)
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            for _ in range(2):
                if amp_dtype is not None:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        model(static_ctx, sync_stats=False)
                else:
                    model(static_ctx, sync_stats=False)
        torch.cuda.current_stream(device).wait_stream(s)
        torch.cuda.synchronize(device)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    static_logits, _, _ = model(static_ctx, sync_stats=False)
            else:
                static_logits, _, _ = model(static_ctx, sync_stats=False)
        torch.cuda.synchronize(device)
        cg_cache = (cg, static_ctx, static_logits)
        model._gen_cg_cache = cg_cache

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    generated = 0
    for _ in range(max_new_tokens):
        window = ids[-max_ctx:]
        cur_len = len(window)
        if cg_cache is not None:
            cg, static_ctx, static_logits = cg_cache
            static_ctx[0, :cur_len].copy_(torch.tensor(window, dtype=torch.long, device=device))
            cg.replay()
            next_logits = static_logits[0, cur_len - 1, :]
        else:
            ctx = torch.tensor([window], dtype=torch.long, device=device)
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits, _, _ = model(ctx, sync_stats=False)
            else:
                logits, _, _ = model(ctx, sync_stats=False)
            next_logits = logits[0, -1, :]
        # Mask padded vocab entries above GPT-2's 50257 tokens
        if next_logits.shape[0] > enc.n_vocab:
            next_logits = next_logits.clone()
            next_logits[enc.n_vocab :] = float("-inf")

        next_id = _sample_next_token(
            next_logits,
            ids[len(prompt_ids) :],
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            rep_penalty=rep_penalty,
            generator=gen,
        )
        if stop_on_eot and next_id == enc.eot_token:
            break
        ids.append(next_id)
        generated += 1

        if stop_on_eot and generated >= 8:
            tail = enc.decode(ids[-8:])
            if "<|endoftext|>" in tail:
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = max(time.perf_counter() - t0, 1e-6)
    text = enc.decode(ids)
    if stop_on_eot and "<|endoftext|>" in text:
        text = text.split("<|endoftext|>")[0].rstrip()
    return text, generated, generated / dt


def format_card(ckpt: Dict, path: Path) -> str:
    s = ckpt.get("summary", {})
    return (
        f"{ckpt.get('preset', path.stem)} | step={ckpt.get('step', '?')} | "
        f"val_ce={ckpt.get('val_ce', 0):.3f} (ppl={ckpt.get('val_ppl', 0):.1f}) | "
        f"dep={s.get('deployed_mb', 0):.2f}MB (ffn={s.get('ffn_deployed_mb', 0):.2f}MB, "
        f"bpw={s.get('ffn_bpw_raw', 0):.2f}/{s.get('ffn_bpw_total', 0):.2f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from trained RON checkpoints")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to a single .pt checkpoint")
    parser.add_argument("--compare", nargs="+", default=None, help="Paths to 2+ .pt checkpoints for side-by-side comparison")
    parser.add_argument("--prompt", action="append", default=None, help="Prompt string (can pass multiple times)")
    parser.add_argument("--interactive", action="store_true", help="Interactive prompt loop")
    parser.add_argument("--chat", action="store_true", help="Interactive User/Assistant chat loop for SFT checkpoints")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--rep-penalty", type=float, default=1.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-stop-eot", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    ckpt_paths = []
    if args.compare:
        ckpt_paths = [Path(p) for p in args.compare]
    elif args.ckpt:
        ckpt_paths = [Path(args.ckpt)]
    else:
        raise SystemExit("Provide either --ckpt <path> or --compare <path1> <path2> ...")

    device = torch.device(args.device)

    models = []
    for p in ckpt_paths:
        m, ckpt = load_checkpoint(p, device)
        tok_name = ckpt.get("tokenizer", "smollm2" if m.cfg.vocab_size == 49152 else "gpt2")
        enc = get_tokenizer(tok_name)
        print(f"[loaded] {format_card(ckpt, p)} | tok={tok_name}")
        models.append((p, m, ckpt, enc))

    if args.chat:
        print("\nInteractive RON Assistant Chat (Ctrl+C or empty line to quit)")
        while True:
            try:
                user_msg = input("\nUser> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_msg:
                break
            prompt = f"User: {user_msg}\nAssistant:"
            for p, m, ckpt, enc in models:
                text, n_tok, tps = generate_text(
                    m, enc, prompt, device,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    rep_penalty=args.rep_penalty,
                    seed=args.seed,
                    stop_on_eot=not args.no_stop_eot,
                )
                reply = text[len(prompt):].strip() if text.startswith(prompt) else text
                print(f"\nAssistant ({ckpt.get('preset', p.stem)}, {n_tok} tok @ {tps:.1f} tok/s)>\n{reply}")
        return

    if args.interactive:
        print("\nInteractive RON Generator (Ctrl+C or empty line to quit)")
        while True:
            try:
                prompt = input("\nPrompt> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not prompt:
                break
            for p, m, ckpt, enc in models:
                text, n_tok, tps = generate_text(
                    m, enc, prompt, device,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    top_p=args.top_p,
                    rep_penalty=args.rep_penalty,
                    seed=args.seed,
                    stop_on_eot=not args.no_stop_eot,
                )
                print(f"\n--- {ckpt.get('preset', p.stem)} ({n_tok} tok @ {tps:.1f} tok/s) ---")
                print(text)
        return

    prompts = args.prompt if args.prompt else DEFAULT_PROMPTS
    for idx, prompt in enumerate(prompts):
        print("\n" + "=" * 90)
        print(f"PROMPT {idx + 1}: {prompt}")
        print("=" * 90)
        for p, m, ckpt, enc in models:
            text, n_tok, tps = generate_text(
                m, enc, prompt, device,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                rep_penalty=args.rep_penalty,
                seed=args.seed + idx,
                stop_on_eot=not args.no_stop_eot,
            )
            print(f"\n[{ckpt.get('preset', p.stem)} | val_ppl={ckpt.get('val_ppl', 0):.1f} | {n_tok} tok @ {tps:.1f} tok/s]")
            print(text)


if __name__ == "__main__":
    main()
