"""Honest, multi-axis capability diagnostic for RON-v2 Assistant (250M vs 30M).

Tests six concrete axes with zero cherry-picking:
  1. Zero-shot factual/science/code multiple-choice (20 4-way MCQs, chance = 25%)
  2. Few-shot in-context learning (opposites, capitals, simple arithmetic, patterns)
  3. In-context Needle-in-a-Haystack retrieval (short & medium distractor distance)
  4. Long-context 8x-extrapolation check (8 x 4,096 = 32k tokens, chunk512 vs native4k)
  5. Python code completion + AST syntax validity check
  6. Unfiltered sampled completions across 5 diverse domains (temp=0.65, rep=1.15)
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import tiktoken
import torch
import torch.nn.functional as F

from generate import load_checkpoint


# 20 clean 4-way MCQs (chance = 25.0%): (prompt, [choices], correct_idx)
MCQ_20: List[Tuple[str, List[str], int]] = [
    ("Water freezes at zero degrees", [" Celsius", " Kelvin", " miles", " volts"], 0),
    ("The planet closest to the Sun is", [" Mercury", " Jupiter", " Saturn", " Neptune"], 0),
    ("Plants absorb carbon dioxide and release", [" oxygen", " iron", " plastic", " uranium"], 0),
    ("The capital city of France is", [" Paris", " Tokyo", " Cairo", " Lima"], 0),
    ("In Python, a list is defined using", [" square brackets", " semicolons", " arrows", " hash tags"], 0),
    ("The powerhouse of a biological cell is the", [" mitochondria", " telescope", " volcano", " compass"], 0),
    ("Sound travels faster through solids than through", [" air", " steel", " rock", " diamond"], 0),
    ("In binary, the decimal number 2 is written as", [" 10", " 99", " 42", " 77"], 0),
    ("A triangle always has three", [" sides", " wheels", " moons", " oceans"], 0),
    ("Humans breathe using organs called", [" lungs", " roots", " wings", " petals"], 0),
    ("Earth orbits around the", [" Sun", " Moon", " Mars", " Venus"], 0),
    ("The chemical symbol for gold is", [" Au", " Pb", " Na", " Cl"], 0),
    ("In Python, the keyword used to define a function is", [" def", " var", " int", " struct"], 0),
    ("Gravity pulls objects toward the center of the", [" Earth", " cloud", " river", " forest"], 0),
    ("A year on Earth has approximately 365", [" days", " hours", " seconds", " centuries"], 0),
    ("Blood is pumped throughout the body by the", [" heart", " elbow", " tooth", " fingernail"], 0),
    ("In computing, CPU stands for Central Processing", [" Unit", " Umbrella", " University", " Union"], 0),
    ("Ice is the solid form of", [" water", " sand", " wood", " copper"], 0),
    ("The largest ocean on Earth is the", [" Pacific", " Sahara", " Amazon", " Alps"], 0),
    ("An octagon is a polygon with eight", [" sides", " colors", " flavors", " rivers"], 0),
]

# Few-shot ICL induction probes: (prompt, expected_substring_lower)
ICL_PROBES: List[Tuple[str, str]] = [
    ("hot -> cold\nbig -> small\nfast -> slow\nup ->", "down"),
    ("dog -> animal\nrose -> flower\napple -> fruit\ncarrot ->", "vegetable"),
    ("France -> Paris\nJapan -> Tokyo\nItaly -> Rome\nGermany ->", "berlin"),
    ("1 + 1 = 2\n2 + 2 = 4\n3 + 3 = 6\n4 + 4 =", "8"),
    ("cat -> CAT\ndog -> DOG\nsun -> SUN\nbox ->", "BOX"),
    ("Monday, Tuesday, Wednesday, Thursday,", "friday"),
    ("A, B, C, D, E, F,", "g"),
    ("10, 20, 30, 40, 50,", "60"),
]

# In-context needle retrieval probes
HAYSTACK_FILLER = (
    "Modern software engineering relies on careful modular design, automated testing, "
    "and version control systems so teams can iterate safely without introducing regressions. "
    "When systems grow larger, clear documentation and reproducible builds become essential. "
)

NIAH_PROBES: List[Tuple[str, str, int]] = [
    # (fact_sentence, query_prefix, n_filler_repeats)
    ("Note: The vault passkey is Emerald.", "Question: What is the vault passkey?\nAnswer: The vault passkey is", 0),
    ("Note: The vault passkey is Emerald.", "Question: What is the vault passkey?\nAnswer: The vault passkey is", 2),
    ("Note: The vault passkey is Emerald.", "Question: What is the vault passkey?\nAnswer: The vault passkey is", 5),
    ("Record: The station captain is Marcus.", "Based on the record above, the station captain is", 0),
    ("Record: The station captain is Marcus.", "Based on the record above, the station captain is", 2),
    ("Record: The station captain is Marcus.", "Based on the record above, the station captain is", 5),
    ("Fact: The launch code is 7492.", "Repeating from the fact above, the launch code is", 0),
    ("Fact: The launch code is 7492.", "Repeating from the fact above, the launch code is", 3),
]


@torch.no_grad()
def completion_logprob(model, enc, prompt: str, completion: str, device: torch.device) -> float:
    """Mean log-prob per token of `completion` conditioned on `prompt`."""
    p_ids = enc.encode(prompt)
    c_ids = enc.encode(completion)
    ids = p_ids + c_ids
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits, _, _ = model(x, sync_stats=False)
    log_p = F.log_softmax(logits[0].float(), dim=-1)
    start = len(p_ids) - 1
    total = 0.0
    for i, tid in enumerate(c_ids):
        total += float(log_p[start + i, tid].item())
    return total / max(len(c_ids), 1)


@torch.no_grad()
def eval_mcq(model, enc, device: torch.device) -> Tuple[int, int, float]:
    correct = 0
    margins = []
    for prompt, choices, ans_idx in MCQ_20:
        scores = [completion_logprob(model, enc, prompt, c, device) for c in choices]
        pred = int(np.argmax(scores))
        if pred == ans_idx:
            correct += 1
        other = max(s for i, s in enumerate(scores) if i != ans_idx)
        margins.append(scores[ans_idx] - other)
    return correct, len(MCQ_20), float(np.mean(margins))


@torch.no_grad()
def generate_text(
    model,
    enc,
    prompt: str,
    device: torch.device,
    max_new: int = 80,
    temp: float = 0.0,
    top_p: float = 0.9,
    rep_penalty: float = 1.0,
    seed: int = 42,
) -> str:
    ids = enc.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    out: List[int] = []
    for _ in range(max_new):
        if x.shape[1] > model.cfg.max_seq_len:
            x_in = x[:, -model.cfg.max_seq_len :]
        else:
            x_in = x
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, _, _ = model(x_in, sync_stats=False)
        last = logits[0, -1].float().clone()
        if rep_penalty != 1.0 and out:
            for tid in set(out[-64:]):
                if last[tid] > 0:
                    last[tid] /= rep_penalty
                else:
                    last[tid] *= rep_penalty
        if temp <= 0.0:
            nxt = int(last.argmax().item())
        else:
            last = last / temp
            sorted_logits, sorted_idx = torch.sort(last, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            mask = cum > top_p
            mask[0] = False
            sorted_logits[mask] = -1e9
            probs = F.softmax(sorted_logits, dim=-1)
            pick = int(torch.multinomial(probs, 1, generator=gen).item())
            nxt = int(sorted_idx[pick].item())
        if nxt == enc.eot_token:
            break
        out.append(nxt)
        x = torch.cat([x, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
    return enc.decode(out)


@torch.no_grad()
def eval_long_context_8x(model, val_path: Path, device: torch.device, n_spans: int = 8) -> Tuple[float, float]:
    """Compare chunked 512 vs native 4,096 CE on 8 disjoint 4,096-token spans (32k tokens)."""
    toks = np.memmap(val_path, dtype=np.uint16, mode="r")
    chunk_ce, native_ce = 0.0, 0.0
    L = 4096
    for s in range(n_spans):
        base = s * (L + 1)
        arr = toks[base : base + L + 1].astype(np.int64)
        x_full = torch.from_numpy(arr[:-1]).unsqueeze(0).to(device)
        y_full = torch.from_numpy(arr[1:]).unsqueeze(0).to(device)
        # Native 4k
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss_4k, _ = model(x_full, y_full, sync_stats=False)
        native_ce += float(loss_4k.item())
        # Chunked 512
        c_tot = 0.0
        for c in range(8):
            xc = x_full[:, c * 512 : (c + 1) * 512]
            yc = y_full[:, c * 512 : (c + 1) * 512]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, lc, _ = model(xc, yc, sync_stats=False)
            c_tot += float(lc.item()) / 8.0
        chunk_ce += c_tot
    return chunk_ce / n_spans, native_ce / n_spans


def main() -> None:
    dev = torch.device("cuda")
    enc = tiktoken.get_encoding("gpt2")

    m30, _ = load_checkpoint(Path(r"D:\another_llm\checkpoints\ron_v2_30m\ron_v2_assistant_s42.pt"), dev)
    m250, _ = load_checkpoint(Path(r"D:\another_llm\checkpoints\ron_v2_250m\ron_v2_assistant_s42.pt"), dev)

    print("=" * 84)
    print("RON-v2 ASSISTANT (250M TOKENS) — HONEST CAPABILITY DIAGNOSTIC")
    print("=" * 84)

    # 1. Zero-shot MCQ
    c30, tot, m30_margin = eval_mcq(m30, enc, dev)
    c250, _, m250_margin = eval_mcq(m250, enc, dev)
    print("\n[1] ZERO-SHOT 4-WAY MULTIPLE CHOICE (20 Science/World/Python Qs; chance = 25.0%)")
    print(f"    30M  ckpt: {c30:2d}/{tot} ({100*c30/tot:5.1f}%) | mean logp margin vs best distractor = {m30_margin:+.2f}")
    print(f"    250M ckpt: {c250:2d}/{tot} ({100*c250/tot:5.1f}%) | mean logp margin vs best distractor = {m250_margin:+.2f}")
    # Show misses on 250M so it's 100% transparent
    misses = []
    for prompt, choices, ans_idx in MCQ_20:
        scores = [completion_logprob(m250, enc, prompt, c, dev) for c in choices]
        pred = int(np.argmax(scores))
        if pred != ans_idx:
            misses.append((prompt, choices[ans_idx], choices[pred]))
    if misses:
        print("    250M misses:")
        for p, right, wrong in misses:
            print(f"      - {p!r}: picked {wrong!r} (correct: {right!r})")

    # 2. Few-shot ICL
    print("\n[2] FEW-SHOT IN-CONTEXT PATTERN INDUCTION (greedy, 250M vs 30M)")
    hits_30, hits_250 = 0, 0
    for prompt, expected in ICL_PROBES:
        out30 = generate_text(m30, enc, prompt, dev, max_new=6, temp=0.0).strip().split("\n")[0]
        out250 = generate_text(m250, enc, prompt, dev, max_new=6, temp=0.0).strip().split("\n")[0]
        ok30 = expected.lower() in out30.lower() if expected != "BOX" else ("BOX" in out30)
        ok250 = expected.lower() in out250.lower() if expected != "BOX" else ("BOX" in out250)
        hits_30 += int(ok30)
        hits_250 += int(ok250)
        last_line = prompt.splitlines()[-1]
        print(f"    {last_line:<32} | want={expected:<10} | 30M={out30[:16]!r:<18} | 250M={out250[:16]!r:<18} [{'PASS' if ok250 else 'fail'}]")
    print(f"    ICL Score: 30M = {hits_30}/{len(ICL_PROBES)} | 250M = {hits_250}/{len(ICL_PROBES)}")

    # 3. Needle-in-a-Haystack In-Context Retrieval
    print("\n[3] IN-CONTEXT NEEDLE-IN-A-HAYSTACK RETRIEVAL (greedy, 250M)")
    niah_hits = 0
    for fact, q, reps in NIAH_PROBES:
        ctx = fact + "\n" + (HAYSTACK_FILLER * reps) + ("\n" if reps > 0 else "") + q
        n_tok = len(enc.encode(ctx))
        target = fact.rstrip(".").split()[-1]
        out = generate_text(m250, enc, ctx, dev, max_new=8, temp=0.0).strip().split("\n")[0]
        ok = target.lower() in out.lower()
        niah_hits += int(ok)
        print(f"    dist={n_tok:3d} tok | needle={target:<8} -> {out[:30]!r:<32} [{'PASS' if ok else 'fail'}]")
    print(f"    NIAH Exact Retrieval: {niah_hits}/{len(NIAH_PROBES)}")

    # 4. Long-Context 8x Extrapolation Check
    c512, n4k = eval_long_context_8x(m250, Path(r"D:\another_llm\data\edu_pilot\val.bin"), dev, n_spans=8)
    print("\n[4] 8x LONG-CONTEXT EXTRAPOLATION (32k tokens on edu_pilot/val.bin, trained at seq=512)")
    print(f"    250M ckpt: chunk512={c512:.4f} (PPL {math.exp(c512):.2f}) | native4k={n4k:.4f} (PPL {math.exp(n4k):.2f}) | 8x drift={n4k - c512:+.4f} nats")

    # 5. Python Code Completion + AST Syntax Check
    print("\n[5] PYTHON CODE COMPLETION (temp=0.4, rep=1.12, AST parse check)")
    code_prompts = [
        'def is_even(n: int) -> bool:\n    """Return True if n is even."""\n',
        'def clamp(x: float, lo: float, hi: float) -> float:\n    """Clamp x to [lo, hi]."""\n',
        'def word_count(text: str) -> dict:\n    """Count word frequencies in text."""\n',
    ]
    valid_ast = 0
    for cp in code_prompts:
        comp = generate_text(m250, enc, cp, dev, max_new=90, temp=0.4, top_p=0.9, rep_penalty=1.12, seed=42)
        # Keep up to next top-level def/class or blank line after function body
        full = cp + comp
        lines = full.splitlines()
        body_lines = lines[:2]
        for ln in lines[2:]:
            if ln.strip() and not ln.startswith((" ", "\t")):
                break
            body_lines.append(ln)
        fn_src = "\n".join(body_lines)
        try:
            ast.parse(fn_src)
            ok_ast = True
        except SyntaxError:
            ok_ast = False
        valid_ast += int(ok_ast)
        print(f"    --- [AST {'VALID' if ok_ast else 'INVALID'}] ---")
        print(fn_src)
    print(f"    AST-valid Python functions: {valid_ast}/{len(code_prompts)}")

    # 6. Diverse Unfiltered Sampled Completions
    print("\n[6] UNFILTERED SAMPLED COMPLETIONS (temp=0.65, top_p=0.9, rep_penalty=1.15)")
    diverse = [
        ("Science", "Gravity is a fundamental force of nature that"),
        ("History", "The invention of the printing press in the 15th century changed"),
        ("Tutorial", "To debug a slow Python script, the first step is to"),
        ("Story", "On a foggy autumn morning, Maya opened the brass compass and noticed"),
        ("Math/Logic", "If a train travels at 60 miles per hour for 3 hours, the total distance"),
    ]
    for tag, pr in diverse:
        out = generate_text(m250, enc, pr, dev, max_new=85, temp=0.65, top_p=0.9, rep_penalty=1.15, seed=7)
        print(f"\n    [{tag}] {pr}{out}")


if __name__ == "__main__":
    main()
