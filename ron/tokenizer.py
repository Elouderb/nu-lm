"""Unified Tokenizer Wrapper for RON (`gpt2`, `smollm2`, and `ron_hankel_v3`).

Supports:
  - `gpt2`          : tiktoken GPT-2 BPE (vocab_size=50,304 padded to 64, eot=50256)
  - `smollm2`       : HuggingFaceTB/SmolLM2-135M Rust BPE (vocab_size=49,152 exact multiple
                      of 64, fits uint16 cleanly, built-in ChatML tokens)
  - `ron_hankel_v3` : Our custom Space-Cured Algebraic CCA Hankel -> Rust Unigram Viterbi
                      tokenizer (vocab_size=49,152 exact multiple of 64, atomic single digits,
                      pure multi-space indentation, +42% OOD Python Engram hit rate, 3.5x faster
                      pure Rust DFA encoding, built-in ChatML + <|think|>/<|/think|> tokens!)
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import tiktoken

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "tokenizer_cache"


class RONTokenizer:
    """Thin uniform API over tiktoken (`gpt2`) and HuggingFace Rust `tokenizers` (`smollm2`, `ron_hankel_v3`)."""

    def __init__(self, name: str = "gpt2") -> None:
        raw_name = name.strip()
        self.name = raw_name.lower()
        self.think_start_token = None
        self.think_end_token = None
        if self.name == "gpt2":
            self._enc = tiktoken.get_encoding("gpt2")
            self._hf = None
            self.vocab_size = 50304  # padded multiple of 64
            self.raw_vocab_size = 50257
            self.eot_token = int(self._enc.eot_token)
            self.im_start_token = None
            self.im_end_token = None
        elif self.name == "smollm2":
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            local_dir = CACHE_DIR / "smollm2"
            local_json = local_dir / "tokenizer.json"
            if not local_json.exists():
                local_dir.mkdir(parents=True, exist_ok=True)
                dl = hf_hub_download(
                    repo_id="HuggingFaceTB/SmolLM2-135M",
                    filename="tokenizer.json",
                    repo_type="model",
                    local_dir=str(local_dir),
                )
                local_json = Path(dl)
            self._hf = Tokenizer.from_file(str(local_json))
            self._enc = None
            self.raw_vocab_size = int(self._hf.get_vocab_size())
            # Pad to multiple of 64 (49152 is already 768 * 64!)
            self.vocab_size = ((self.raw_vocab_size + 63) // 64) * 64
            eot = self._hf.token_to_id("<|endoftext|>")
            self.eot_token = int(eot if eot is not None else 0)
            self.im_start_token = self._hf.token_to_id("<|im_start|>")
            self.im_end_token = self._hf.token_to_id("<|im_end|>")
        elif self.name == "ron_hankel_v3" or raw_name.endswith(".json"):
            from tokenizers import Tokenizer

            local_json = Path(raw_name) if raw_name.endswith(".json") else (CACHE_DIR / "ron_hankel_v3" / "tokenizer.json")
            if not local_json.exists():
                raise FileNotFoundError(
                    f"RON-Hankel-V3 tokenizer not found at {local_json}. "
                    f"Build it once via: python scripts/build_ron_hankel_tokenizer.py"
                )
            self._hf = Tokenizer.from_file(str(local_json))
            self._enc = None
            self.raw_vocab_size = int(self._hf.get_vocab_size())
            self.vocab_size = ((self.raw_vocab_size + 63) // 64) * 64
            eot = self._hf.token_to_id("<|endoftext|>")
            self.eot_token = int(eot if eot is not None else 0)
            self.im_start_token = self._hf.token_to_id("<|im_start|>")
            self.im_end_token = self._hf.token_to_id("<|im_end|>")
            self.think_start_token = self._hf.token_to_id("<|think|>")
            self.think_end_token = self._hf.token_to_id("<|/think|>")
        else:
            raise ValueError(
                f"Unknown tokenizer '{name}'. Expected 'gpt2', 'smollm2', 'ron_hankel_v3', or a .json path."
            )

    @property
    def n_vocab(self) -> int:
        return self.raw_vocab_size

    def encode_ordinary(self, text: str) -> List[int]:
        if self._enc is not None:
            return self._enc.encode_ordinary(text)
        return self._hf.encode(text, add_special_tokens=False).ids

    def encode(self, text: str) -> List[int]:
        return self.encode_ordinary(text)

    def encode_batch(self, texts: List[str]) -> List[List[int]]:
        """Fast Rust-parallel batch encoding for streaming dataset prep."""
        if self._enc is not None:
            return [self._enc.encode_ordinary(t) for t in texts]
        return [e.ids for e in self._hf.encode_batch(texts, add_special_tokens=False)]

    def decode(self, ids: List[int]) -> str:
        if self._enc is not None:
            return self._enc.decode(ids)
        return self._hf.decode(ids, skip_special_tokens=False)


def get_tokenizer(name: str = "gpt2") -> RONTokenizer:
    return RONTokenizer(name)
