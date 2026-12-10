# Data, licenses, and credits

This repository contains **code, configuration, and summary results only**. No training data, tokenized shards, tokenizer caches, or model checkpoints are committed (see `.gitignore`). The scripts download the data themselves, and each dataset stays under its own license.

## Training and evaluation data

| Dataset (Hugging Face ID) | Used by | License / terms |
|---|---|---|
| `HuggingFaceTB/smollm-corpus` (fineweb-edu-dedup, cosmopedia-v2, python-edu) | `prepare_curated.py` | ODC-By 1.0 |
| `HuggingFaceTB/finemath` | `prepare_curated.py` | ODC-By 1.0 |
| `HuggingFaceTB/smoltalk` | `prepare_curated.py` | Apache-2.0 for the new subsets; the other subsets keep their source licenses (see the dataset card) |
| `common-pile/project_gutenberg_filtered` | `prepare_curated.py` | Public-domain books (see the dataset card for its licensing caveats) |
| `openbmb/UltraData-SFT-Agent-2609` | `prepare_curated.py` | Apache-2.0 |
| `roneneldan/TinyStories` | `train.py` | CDLA-Sharing-1.0 |
| `institutional/institutional-books-hl-metadata`, `institutional/institutional-books-hl-enriched-text` | `ron/institutional_curation.py`, `prepare_curated.py` | **Gated, Early-Access terms** (see below) |

### Institutional Books (gated)

*Institutional Books* is provided by the Institutional Data Initiative, with source material contributed by Harvard Library, and is available at <https://institutional.org/institutional-books>.

Its Early-Access terms allow **noncommercial use only** and **forbid redistribution** of the data or of derivatives that substantially reproduce it. This repo includes only the curation *code* (metadata filters and allowlist logic) and aggregate results. It includes no text, volume lists, or tokenized shards. To reproduce the run, request access on Hugging Face and set `HF_TOKEN`. Do not commit anything generated under `data/` from this corpus.

## Tokenizers

| Tokenizer | License |
|---|---|
| SmolLM2 (`HuggingFaceTB/SmolLM2-135M`) | Apache-2.0 |
| GPT-2 (`openai-community/gpt2`) | MIT |

## Connectome data (router experiments)

The scripts read these datasets from `data/connectome/`, which is not committed. Download them from the original sources.

- **C. elegans:** Varshney, Chen, Paniagua, Hall & Chklovskii (2011), *Structural properties of the Caenorhabditis elegans neuronal network*, PLoS Comput. Biol. 7(2): e1001066. Obtained via the OpenWorm `VarshneyEtAl2011` data repository. GABAergic neuron identities follow McIntire et al. (1993), *Nature* 364: 337–341.
- **Macaque cortex:** Markov et al. (2014), *A weighted and directed interareal connectivity matrix for macaque cerebral cortex*, Cerebral Cortex 24(1): 17–36, via the `seanfw/macaque_hierarchy` repository.

## Ideas this work builds on

The mixers, kernels, and quantizers here are independent re-implementations. As far as we know, no third-party source code is vendored. The designs draw on the following published work:

- Gated DeltaNet / Kimi Delta Attention (KDA): delta-rule linear attention with gating.
- DeepSeek compressed / sparse attention (CSA/DSA) and multi-head latent attention (MLA).
- LittleBit: extreme low-bit factorized quantization.
- BitNet b1.58: ternary weights.
- Mamba-style selective state-space mixers, and Engram-style conditional memory.
- Lambert-W deformation of adjacent hyperoperations: the author's companion `operator_theory` repository (papers and Lean 4 formalization).

If you notice a missing citation or a license problem, please open an issue.
