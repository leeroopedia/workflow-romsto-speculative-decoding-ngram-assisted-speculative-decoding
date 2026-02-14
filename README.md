# N-gram Assisted Speculative Decoding (NASD)

> Accelerate LLM inference using a lightweight n-gram storage as a drafter — no second neural network required.

## Overview

### What is this?

N-gram Assisted Speculative Decoding (NASD) is a technique that speeds up text generation from large language models by replacing the traditional "drafter" neural network with a simple count-based n-gram lookup table. Instead of loading a second, smaller model to propose draft tokens, NASD builds a table of token patterns observed so far and uses it to predict what comes next — making the drafting step essentially free.

### Why use this?

Standard speculative decoding requires loading two models into GPU memory: a large target model and a smaller drafter model. This doubles memory pressure and requires finding a compatible drafter for each target model family. NASD eliminates both problems: it uses only the target model and a small in-memory dictionary. This makes it practical on memory-constrained hardware and applicable to any decoder-only transformer without any model-specific setup.

### When to use this?

NASD is a good fit when:
- You want to speed up autoregressive generation from a single LLM
- GPU memory is too limited to load two neural network models simultaneously
- No suitable drafter model exists for your target model's architecture
- You want a training-free, task-agnostic, model-agnostic acceleration method
- The generated text is likely to contain patterns similar to the prompt (e.g., structured outputs, code, repetitive formats)

**Example use cases:**
- Accelerating inference from a large instruct model on a single consumer GPU
- Speeding up code generation where n-gram patterns from the prompt recur frequently
- Running LLM inference in resource-constrained environments without model-specific drafters

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.3+
- CUDA-capable GPU (recommended) or CPU
- HuggingFace account with access to gated models (e.g., Llama)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-romsto-speculative-decoding-ngram-assisted-speculative-decoding.git
cd workflow-romsto-speculative-decoding-ngram-assisted-speculative-decoding
pip install -r requirements.txt
```

### Basic Usage

```bash
# Greedy decoding with default settings (Llama 3.2 3B)
python scripts/run_nasd.py --prompt "Explain the theory of relativity in simple terms"

# With custom model and generation length
python scripts/run_nasd.py \
    --model meta-llama/Llama-3.2-3B-Instruct \
    --prompt "Write a Python function to sort a list" \
    --max-new-tokens 256

# With nucleus sampling
python scripts/run_nasd.py \
    --prompt "Once upon a time" \
    --sampling nucleus \
    --temperature 0.8 \
    --top-p 0.95 \
    --no-chat-template
```

---

## Project Structure

```
workflow-romsto-speculative-decoding-ngram-assisted-speculative-decoding/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters
├── scripts/
│   └── run_nasd.py               # Main entry point
└── src/
    ├── __init__.py
    ├── inference/
    │   ├── __init__.py
    │   └── nasd_generate.py      # Core NASD generation loop
    ├── ngram_storage/
    │   ├── __init__.py
    │   ├── base.py               # INgramStorage abstract interface
    │   ├── multi_level.py        # NGramStorage (multi-level with fallback)
    │   └── one_level.py          # OneLevelNGramStorage (fixed context)
    ├── sampling/
    │   ├── __init__.py
    │   └── logits_processor.py   # Sampling strategies (greedy, top-k, nucleus, etc.)
    └── utils/
        ├── __init__.py
        ├── caching.py            # KV-cache pruning for rejected drafts
        ├── model_loader.py       # Model/tokenizer loading with optional quantization
        └── printing.py           # Debug visualization of accepted/rejected tokens
```

**Why this structure?** The code is organized by responsibility following inference workflow conventions. The `ngram_storage/` module encapsulates the drafter replacement (the core novelty of NASD), `inference/` contains the generation algorithm, `sampling/` provides pluggable sampling strategies, and `utils/` holds shared infrastructure. This separation makes it straightforward to swap storage implementations or add new sampling strategies.

---

## Configuration

### Key Parameters

| Parameter | CLI Flag | Description | Default |
|-----------|----------|-------------|---------|
| `model` | `--model` | HuggingFace model ID | `meta-llama/Llama-3.2-3B-Instruct` |
| `ngram_order` | `--ngram-order` | Maximum n-gram order (must be > 1) | `3` |
| `ngram_type` | `--ngram-type` | Storage type: `multi_level` or `one_level` | `multi_level` |
| `gamma` | `--gamma` | Draft tokens per speculative step | `5` |
| `max_new_tokens` | `--max-new-tokens` | Maximum new tokens to generate | `128` |
| `filler_top_k` | `--filler-top-k` | Top-k target predictions fed to storage | `3` |
| `sampling` | `--sampling` | Sampling strategy | `greedy` |
| `temperature` | `--temperature` | Softmax temperature | `1.0` |
| `use_cache` | `--use-cache` | Enable KV-cache for target model | `false` |
| `stop_if_unknown` | `--stop-if-unknown` | Halt drafting when storage has no prediction | `false` |

See `config/default.yaml` for the full configuration reference.

---

## Detailed Usage

### Step-by-Step Guide

The NASD workflow consists of seven steps:

1. **Install dependencies** — `pip install -r requirements.txt`
2. **Load target model** — A single decoder-only transformer (no drafter needed)
3. **Initialize n-gram storage** — Create an `NGramStorage(n, vocab_size)` to serve as the drafter
4. **Prepare input** — Tokenize the prompt (optionally applying a chat template)
5. **Configure sampling** — Choose a strategy (greedy, top-k, nucleus, etc.)
6. **Run NASD generation** — The n-gram storage drafts tokens, the target verifies in a single forward pass
7. **Decode output** — Convert generated token IDs back to text

The `scripts/run_nasd.py` entry point handles all of these steps automatically.

### How NASD Works

1. The n-gram storage is **seeded** with all k-grams from the prompt
2. In each iteration, the storage generates `gamma` draft tokens by looking up the most frequent continuation of the current context (this is essentially free — no GPU compute)
3. The target model processes all drafts in **one forward pass**
4. **Greedy matching** compares each draft against the target's sampled token: the first mismatch ends acceptance
5. The storage is **updated** with accepted tokens and (optionally) the target model's top-k predictions at each position
6. The process repeats until the maximum length or an end-of-sequence token is reached

### N-gram Storage Variants

- **`multi_level` (recommended):** Maintains k-grams for all k in [2, n]. Tries the longest context first and falls back to shorter ones. Better coverage in practice.
- **`one_level`:** Only uses (n-1)-token contexts. Simpler but may miss predictions when the exact context hasn't been seen.

### Advanced Options

```bash
# Higher n-gram order for longer pattern matching
python scripts/run_nasd.py --prompt "..." --ngram-order 5 --gamma 8

# NAPD-equivalent mode (only accepted tokens update storage)
python scripts/run_nasd.py --prompt "..." --filler-top-k 1

# Single-level storage
python scripts/run_nasd.py --prompt "..." --ngram-type one_level

# Int8 quantization to reduce memory
python scripts/run_nasd.py --prompt "..." --quantize

# Debug mode: see accepted (green), rejected (red), sampled (blue) tokens
python scripts/run_nasd.py --prompt "..." --debug

# KV-cache enabled with stop-if-unknown
python scripts/run_nasd.py --prompt "..." --use-cache --stop-if-unknown
```

---

## References

- [Speculative Decoding (Leviathan et al., 2023)](https://proceedings.mlr.press/v202/leviathan23a.html) — Original speculative decoding paper
- [Lossless Acceleration via Adaptive N-gram Parallel Decoding (Ou et al., 2024)](https://aclanthology.org/2024.naacl-industry.2/) — NAPD paper that inspired the n-gram approach
- [romsto/Speculative-Decoding](https://github.com/romsto/Speculative-Decoding) — Source implementation

---

## License

This project is provided for educational and research purposes. See the [source repository](https://github.com/romsto/Speculative-Decoding) for the original license terms.
