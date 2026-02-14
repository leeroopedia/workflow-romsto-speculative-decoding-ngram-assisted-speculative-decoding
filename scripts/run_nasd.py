#!/usr/bin/env python3
"""
Run N-gram Assisted Speculative Decoding (NASD) on a target language model.

Generates text from a prompt using n-gram storage as a lightweight drafter,
eliminating the need for a second neural network model.

Usage:
    python scripts/run_nasd.py --prompt "Explain quantum computing"
    python scripts/run_nasd.py --prompt "Hello, world!" --model meta-llama/Llama-3.2-3B-Instruct
    python scripts/run_nasd.py --prompt "Write a poem" --ngram-order 5 --gamma 8
    python scripts/run_nasd.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.ngram_storage import NGramStorage, OneLevelNGramStorage
from src.sampling import (
    GreedyProcessor,
    MultinomialProcessor,
    TopKProcessor,
    NucleusProcessor,
    TopKNucleusProcessor,
)
from src.inference import ngram_assisted_speculative_generate
from src.utils.model_loader import load_model_and_tokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

SAMPLING_STRATEGIES = {
    "greedy": lambda args: GreedyProcessor(temperature=args.temperature),
    "multinomial": lambda args: MultinomialProcessor(temperature=args.temperature),
    "topk": lambda args: TopKProcessor(temperature=args.temperature, top_k=args.top_k),
    "nucleus": lambda args: NucleusProcessor(temperature=args.temperature, top_p=args.top_p),
    "topk_nucleus": lambda args: TopKNucleusProcessor(
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Model configuration
    model_group = parser.add_argument_group("Model")
    model_group.add_argument(
        "--model",
        type=str,
        default="meta-llama/Llama-3.2-3B-Instruct",
        help="HuggingFace model ID for the target model (default: meta-llama/Llama-3.2-3B-Instruct)",
    )
    model_group.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for inference (default: cuda if available, else cpu)",
    )
    model_group.add_argument(
        "--quantize",
        action="store_true",
        help="Apply int8 quantization to reduce memory usage",
    )

    # Input configuration
    input_group = parser.add_argument_group("Input")
    input_group.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Text prompt for generation",
    )
    input_group.add_argument(
        "--chat-template",
        action="store_true",
        default=True,
        help="Apply chat template before tokenization (default: True)",
    )
    input_group.add_argument(
        "--no-chat-template",
        action="store_false",
        dest="chat_template",
        help="Disable chat template",
    )

    # N-gram storage configuration
    ngram_group = parser.add_argument_group("N-gram Storage")
    ngram_group.add_argument(
        "--ngram-order",
        type=int,
        default=3,
        help="Maximum n-gram order (default: 3)",
    )
    ngram_group.add_argument(
        "--ngram-type",
        type=str,
        choices=["multi_level", "one_level"],
        default="multi_level",
        help="N-gram storage type: multi_level (recommended) or one_level (default: multi_level)",
    )

    # Generation configuration
    gen_group = parser.add_argument_group("Generation")
    gen_group.add_argument(
        "--gamma",
        type=int,
        default=5,
        help="Number of draft tokens per speculative step (default: 5)",
    )
    gen_group.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Maximum number of new tokens to generate (default: 128)",
    )
    gen_group.add_argument(
        "--filler-top-k",
        type=int,
        default=3,
        help="Top-k tokens from target used to update n-gram storage. "
             "Set to 1 for NAPD-equivalent behavior (default: 3)",
    )
    gen_group.add_argument(
        "--use-cache",
        action="store_true",
        help="Enable KV-cache for the target model",
    )
    gen_group.add_argument(
        "--stop-if-unknown",
        action="store_true",
        help="Stop drafting when n-gram storage has no prediction",
    )
    gen_group.add_argument(
        "--no-first-target",
        action="store_true",
        help="Skip the initial target model forward pass",
    )

    # Sampling configuration
    sampling_group = parser.add_argument_group("Sampling")
    sampling_group.add_argument(
        "--sampling",
        type=str,
        choices=list(SAMPLING_STRATEGIES.keys()),
        default="greedy",
        help="Sampling strategy (default: greedy)",
    )
    sampling_group.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Softmax temperature (default: 1.0)",
    )
    sampling_group.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top-k value for topk/topk_nucleus sampling (default: 50)",
    )
    sampling_group.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-p value for nucleus/topk_nucleus sampling (default: 0.9)",
    )

    # Debug
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug output showing accepted/rejected tokens",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(
        model_name=args.model,
        device=args.device,
        quantize=args.quantize,
    )

    # Initialize n-gram storage
    vocab_size = model.config.vocab_size
    if args.ngram_type == "multi_level":
        ngram_storage = NGramStorage(n=args.ngram_order, vocab_size=vocab_size)
        logger.info("Using multi-level NGramStorage (n=%d)", args.ngram_order)
    else:
        ngram_storage = OneLevelNGramStorage(n=args.ngram_order, vocab_size=vocab_size)
        logger.info("Using single-level OneLevelNGramStorage (n=%d)", args.ngram_order)

    # Tokenize input
    prompt = args.prompt
    if args.chat_template:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
        )
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids[0].tolist()
    logger.info("Prompt tokens: %d", len(input_ids))

    # Configure sampling
    logits_processor = SAMPLING_STRATEGIES[args.sampling](args)
    logger.info("Sampling strategy: %s", args.sampling)

    # Determine EOS tokens
    eos_tokens = [tokenizer.eos_token_id]
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if eot_id is not None and eot_id != tokenizer.unk_token_id:
        eos_tokens.append(eot_id)

    # Run NASD generation
    logger.info(
        "Starting NASD generation (gamma=%d, max_new_tokens=%d, filler_top_k=%d)",
        args.gamma, args.max_new_tokens, args.filler_top_k,
    )
    start_time = time.time()

    output_ids, acceptance_rate = ngram_assisted_speculative_generate(
        inputs=input_ids,
        ngramstorage=ngram_storage,
        target=model,
        tokenizer=tokenizer if args.debug else None,
        gamma=args.gamma,
        filler_top_k=args.filler_top_k,
        logits_processor=logits_processor,
        max_gen_len=args.max_new_tokens,
        eos_tokens_id=eos_tokens,
        pad_token_id=tokenizer.pad_token_id or 0,
        use_cache=args.use_cache,
        first_target=not args.no_first_target,
        stop_if_unknown=args.stop_if_unknown,
        debug=args.debug,
    )

    elapsed = time.time() - start_time

    # Decode and display output
    output_text = tokenizer.decode(output_ids, skip_special_tokens=True)

    print("\n" + "=" * 60)
    print("NASD Generation Result")
    print("=" * 60)
    print(f"\nOutput:\n{output_text}")
    print(f"\nTokens generated: {len(output_ids)}")
    print(f"Acceptance rate:  {acceptance_rate:.3f}")
    print(f"Throughput:       {len(output_ids) / elapsed:.1f} tokens/s")
    print(f"Wall time:        {elapsed:.2f}s")
    print("=" * 60)

    logger.info("Generation completed successfully")


if __name__ == "__main__":
    main()
