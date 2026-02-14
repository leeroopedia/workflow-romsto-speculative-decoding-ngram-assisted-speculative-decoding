"""Model and tokenizer loading utilities.

Provides a unified interface for loading HuggingFace causal language models
with optional quantization support.
"""

import logging
from typing import Optional, Tuple

import torch
from torch.nn import Module
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer

logger = logging.getLogger(__name__)


def load_model_and_tokenizer(
    model_name: str,
    device: str = "cuda",
    quantize: bool = False,
) -> Tuple[Module, PreTrainedTokenizer]:
    """Load a causal language model and its tokenizer.

    Args:
        model_name: HuggingFace model ID (e.g. "meta-llama/Llama-3.2-3B-Instruct").
        device: Device for model placement ("cuda" or "cpu").
        quantize: Whether to apply int8 quantization via QuantoConfig.

    Returns:
        A tuple of (model, tokenizer) where the model is in eval mode.
    """
    quantization_config = None
    if quantize:
        try:
            from transformers import QuantoConfig
            quantization_config = QuantoConfig(weights="int8")
            logger.info("Using int8 quantization")
        except ImportError:
            logger.warning("QuantoConfig not available; loading without quantization")

    logger.info("Loading model: %s", model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map=device,
        trust_remote_code=True,
    )
    model.eval()

    logger.info("Loading tokenizer: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    return model, tokenizer
