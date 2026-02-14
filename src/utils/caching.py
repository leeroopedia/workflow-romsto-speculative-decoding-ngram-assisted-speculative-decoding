"""KV-cache pruning utilities for speculative decoding.

When draft tokens are rejected during verification, the corresponding
KV-cache entries must be removed. This module handles pruning for both
legacy tuple-based caches and the newer DynamicCache format.
"""

from typing import Tuple, Union

from torch import Tensor
from transformers.cache_utils import DynamicCache


def prune_cache(
    cache: Union[Tuple[Tuple[Tensor, Tensor]], DynamicCache],
    num_tokens_to_discard: int,
) -> Union[Tuple[Tuple[Tensor, Tensor]], DynamicCache, None]:
    """Prune the KV-cache by removing trailing tokens.

    Dispatches to the appropriate pruning function based on cache type.

    Args:
        cache: The KV-cache to prune (tuple-of-tuples or DynamicCache).
        num_tokens_to_discard: Number of tokens to remove from the end.

    Returns:
        The pruned KV-cache, or None if input was None.

    Raises:
        ValueError: If the cache type is not supported.
    """
    if cache is None:
        return None
    if isinstance(cache, tuple):
        return _prune_tuple_cache(cache, num_tokens_to_discard)
    elif isinstance(cache, DynamicCache):
        return _prune_dynamic_cache(cache, num_tokens_to_discard)
    else:
        raise ValueError(f"Unsupported cache type: {type(cache)}")


def _prune_tuple_cache(
    cache: Tuple[Tuple[Tensor, Tensor]],
    num_tokens_to_discard: int,
) -> Tuple[Tuple[Tensor, Tensor]]:
    """Prune a tuple-based KV-cache.

    Works for models with past_key_values as a tuple of tuple(Tensor)
    of length n_layers, containing 2 or 4 tensors of shape
    (batch_size, num_heads, sequence_length, embed_size_per_head).

    Args:
        cache: Tuple-based KV-cache.
        num_tokens_to_discard: Number of trailing tokens to remove.

    Returns:
        Pruned KV-cache with the same structure.
    """
    if cache is None:
        return None

    new_cache = []
    for layer_cache in cache:
        if layer_cache is None:
            new_cache.append(None)
            continue

        layer = []
        for i in range(len(layer_cache)):
            tensor = layer_cache[i]
            new_tensor = tensor[:, :, :-num_tokens_to_discard, :]
            layer.append(new_tensor)
        new_cache.append(tuple(layer))

    return tuple(new_cache)


def _prune_dynamic_cache(
    cache: DynamicCache,
    num_tokens_to_discard: int,
) -> DynamicCache:
    """Prune a DynamicCache by removing trailing tokens in-place.

    Args:
        cache: DynamicCache instance.
        num_tokens_to_discard: Number of trailing tokens to remove.

    Returns:
        The same DynamicCache instance, modified in place.
    """
    if cache is None:
        return None

    for layer in range(len(cache)):
        cache.key_cache[layer] = cache.key_cache[layer][:, :, :-num_tokens_to_discard, :]
        cache.value_cache[layer] = cache.value_cache[layer][:, :, :-num_tokens_to_discard, :]
    cache._seen_tokens -= num_tokens_to_discard

    return cache
