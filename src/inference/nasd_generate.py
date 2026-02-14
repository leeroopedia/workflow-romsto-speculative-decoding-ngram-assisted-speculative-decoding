"""N-gram Assisted Speculative Decoding (NASD) generation algorithm.

Core implementation of the NASD loop: draft tokens are predicted by an
n-gram storage (essentially free), then verified in a single target model
forward pass using greedy matching. Accepted tokens and top-k target
predictions are fed back into the storage to improve future drafts.

Reference: Adapted from Speculative Decoding (Leviathan et al., 2023)
with n-gram drafting from Ou et al. (2024).
"""

from typing import List, Tuple, Union

import torch
from torch.nn import Module

from src.ngram_storage.base import INgramStorage
from src.sampling.logits_processor import LogitsProcessor, GreedyProcessor
from src.utils.caching import prune_cache
import src.utils.printing as printing


@torch.no_grad()
def ngram_assisted_speculative_generate(
    inputs: List[int],
    ngramstorage: INgramStorage,
    target: Module,
    tokenizer=None,
    gamma: int = 5,
    filler_top_k: int = 3,
    logits_processor: LogitsProcessor = GreedyProcessor(),
    max_gen_len: int = 40,
    eos_tokens_id: Union[int, List[int]] = 1,
    pad_token_id: int = 0,
    use_cache: bool = False,
    first_target: bool = True,
    stop_if_unknown: bool = False,
    debug: bool = False,
) -> Tuple[List[int], float]:
    """Generate text using N-gram Assisted Speculative Decoding.

    Instead of a second neural network, an n-gram storage serves as the
    drafter. The storage predicts draft tokens via count-based lookup
    (essentially free), and the target model verifies all drafts in a
    single forward pass using greedy matching.

    Args:
        inputs: Tokenized prompt as a list of integer token IDs.
        ngramstorage: N-gram storage instance serving as the drafter.
        target: Target language model (decoder-only).
        tokenizer: Optional tokenizer for debug output.
        gamma: Number of draft tokens to generate per step.
        filler_top_k: Number of top-k tokens from the target model used
            to update the n-gram storage. Set to 1 for NAPD-equivalent
            behavior (only accepted tokens update storage).
        logits_processor: Sampling strategy for the target model.
        max_gen_len: Maximum number of new tokens to generate.
        eos_tokens_id: End-of-sequence token ID(s).
        pad_token_id: Padding token ID.
        use_cache: Whether to use KV-cache for the target model.
        first_target: Whether to run an initial target forward pass
            to prefill the cache and generate the first token.
        stop_if_unknown: If True, stop drafting early when the storage
            has no prediction for the current context.
        debug: Enable colored debug output showing accepted/rejected tokens.

    Returns:
        A tuple of:
            - Generated token IDs (excluding the prompt).
            - Acceptance rate (accepted_drafts / total_drafts).

    Note:
        This generation method only works for decoder-only models.
    """
    target_cache = None

    list_tokens_id = eos_tokens_id if isinstance(eos_tokens_id, list) else [eos_tokens_id]
    stop_tokens = torch.tensor(list_tokens_id, dtype=torch.long, device=target.device).unsqueeze(1)

    drafts_accepted = 0.0
    drafts_speculated = 0.0

    # Prepare input tensor
    prompt_len = len(inputs)
    total_len = min(target.config.max_position_embeddings, prompt_len + max_gen_len)
    input_ids = torch.full((1, total_len), pad_token_id, dtype=torch.long, device=target.device)
    input_ids[0, :prompt_len] = torch.tensor(inputs, dtype=torch.long, device=target.device)

    current_position = prompt_len

    # Seed the n-gram storage with all k-grams from the prompt
    ngramstorage.initialize(input_ids[..., :prompt_len])

    if first_target:
        # Run target model to prefill KV-cache and get the first token
        Mp = target(
            input_ids=input_ids[..., :current_position],
            past_key_values=target_cache,
            use_cache=use_cache,
        )
        target_cache = Mp.past_key_values
        p_p = logits_processor(Mp.logits[..., -1, :])
        t = logits_processor.sample(p_p)
        input_ids[0, prompt_len] = t
        current_position += 1
        ngramstorage.update(input_ids[..., :prompt_len], t)
        if debug:
            printing.initial_step(t, tokenizer)

    while current_position < total_len:
        corrected_gamma = min(gamma, total_len - current_position - 1)

        copied_inputs_ids = input_ids.clone()

        # Generate gamma draft tokens from n-gram storage
        for k in range(corrected_gamma):
            copied_inputs_ids[0, current_position + k], known = ngramstorage.next_token(
                copied_inputs_ids[..., :current_position + k]
            )
            if not known[0] and stop_if_unknown:
                corrected_gamma = k
                break

        drafts_speculated += corrected_gamma
        copied_inputs_ids = copied_inputs_ids.to(target.device)

        # Verify all drafts with a single target model forward pass
        Mp = target(
            input_ids=copied_inputs_ids[..., :current_position + corrected_gamma],
            past_key_values=target_cache,
            use_cache=use_cache,
        )
        target_cache = Mp.past_key_values
        draft_logits = Mp.logits[..., current_position - 1:current_position + corrected_gamma - 1, :]
        p = logits_processor(draft_logits)

        # Greedy matching: compare each draft against target's sample
        n = corrected_gamma
        for i in range(corrected_gamma):
            sample = logits_processor.sample(p[0, i, :])
            if copied_inputs_ids[0, current_position + i] != sample:
                n = i
                break

        drafts_accepted += n

        # Check for end-of-sequence in accepted drafts
        stop_locations = torch.nonzero(
            torch.eq(copied_inputs_ids[..., current_position:current_position + n], stop_tokens)
        )
        if stop_locations.shape[0] > 0:
            stop_location = stop_locations[0, 1].item()
            if debug:
                printing.end_token_found(stop_location)
            return (
                copied_inputs_ids[0, prompt_len:current_position + stop_location + 1].tolist(),
                drafts_accepted / drafts_speculated,
            )

        # Determine the replacement token
        if n == corrected_gamma:
            p_p = Mp.logits[..., current_position + corrected_gamma - 1, :]
            p_p = logits_processor(p_p)
        else:
            if use_cache:
                target_cache = prune_cache(target_cache, corrected_gamma - n + 1)
            p_p = p[..., n, :]

        x = logits_processor.sample(p_p)
        input_ids[0, current_position:current_position + n] = copied_inputs_ids[
            0, current_position:current_position + n
        ]
        input_ids[0, current_position + n] = x

        if debug:
            printing.speculative_step(
                tokenizer, copied_inputs_ids, input_ids,
                n, prompt_len, current_position, corrected_gamma,
            )

        # Update n-gram storage with accepted tokens and top-k predictions
        for i in range(n):
            ngramstorage.update(
                input_ids[..., :current_position + i],
                input_ids[..., current_position + i].unsqueeze(0),
            )
            if filler_top_k > 1:
                ngramstorage.update(
                    input_ids[..., :current_position + i],
                    p[..., i, :].topk(filler_top_k).indices,
                )
        ngramstorage.update(input_ids[..., :current_position + n], x)
        if filler_top_k > 1:
            ngramstorage.update(
                input_ids[..., :current_position + n],
                p_p.topk(filler_top_k).indices,
            )

        current_position += n + 1

        if torch.isin(x, stop_tokens):
            if debug:
                printing.end_token_found(n)
            return (
                input_ids[0, prompt_len:current_position].tolist(),
                drafts_accepted / drafts_speculated if drafts_speculated > 0 else 0.0,
            )

    return (
        input_ids[0, prompt_len:].tolist(),
        drafts_accepted / drafts_speculated if drafts_speculated > 0 else 0.0,
    )
