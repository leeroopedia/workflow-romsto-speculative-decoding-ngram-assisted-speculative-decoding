"""Debug printing utilities for visualizing the speculative decoding process.

Provides colored terminal output showing which draft tokens were accepted
(green), rejected (red), and the final sampled token (blue) at each step.
"""

from typing import List, Tuple

from termcolor import colored
from torch import Tensor


def token_ids_to_string(token_ids: Tensor, tokenizer) -> str:
    """Convert token IDs to a space-separated string of token names.

    Args:
        token_ids: Token IDs to convert.
        tokenizer: HuggingFace tokenizer instance.

    Returns:
        Space-separated string of token representations.
    """
    strings = tokenizer.convert_ids_to_tokens(token_ids)
    return " ".join(strings)


def end_token_found(location: int) -> None:
    """Print a message when an end-of-sequence token is found."""
    print(colored(f"End token found at position {location}", "red"))


def initial_step(token: Tensor, tokenizer) -> None:
    """Print the result of the initial target model forward pass."""
    print(f"{colored('Initial Step', on_color='on_dark_grey', color='white')} 1 token:")
    print(colored(token_ids_to_string(token, tokenizer), "blue"))


def speculative_step(
    tokenizer,
    current_inputs: Tensor,
    inputs: Tensor,
    n: int,
    prompt_end: int,
    current_position: int,
    corrected_gamma: int,
) -> None:
    """Print a speculative decoding step with color-coded token status.

    Shows accepted tokens in green, rejected tokens in red, and the
    final sampled replacement token in blue.
    """
    print(
        f"{colored('Speculative Step', on_color='on_dark_grey', color='white')} "
        f"{n} draft{'s' if n > 1 else ''} + 1 token:"
    )
    print(token_ids_to_string(inputs[0, prompt_end:current_position], tokenizer), end=" ")
    print(
        colored(
            token_ids_to_string(inputs[0, current_position: current_position + n], tokenizer),
            "green",
        ),
        end=(" " if n > 0 else ""),
    )
    print(
        colored(
            token_ids_to_string(
                current_inputs[0, current_position + n: current_position + corrected_gamma],
                tokenizer,
            ),
            "red",
        ),
        end=(" " if n < corrected_gamma else ""),
    )
    print(colored(token_ids_to_string(inputs[..., current_position + n], tokenizer), "blue"))
