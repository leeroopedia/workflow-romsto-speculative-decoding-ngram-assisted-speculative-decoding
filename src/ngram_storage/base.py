"""Abstract base class for n-gram storage implementations.

Defines the interface that all n-gram storage backends must implement.
The storage adapts dynamically to observed n-grams during generation and
returns the most likely next token based on the (n-1) preceding tokens.
"""

import abc
from typing import Tuple

import torch


class INgramStorage(abc.ABC):
    """Interface for n-gram storage used as a drafter in NASD.

    The storage maintains frequency counts of observed k-grams and predicts
    the next token by looking up the most frequent continuation of the
    current context.

    Args:
        n: Maximum n-gram order (must be > 1). For example, n=3 means
            the storage tracks up to trigrams.
        vocab_size: Vocabulary size of the target model.
    """

    def __init__(self, n: int, vocab_size: int):
        assert n > 1, "n should be greater than 1"
        self.n = n
        self.vocab_size = vocab_size

    @abc.abstractmethod
    def next_token(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Predict the next token based on the input sequence.

        Args:
            input_ids: Token IDs of shape (batch_size, seq_len).

        Returns:
            A tuple of:
                - Predicted token IDs of shape (batch_size,).
                - Boolean tensor of shape (batch_size,) indicating whether
                  the prediction was found in storage (True) or random (False).
        """
        pass

    @abc.abstractmethod
    def has_gram(self, ngram: torch.Tensor) -> bool:
        """Check if the given n-gram has been observed.

        Args:
            ngram: Token sequence of shape (self.n,).

        Returns:
            True if the n-gram exists in storage.
        """
        pass

    @abc.abstractmethod
    def update(self, input_ids: torch.Tensor, next_tokens: torch.Tensor) -> None:
        """Update storage with new observations.

        Args:
            input_ids: Context token IDs of shape (batch_size, seq_len).
            next_tokens: Observed next tokens of shape (batch_size, 1 or more).
        """
        pass

    @abc.abstractmethod
    def initialize(self, input_ids: torch.Tensor) -> None:
        """Seed storage with all k-grams from the prompt.

        Args:
            input_ids: Prompt token IDs of shape (batch_size, seq_len).
        """
        pass

    @abc.abstractmethod
    def reset(self) -> None:
        """Clear all stored n-gram counts and predictions."""
        pass
