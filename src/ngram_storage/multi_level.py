"""Multi-level n-gram storage with fallback.

This storage maintains k-grams for all k in [2, n], attempting the longest
context first and falling back to shorter contexts when no match is found.
This is the recommended implementation for general use.
"""

from typing import Tuple

import torch

from .base import INgramStorage


class NGramStorage(INgramStorage):
    """Multi-level n-gram storage with hierarchical fallback.

    Maintains frequency counts for k-grams of all orders k in [2, n].
    When predicting the next token, it tries the longest context first
    (n-1 tokens) and falls back to shorter contexts (n-2, n-3, ..., 1 token)
    until a match is found. This provides better coverage than the single-level
    variant at the cost of slightly more memory.

    Args:
        n: Maximum n-gram order (must be > 1).
        vocab_size: Vocabulary size of the target model.

    Example:
        >>> storage = NGramStorage(n=3, vocab_size=32000)
        >>> storage.initialize(prompt_ids)
        >>> token, known = storage.next_token(current_ids)
    """

    def __init__(self, n: int, vocab_size: int):
        super().__init__(n, vocab_size)
        self.counts: dict = {}   # i-gram level -> {gram -> {token -> count}}
        self.ngrams: dict = {}   # i-gram level -> {gram -> best token}

    def next_token(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = torch.randint(self.vocab_size, size=(input_ids.shape[0],))
        known = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for i, seq in enumerate(input_ids):
            if seq.shape[0] < 1:
                continue

            for j in range(min(self.n - 1, seq.shape[0]), 1, -1):
                gram = tuple(seq[-j:].tolist())

                if gram in self.ngrams[j]:
                    out[i] = self.ngrams[j][gram]
                    known[i] = True
                    break

        return out, known

    def has_gram(self, ngram: torch.Tensor) -> bool:
        if ngram.shape[0] < 1:
            return False

        for j in range(min(self.n - 1, ngram.shape[0]), 1, -1):
            gram = tuple(ngram[-j:].tolist())
            if gram not in self.counts[j]:
                continue

            if ngram[-1].item() in self.counts[j][gram]:
                return True

        return False

    def update(self, input_ids: torch.Tensor, next_tokens: torch.Tensor) -> None:
        for i, seq in enumerate(input_ids):
            if seq.shape[0] < 1:
                continue

            for j in range(min(self.n - 1, seq.shape[0]), 1, -1):
                gram = tuple(seq[-j:].tolist())
                tokens = next_tokens[i].tolist()

                if j not in self.counts:
                    self.counts[j] = {}
                if j not in self.ngrams:
                    self.ngrams[j] = {}

                if gram not in self.counts[j]:
                    self.counts[j][gram] = {}
                if gram not in self.ngrams[j]:
                    self.ngrams[j][gram] = tokens[0]

                for token in tokens:
                    if token not in self.counts[j][gram]:
                        self.counts[j][gram][token] = 1
                    else:
                        current = self.counts[j][gram][token] + 1
                        self.counts[j][gram][token] = current
                        if current > self.counts[j][gram][self.ngrams[j][gram]]:
                            self.ngrams[j][gram] = token

    def initialize(self, input_ids: torch.Tensor) -> None:
        for seq in input_ids:
            for i in range(seq.shape[0]):
                for j in range(min(self.n - 1, i), 1, -1):
                    gram = tuple(seq[i - j: i].tolist())
                    token = seq[i].item()

                    if j not in self.counts:
                        self.counts[j] = {}
                    if j not in self.ngrams:
                        self.ngrams[j] = {}

                    if gram not in self.counts[j]:
                        self.counts[j][gram] = {}
                    if gram not in self.ngrams[j]:
                        self.ngrams[j][gram] = token

                    if token not in self.counts[j][gram]:
                        self.counts[j][gram][token] = 1
                    else:
                        self.counts[j][gram][token] += 1
                        if self.counts[j][gram][token] > self.counts[j][gram][self.ngrams[j][gram]]:
                            self.ngrams[j][gram] = token

    def reset(self) -> None:
        self.counts = {}
        self.ngrams = {}
