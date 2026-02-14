"""Single-level n-gram storage implementation.

This storage only handles n-grams of a single fixed order. It uses exactly
(n-1) tokens of context for prediction, with no fallback to shorter contexts.
"""

from typing import Tuple

import torch

from .base import INgramStorage


class OneLevelNGramStorage(INgramStorage):
    """Fixed-level n-gram storage that uses a single context length.

    Maintains counts of n-grams of exactly order n, where the (n-1)-token
    prefix determines the context and the n-th token is the predicted
    continuation. Simpler than the multi-level variant but may have lower
    coverage since it cannot fall back to shorter contexts.

    Args:
        n: N-gram order (must be > 1). Uses exactly (n-1) tokens of context.
        vocab_size: Vocabulary size of the target model.

    Example:
        >>> storage = OneLevelNGramStorage(n=3, vocab_size=32000)
        >>> storage.initialize(prompt_ids)
        >>> token, known = storage.next_token(current_ids)
    """

    def __init__(self, n: int, vocab_size: int):
        super().__init__(n, vocab_size)
        self.counts: dict = {}   # gram -> {token -> count}
        self.ngrams: dict = {}   # gram -> token with the highest count

    def next_token(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = torch.randint(self.vocab_size, size=(input_ids.shape[0],))
        known = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for i, seq in enumerate(input_ids):
            if seq.shape[0] < self.n - 1:
                continue

            gram = tuple(seq[-(self.n - 1):].tolist())

            if gram in self.ngrams:
                out[i] = self.ngrams[gram]
                known[i] = True

        return out, known

    def has_gram(self, ngram: torch.Tensor) -> bool:
        if ngram.shape[0] < self.n:
            return False

        gram = tuple(ngram[-(self.n - 1):].tolist())
        if gram not in self.counts:
            return False

        return ngram[-1].item() in self.counts[gram]

    def update(self, input_ids: torch.Tensor, next_tokens: torch.Tensor) -> None:
        for i, seq in enumerate(input_ids):
            if seq.shape[0] < self.n:
                continue

            gram = tuple(seq[-(self.n - 1):].tolist())
            tokens = next_tokens[i].tolist()

            if gram not in self.counts:
                self.counts[gram] = {}
            if gram not in self.ngrams:
                self.ngrams[gram] = tokens[0]

            for token in tokens:
                if token not in self.counts[gram]:
                    self.counts[gram][token] = 1
                else:
                    current = self.counts[gram][token] + 1
                    self.counts[gram][token] = current
                    if current > self.counts[gram][self.ngrams[gram]]:
                        self.ngrams[gram] = token

    def initialize(self, input_ids: torch.Tensor) -> None:
        for seq in input_ids:
            for i in range(seq.shape[0] - self.n + 1):
                gram = tuple(seq[i: i + self.n - 1].tolist())
                token = seq[i + self.n - 1].item()

                if gram not in self.counts:
                    self.counts[gram] = {}
                if gram not in self.ngrams:
                    self.ngrams[gram] = token

                if token not in self.counts[gram]:
                    self.counts[gram][token] = 1
                else:
                    self.counts[gram][token] += 1
                    if self.counts[gram][token] > self.counts[gram][self.ngrams[gram]]:
                        self.ngrams[gram] = token

    def reset(self) -> None:
        self.counts = {}
        self.ngrams = {}
