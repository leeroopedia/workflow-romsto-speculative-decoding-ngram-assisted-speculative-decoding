"""Logits processors for controlling token sampling strategies.

Provides a hierarchy of sampling strategies: greedy, multinomial, top-k,
nucleus (top-p), and combined top-k + nucleus. Each processor transforms
raw logits into a probability distribution and samples from it.
"""

import abc

import torch
from torch import Tensor
from torch.nn import functional as F


class LogitsProcessor(abc.ABC):
    """Abstract base class for logits processors.

    Transforms raw model logits into a probability distribution and
    provides a sampling method. Subclasses implement specific filtering
    strategies (top-k, nucleus, etc.).

    Args:
        temperature: Softmax temperature for controlling randomness.
            Higher values produce more uniform distributions.
    """

    def __init__(self, temperature: float):
        self.temperature = temperature

    def __call__(self, logits: Tensor) -> Tensor:
        """Process logits into a probability distribution.

        Args:
            logits: Raw model logits of shape (..., vocab_size).

        Returns:
            Probability distribution of the same shape.
        """
        proc = self._process(logits)
        return F.softmax(proc / self.temperature, dim=-1)

    @abc.abstractmethod
    def _process(self, logits: Tensor) -> Tensor:
        pass

    @abc.abstractmethod
    def sample(self, probs: Tensor) -> Tensor:
        pass


class GreedyProcessor(LogitsProcessor):
    """Greedy sampling: always selects the most probable token.

    Args:
        temperature: Softmax temperature (default 1, typically unused
            since argmax is deterministic).
    """

    def __init__(self, temperature: float = 1):
        super().__init__(temperature)

    def _process(self, logits: Tensor) -> Tensor:
        return logits

    def sample(self, probs: Tensor) -> Tensor:
        return torch.argmax(probs, dim=-1).unsqueeze(-1)


class MultinomialProcessor(LogitsProcessor):
    """Multinomial sampling: samples from the full distribution.

    Args:
        temperature: Softmax temperature controlling randomness.
    """

    def __init__(self, temperature: float):
        super().__init__(temperature)

    def _process(self, logits: Tensor) -> Tensor:
        return logits

    def sample(self, probs: Tensor) -> Tensor:
        return torch.multinomial(probs, num_samples=1)


class TopKProcessor(MultinomialProcessor):
    """Top-k sampling: restricts to the k most probable tokens.

    Args:
        temperature: Softmax temperature.
        top_k: Number of top tokens to keep.
    """

    def __init__(self, temperature: float, top_k: int):
        super().__init__(temperature)
        self.top_k = top_k

    def _process(self, logits: Tensor) -> Tensor:
        top_k = min(self.top_k, logits.size(-1))
        indices_to_remove = logits < torch.topk(logits, top_k, dim=-1)[0][..., -1, None]
        logits[indices_to_remove] = -1e20
        return logits


class NucleusProcessor(MultinomialProcessor):
    """Nucleus (top-p) sampling: keeps tokens whose cumulative probability
    does not exceed the threshold p.

    Args:
        temperature: Softmax temperature.
        top_p: Cumulative probability threshold.
    """

    def __init__(self, temperature: float, top_p: float):
        super().__init__(temperature)
        self.top_p = top_p

    def _process(self, logits: Tensor) -> Tensor:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > self.top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        sorted_logits[sorted_indices_to_remove] = -1e20
        logits = torch.gather(sorted_logits, -1, sorted_indices.argsort(-1))
        return logits


class TopKNucleusProcessor(MultinomialProcessor):
    """Combined top-k and nucleus sampling.

    First applies top-k filtering, then nucleus filtering on the remaining tokens.

    Args:
        temperature: Softmax temperature.
        top_k: Number of top tokens to keep.
        top_p: Cumulative probability threshold.
    """

    def __init__(self, temperature: float, top_k: int, top_p: float):
        super().__init__(temperature)
        self.top_k = top_k
        self.top_p = top_p

    def _process(self, logits: Tensor) -> Tensor:
        top_k = min(self.top_k, logits.size(-1))
        indices_to_remove = logits < torch.topk(logits, top_k, dim=-1)[0][..., -1, None]
        logits[indices_to_remove] = -1e20
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > self.top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        sorted_logits[sorted_indices_to_remove] = -1e20
        logits = torch.gather(sorted_logits, -1, sorted_indices.argsort(-1))
        return logits
