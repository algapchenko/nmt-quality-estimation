"""
Output entropy computation for Quality Estimation.

Output entropy measures the model's uncertainty when generating each token.
High entropy indicates the model is uncertain between multiple word choices,
which often correlates with translation errors.

Key insight: Entropy captures a different uncertainty signal than attention
features. Attention features measure alignment quality, while entropy
measures output confidence. Combining them improves QE performance.
"""

import math
import torch
import torch.nn.functional as F
from typing import Optional


def compute_output_entropy(
    model,
    src_tokens: torch.Tensor,
    tgt_tokens: torch.Tensor,
    top_k: int = 20,
    normalize: bool = True
) -> torch.Tensor:
    """
    Compute output entropy for each target token.

    The entropy is computed from the softmax distribution over the vocabulary.
    To make it computationally efficient and focus on relevant alternatives,
    we use top-k entropy (considering only the top-k most probable tokens).

    Args:
        model: Translation model (TransformerNMT)
        src_tokens: Source token IDs [batch, src_len]
        tgt_tokens: Target token IDs [batch, tgt_len]
        top_k: Number of top tokens to consider for entropy
        normalize: Whether to normalize by max entropy (0-1 range)

    Returns:
        entropy: [batch, tgt_len] normalized entropy for each position
    """
    model.eval()
    device = src_tokens.device

    with torch.no_grad():
        # Get model output logits
        logits = model(src_tokens, tgt_tokens)  # [batch, tgt_len-1, vocab]

        # Compute log probabilities
        log_probs = F.log_softmax(logits, dim=-1)

        # Get top-k log probabilities
        actual_k = min(top_k, log_probs.size(-1))
        top_k_log_probs, _ = torch.topk(log_probs, actual_k, dim=-1)

        # Convert back to probabilities for entropy computation
        top_k_probs = F.softmax(top_k_log_probs, dim=-1)

        # Compute entropy: -sum(p * log(p))
        entropy = -(top_k_probs * F.log_softmax(top_k_log_probs, dim=-1)).sum(dim=-1)

        # Normalize by maximum possible entropy
        if normalize:
            max_entropy = math.log(actual_k)
            if max_entropy > 0:
                entropy = entropy / max_entropy

        # Pad to full target length
        # Output is [batch, tgt_len-1], we need [batch, tgt_len]
        # Position 0 (SOS) has no entropy prediction
        batch_size = src_tokens.size(0)
        tgt_len = tgt_tokens.size(1)

        entropy_padded = torch.zeros(batch_size, tgt_len, device=device)
        entropy_padded[:, 1:1+entropy.size(1)] = entropy

        # Clamp to valid range
        return torch.clamp(entropy_padded, 0.0, 1.0)


def compute_entropy_batch(
    logits: torch.Tensor,
    top_k: int = 20,
    normalize: bool = True
) -> torch.Tensor:
    """
    Compute entropy directly from logits (for efficiency during training).

    Args:
        logits: Model output logits [batch, seq_len, vocab]
        top_k: Number of top tokens to consider
        normalize: Whether to normalize

    Returns:
        entropy: [batch, seq_len] entropy values
    """
    # Get log probabilities
    log_probs = F.log_softmax(logits, dim=-1)

    # Top-k
    actual_k = min(top_k, log_probs.size(-1))
    top_k_log_probs, _ = torch.topk(log_probs, actual_k, dim=-1)

    # Probabilities and entropy
    top_k_probs = F.softmax(top_k_log_probs, dim=-1)
    entropy = -(top_k_probs * F.log_softmax(top_k_log_probs, dim=-1)).sum(dim=-1)

    # Normalize
    if normalize:
        max_entropy = math.log(actual_k)
        if max_entropy > 0:
            entropy = entropy / max_entropy

    return torch.clamp(entropy, 0.0, 1.0)


class EntropyFeature:
    """
    Wrapper class for entropy feature extraction.

    Provides a consistent interface with attention features.
    """

    def __init__(self, top_k: int = 20, normalize: bool = True):
        """
        Args:
            top_k: Number of top tokens for entropy computation
            normalize: Whether to normalize entropy to 0-1 range
        """
        self.top_k = top_k
        self.normalize = normalize

    def extract(
        self,
        model,
        src_tokens: torch.Tensor,
        tgt_tokens: torch.Tensor
    ) -> torch.Tensor:
        """
        Extract entropy features.

        Args:
            model: Translation model
            src_tokens: Source token IDs [batch, src_len]
            tgt_tokens: Target token IDs [batch, tgt_len]

        Returns:
            entropy: [batch, tgt_len, 1] entropy features
        """
        entropy = compute_output_entropy(
            model, src_tokens, tgt_tokens,
            top_k=self.top_k, normalize=self.normalize
        )
        return entropy.unsqueeze(-1)  # [batch, tgt_len, 1]
