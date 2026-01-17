"""
Attention-based feature extraction for Quality Estimation.

This module extracts features from cross-attention patterns that indicate
translation quality. The key insight is that attention misalignment between
forward (src→tgt) and backward (tgt→src) directions correlates with errors.

Feature Categories:
==================

1. ALIGNMENT FEATURES (12 dimensions)
   - Top-3 forward attention scores: How confidently each target token
     attends to source tokens
   - Top-3 backward attention for each aligned source: How confidently
     the aligned source tokens point back to target tokens

2. RECIPROCITY FEATURES (2 dimensions)
   - Self-cycle consistency: Soft measure of bidirectional alignment
   - Hard reciprocity: Binary indicator if best alignments match

3. ATTENTION SINK FEATURES (11 dimensions)
   - Sink to special tokens (SOS, EOS, PAD): Indicates uncertainty
   - Attention entropy: Distribution spread
   - Concentration ratio: How focused the attention is

Total: 25 base features × 3 (context window) = 75 features
"""

import torch
import torch.nn.functional as F
import math
from typing import Tuple, Optional


class AttentionFeatureExtractor:
    """
    Extract quality estimation features from bidirectional attention.

    The extractor analyzes cross-attention patterns from both translation
    directions to identify potential translation errors.

    Args:
        pad_token: Padding token ID
        sos_token: Start-of-sequence token ID
        eos_token: End-of-sequence token ID
        window_size: Context window for feature aggregation
    """

    def __init__(
        self,
        pad_token: int = 0,
        sos_token: int = 1,
        eos_token: int = 2,
        window_size: int = 1
    ):
        self.pad_token = pad_token
        self.sos_token = sos_token
        self.eos_token = eos_token
        self.window_size = window_size

    def extract(
        self,
        fwd_attention: torch.Tensor,
        bwd_attention: torch.Tensor,
        src_tokens: torch.Tensor,
        tgt_tokens: torch.Tensor,
        eps: float = 1e-9
    ) -> torch.Tensor:
        """
        Extract all attention-based features.

        Args:
            fwd_attention: Forward attention [batch, tgt_len-1, src_len]
            bwd_attention: Backward attention [batch, src_len-1, tgt_len]
            src_tokens: Source token IDs [batch, src_len]
            tgt_tokens: Target token IDs [batch, tgt_len]
            eps: Small constant for numerical stability

        Returns:
            features: [batch, tgt_len, 75] attention features with context
        """
        device = fwd_attention.device
        batch_size = src_tokens.size(0)
        tgt_len = tgt_tokens.size(1)
        src_len = src_tokens.size(1)

        # Align attention matrices to full target length
        # fwd_attention is [B, T-1, S] (predicts position 1 to T-1)
        # We need [B, T, S] where position 0 (SOS) has no attention
        fwd_aligned = torch.zeros(batch_size, tgt_len, src_len, device=device)
        if tgt_len > 1:
            fwd_aligned[:, 1:tgt_len, :] = fwd_attention[:, :tgt_len-1, :]

        bwd_aligned = torch.zeros(batch_size, tgt_len, src_len, device=device)
        if src_len > 1:
            # Transpose backward attention to [B, T, S]
            bwd_aligned[:, :, 1:src_len] = bwd_attention[:, :src_len-1, :].transpose(1, 2)

        # Create content masks (exclude special tokens)
        src_content_mask = self._get_content_mask(src_tokens)
        tgt_content_mask = self._get_content_mask(tgt_tokens)

        # Combined mask for attention
        attention_mask = tgt_content_mask.unsqueeze(2) * src_content_mask.unsqueeze(1)

        # Normalize attention over content tokens only
        fwd_masked = fwd_aligned * attention_mask
        bwd_masked = bwd_aligned * attention_mask

        fwd_norm = fwd_masked / (fwd_masked.sum(dim=2, keepdim=True) + eps)
        bwd_norm = bwd_masked / (bwd_masked.sum(dim=2, keepdim=True) + eps)

        # Extract feature groups
        alignment_features = self._extract_alignment_features(
            fwd_norm, bwd_norm, tgt_content_mask, eps
        )
        reciprocity_features = self._extract_reciprocity_features(
            fwd_norm, bwd_norm, tgt_content_mask, eps
        )
        sink_features = self._extract_sink_features(
            fwd_aligned, bwd_aligned, src_tokens, tgt_tokens,
            src_content_mask, tgt_content_mask, eps
        )

        # Combine base features: [B, T, 25]
        base_features = torch.cat([
            alignment_features,      # 12 dims
            reciprocity_features,    # 2 dims
            sink_features            # 11 dims
        ], dim=-1)

        # Apply context window: [B, T, 75]
        context_features = self._add_context_window(base_features)

        return context_features

    def _get_content_mask(self, tokens: torch.Tensor) -> torch.Tensor:
        """Create mask for content tokens (excluding special tokens)."""
        return (
            (tokens != self.pad_token) &
            (tokens != self.sos_token) &
            (tokens != self.eos_token)
        )

    def _extract_alignment_features(
        self,
        fwd_norm: torch.Tensor,
        bwd_norm: torch.Tensor,
        tgt_content_mask: torch.Tensor,
        eps: float
    ) -> torch.Tensor:
        """
        Extract alignment confidence features.

        For each target token, we extract:
        - Top-3 forward attention scores (how confident the alignment is)
        - For each top-3 source, the top-3 backward scores
          (how well the source aligns back)

        This captures "alignment confidence" - high scores indicate
        clear word correspondences, low scores indicate uncertainty.
        """
        device = fwd_norm.device
        batch_size, tgt_len, src_len = fwd_norm.shape

        # 12 features: 3 fwd + 3×3 bwd
        alignment_features = torch.zeros(batch_size, tgt_len, 12, device=device)

        for b in range(batch_size):
            for t in range(tgt_len):
                fwd_scores = fwd_norm[b, t, :]

                if fwd_scores.sum() > eps:
                    # Top-3 forward alignments
                    n_valid = min(3, (fwd_scores > 0).sum().item())
                    if n_valid > 0:
                        top_fwd_scores, top_src_indices = torch.topk(fwd_scores, n_valid)
                        alignment_features[b, t, :n_valid] = top_fwd_scores

                        # For each top source, get backward alignment strength
                        for i, src_idx in enumerate(top_src_indices):
                            if src_idx < bwd_norm.shape[2]:
                                bwd_col = bwd_norm[b, :, src_idx]
                                if bwd_col.sum() > eps:
                                    n_bwd = min(3, tgt_len)
                                    top_bwd_scores, _ = torch.topk(bwd_col, n_bwd)
                                    start_idx = 3 + i * 3
                                    alignment_features[b, t, start_idx:start_idx+n_bwd] = top_bwd_scores[:3]

        return alignment_features

    def _extract_reciprocity_features(
        self,
        fwd_norm: torch.Tensor,
        bwd_norm: torch.Tensor,
        tgt_content_mask: torch.Tensor,
        eps: float
    ) -> torch.Tensor:
        """
        Extract bidirectional alignment consistency features.

        Two measures:
        1. Self-cycle consistency (soft): For each target token t,
           - Find its attention over sources A[t,:]
           - Weight the backward attention by A to get B_weighted
           - Self-cycle[t] = sum(A[t,:] * B_weighted[t,:])
           High values = consistent bidirectional alignment

        2. Hard reciprocity (binary): For each target token t,
           - Find best source s = argmax A[t,:]
           - Check if argmax B[:,s] == t
           - If yes, hard_recip[t] = 1
        """
        device = fwd_norm.device
        batch_size, tgt_len, _ = fwd_norm.shape

        # Soft self-cycle consistency
        self_cycle = (fwd_norm * bwd_norm).sum(dim=2)

        # Hard reciprocity
        hard_recip = torch.zeros(batch_size, tgt_len, device=device)

        for b in range(batch_size):
            for t in range(tgt_len):
                if not tgt_content_mask[b, t]:
                    continue

                fwd_row = fwd_norm[b, t, :]
                if fwd_row.sum() < eps:
                    continue

                best_src = fwd_row.argmax().item()
                bwd_col = bwd_norm[b, :, best_src]

                if bwd_col.sum() >= eps and bwd_col.argmax().item() == t:
                    hard_recip[b, t] = 1.0

        return torch.stack([self_cycle, hard_recip], dim=-1)

    def _extract_sink_features(
        self,
        fwd_aligned: torch.Tensor,
        bwd_aligned: torch.Tensor,
        src_tokens: torch.Tensor,
        tgt_tokens: torch.Tensor,
        src_content_mask: torch.Tensor,
        tgt_content_mask: torch.Tensor,
        eps: float
    ) -> torch.Tensor:
        """
        Extract attention sink and entropy features.

        Attention "sinks" are special tokens (SOS, EOS, PAD) that often
        absorb attention when the model is uncertain. High attention to
        sinks correlates with translation errors.

        Features:
        - Total sink attention (fwd)
        - Attention to SOS, EOS, PAD separately
        - Backward sink at aligned position
        - Asymmetry between fwd/bwd sink
        - Attention entropy (full and content-only)
        - Entropy increase from content to full
        - Max content attention
        - Concentration ratio (top-1 / top-3)
        """
        device = fwd_aligned.device
        batch_size, tgt_len, src_len = fwd_aligned.shape

        # Initialize sink features: 11 dimensions
        sink_features = torch.zeros(batch_size, tgt_len, 11, device=device)

        # Create special token masks
        src_sos_mask = (src_tokens == self.sos_token).float()
        src_eos_mask = (src_tokens == self.eos_token).float()
        src_pad_mask = (src_tokens == self.pad_token).float()

        for b in range(batch_size):
            for t in range(tgt_len):
                fwd_row = fwd_aligned[b, t, :]

                # Attention to special tokens
                sink_total = (fwd_row * (1 - src_content_mask[b].float())).sum()
                sink_sos = (fwd_row * src_sos_mask[b]).sum()
                sink_eos = (fwd_row * src_eos_mask[b]).sum()
                sink_pad = (fwd_row * src_pad_mask[b]).sum()

                sink_features[b, t, 0] = sink_total
                sink_features[b, t, 1] = sink_sos
                sink_features[b, t, 2] = sink_eos
                sink_features[b, t, 3] = sink_pad

                # Backward sink at best alignment
                if fwd_row.sum() > eps:
                    best_src = fwd_row.argmax().item()
                    if best_src < bwd_aligned.shape[2]:
                        bwd_col = bwd_aligned[b, :, best_src]
                        tgt_non_content = (1 - tgt_content_mask[b].float())
                        sink_features[b, t, 4] = (bwd_col * tgt_non_content).sum()

                # Asymmetry
                sink_features[b, t, 5] = abs(sink_features[b, t, 0] - sink_features[b, t, 4])

                # Attention entropy
                full_entropy = self._compute_entropy(fwd_row, eps)
                content_attn = fwd_row * src_content_mask[b].float()
                content_entropy = self._compute_entropy(content_attn, eps)

                sink_features[b, t, 6] = full_entropy
                sink_features[b, t, 7] = content_entropy
                sink_features[b, t, 8] = full_entropy - content_entropy  # Entropy increase

                # Concentration metrics
                content_values = fwd_row[src_content_mask[b]]
                if len(content_values) > 0 and content_values.sum() > eps:
                    sink_features[b, t, 9] = content_values.max()  # Max content attention

                    if len(content_values) >= 3:
                        top3, _ = torch.topk(content_values, 3)
                        sink_features[b, t, 10] = top3[0] / (top3.sum() + eps)  # Concentration
                    else:
                        sink_features[b, t, 10] = 1.0

        return sink_features

    def _compute_entropy(self, distribution: torch.Tensor, eps: float) -> torch.Tensor:
        """Compute normalized entropy of attention distribution."""
        # Normalize
        dist_sum = distribution.sum()
        if dist_sum < eps:
            return torch.tensor(0.0, device=distribution.device)

        normalized = distribution / dist_sum
        normalized = normalized.clamp(min=eps)

        # Entropy
        entropy = -(normalized * normalized.log()).sum()

        # Normalize by max entropy
        n_nonzero = (distribution > eps).sum().float()
        max_entropy = torch.log(n_nonzero + eps)

        if max_entropy > eps:
            return entropy / max_entropy

        return torch.tensor(0.0, device=distribution.device)

    def _add_context_window(self, features: torch.Tensor) -> torch.Tensor:
        """
        Add context window features.

        For each position, concatenate features from neighboring positions
        to capture local context. With window_size=1, we get features from
        positions [t-1, t, t+1].

        Args:
            features: [batch, seq_len, feature_dim]

        Returns:
            context_features: [batch, seq_len, feature_dim * (2*window_size + 1)]
        """
        batch_size, seq_len, feature_dim = features.shape
        window = self.window_size

        # Pad sequence
        padded = F.pad(features, (0, 0, window, window), mode='constant', value=0)

        # Gather context
        context_list = []
        for offset in range(-window, window + 1):
            shifted = padded[:, window + offset:window + offset + seq_len, :]
            context_list.append(shifted)

        return torch.cat(context_list, dim=-1)


def extract_attention_features(
    fwd_attention: torch.Tensor,
    bwd_attention: torch.Tensor,
    src_tokens: torch.Tensor,
    tgt_tokens: torch.Tensor,
    pad_token: int = 0,
    sos_token: int = 1,
    eos_token: int = 2,
    window_size: int = 1
) -> torch.Tensor:
    """
    Convenience function to extract attention features.

    Args:
        fwd_attention: Forward cross-attention [batch, tgt_len-1, src_len]
        bwd_attention: Backward cross-attention [batch, src_len-1, tgt_len]
        src_tokens: Source token IDs [batch, src_len]
        tgt_tokens: Target token IDs [batch, tgt_len]
        pad_token: Padding token ID
        sos_token: Start-of-sequence token ID
        eos_token: End-of-sequence token ID
        window_size: Context window size

    Returns:
        features: [batch, tgt_len, 75] attention-based QE features
    """
    extractor = AttentionFeatureExtractor(
        pad_token=pad_token,
        sos_token=sos_token,
        eos_token=eos_token,
        window_size=window_size
    )
    return extractor.extract(fwd_attention, bwd_attention, src_tokens, tgt_tokens)
