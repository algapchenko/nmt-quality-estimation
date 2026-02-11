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
        """Extract 75 attention features using legacy (v2/v3) formulation."""
        batch_size = src_tokens.size(0)
        tgt_len = tgt_tokens.size(1)
        src_len = src_tokens.size(1)
        device = src_tokens.device

        # Sink features are computed on raw cross-attention tensors before
        # alignment, matching the original training/inference implementation.
        sink_features = self._extract_sink_features(
            fwd_attention, bwd_attention, src_tokens, tgt_tokens, eps
        )

        # Build full alignment matrices [B, T, S]
        fwd_aligned = torch.zeros(batch_size, tgt_len, src_len, device=device)
        bwd_aligned = torch.zeros(batch_size, tgt_len, src_len, device=device)

        if tgt_len > 1:
            fwd_aligned[:, 1:tgt_len, :] = fwd_attention
        if src_len > 1:
            bwd_aligned[:, :, 1:src_len] = bwd_attention.transpose(1, 2)

        # Mask out special tokens and normalize over content tokens only.
        src_content_mask = (
            (src_tokens != self.pad_token)
            & (src_tokens != self.sos_token)
            & (src_tokens != self.eos_token)
        )
        tgt_content_mask = (
            (tgt_tokens != self.pad_token)
            & (tgt_tokens != self.sos_token)
            & (tgt_tokens != self.eos_token)
        )
        attention_mask = tgt_content_mask.unsqueeze(2) * src_content_mask.unsqueeze(1)

        fwd_masked = fwd_aligned * attention_mask
        bwd_masked = bwd_aligned * attention_mask

        fwd_sums = fwd_masked.sum(dim=2, keepdim=True) + eps
        bwd_sums = bwd_masked.sum(dim=2, keepdim=True) + eps
        fwd_norm = fwd_masked / fwd_sums
        bwd_norm = bwd_masked / bwd_sums

        # Reciprocity features (2)
        self_cycle = (fwd_norm * bwd_norm).sum(dim=2)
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
                if bwd_col.sum() < eps:
                    continue
                if bwd_col.argmax().item() == t:
                    hard_recip[b, t] = 1.0

        # Alignment features (12)
        alignment_features = torch.zeros(batch_size, tgt_len, 12, device=device)
        for b in range(batch_size):
            for t in range(tgt_len):
                fwd_scores = fwd_norm[b, t, :]
                if fwd_scores.sum() <= 0:
                    continue

                top_k_actual = min(3, (fwd_scores > 0).sum().item())
                if top_k_actual <= 0:
                    continue

                top_fwd_scores, top_src_indices = torch.topk(fwd_scores, top_k_actual)
                alignment_features[b, t, :top_k_actual] = top_fwd_scores

                for i, src_idx in enumerate(top_src_indices):
                    if src_idx >= src_len:
                        continue
                    if src_idx < bwd_norm.shape[2]:
                        src_to_tgt_scores = bwd_norm[b, :, src_idx]
                    else:
                        src_to_tgt_scores = torch.zeros(tgt_len, device=device)
                    if src_to_tgt_scores.sum() <= 0:
                        continue
                    top_bwd_scores, _ = torch.topk(src_to_tgt_scores, min(3, tgt_len))
                    start_idx = 3 + i * 3
                    alignment_features[b, t, start_idx:start_idx + len(top_bwd_scores)] = top_bwd_scores[:3]

        # [12 alignment + 2 reciprocity + 11 sink] = 25 dims
        base_features = torch.cat(
            [
                alignment_features,
                self_cycle.unsqueeze(-1),
                hard_recip.unsqueeze(-1),
                sink_features,
            ],
            dim=-1,
        )

        return self._add_context_window(base_features)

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
        fwd_attention: torch.Tensor,
        bwd_attention: torch.Tensor,
        src_tokens: torch.Tensor,
        tgt_tokens: torch.Tensor,
        eps: float
    ) -> torch.Tensor:
        """Extract 11 sink/entropy features with legacy formulas."""
        batch_size, tgt_dec_len, src_len = fwd_attention.shape
        _, src_dec_len, tgt_len = bwd_attention.shape
        tgt_full_len = tgt_tokens.shape[1]
        device = src_tokens.device

        # Rebuild full forward/backward attention matrices as in legacy code.
        fwd_full = torch.zeros(batch_size, tgt_full_len, src_len, device=device)
        if tgt_dec_len > 0:
            actual_t = min(tgt_dec_len, tgt_full_len - 1)
            fwd_full[:, 1:1 + actual_t, :] = fwd_attention[:, :actual_t, :]

        bwd_full = torch.zeros(batch_size, src_len, tgt_len, device=device)
        if src_dec_len > 0:
            actual_s = min(src_dec_len, src_len - 1)
            bwd_full[:, 1:1 + actual_s, :] = bwd_attention[:, :actual_s, :]

        src_is_sos = (src_tokens == self.sos_token).float()
        src_is_eos = (src_tokens == self.eos_token).float()
        src_is_pad = (src_tokens == self.pad_token).float()
        src_is_special = src_is_sos + src_is_eos + src_is_pad
        src_is_content = 1.0 - src_is_special

        tgt_is_sos = (tgt_tokens == self.sos_token).float()
        tgt_is_eos = (tgt_tokens == self.eos_token).float()
        tgt_is_pad = (tgt_tokens == self.pad_token).float()
        tgt_is_special = tgt_is_sos + tgt_is_eos + tgt_is_pad
        tgt_is_content = 1.0 - tgt_is_special

        # Base sink features (6)
        fwd_sink_sos = (fwd_full * src_is_sos.unsqueeze(1)).sum(dim=2)
        fwd_sink_eos = (fwd_full * src_is_eos.unsqueeze(1)).sum(dim=2)
        fwd_sink_pad = (fwd_full * src_is_pad.unsqueeze(1)).sum(dim=2)
        fwd_sink_total = fwd_sink_sos + fwd_sink_eos + fwd_sink_pad

        # Legacy best alignment uses content-masked forward attention.
        fwd_content = fwd_full * src_is_content.unsqueeze(1)
        best_src_idx = fwd_content.argmax(dim=2)

        bwd_sink_at_align = torch.zeros(batch_size, tgt_full_len, device=device)
        for b in range(batch_size):
            for t in range(tgt_full_len):
                s_star = best_src_idx[b, t].item()
                if s_star < src_len:
                    bwd_from_s = bwd_full[b, s_star, :]
                    bwd_sink_at_align[b, t] = (bwd_from_s * tgt_is_special[b, :tgt_len]).sum()

        sink_asymmetry = torch.abs(fwd_sink_total - bwd_sink_at_align)

        # Extended features (5) - keep legacy entropy/concentration formulas.
        fwd_safe = fwd_full.clamp(min=eps)
        fwd_entropy_full = -(fwd_full * torch.log(fwd_safe)).sum(dim=2)

        fwd_content_sum = fwd_content.sum(dim=2, keepdim=True).clamp(min=eps)
        fwd_content_norm = fwd_content / fwd_content_sum
        fwd_content_safe = fwd_content_norm.clamp(min=eps)
        fwd_entropy_content = -(
            fwd_content_norm
            * torch.log(fwd_content_safe)
            * src_is_content.unsqueeze(1)
        ).sum(dim=2)

        entropy_increase = (fwd_entropy_full - fwd_entropy_content).clamp(min=0)
        fwd_max_content = (fwd_full * src_is_content.unsqueeze(1)).max(dim=2)[0]
        total_content_attn = fwd_content_sum.squeeze(2)
        concentration_ratio = fwd_max_content / total_content_attn.clamp(min=eps)

        sink_features = torch.stack(
            [
                fwd_sink_total,
                fwd_sink_sos,
                fwd_sink_eos,
                fwd_sink_pad,
                bwd_sink_at_align,
                sink_asymmetry,
                fwd_entropy_full,
                fwd_entropy_content,
                entropy_increase,
                fwd_max_content,
                concentration_ratio,
            ],
            dim=-1,
        )

        # Legacy behavior: special target tokens always get zero sink features.
        return sink_features * tgt_is_content.unsqueeze(2)

    def _compute_entropy(self, distribution: torch.Tensor, eps: float) -> torch.Tensor:
        """Compute raw (non-normalized) entropy of attention distribution.

        Note: Returns raw entropy H = -sum(p * log(p)), NOT normalized by max entropy.
        This matches the original training implementation.
        """
        dist_sum = distribution.sum()
        if dist_sum < eps:
            return torch.tensor(0.0, device=distribution.device)

        # Clamp for numerical stability
        dist_safe = distribution.clamp(min=eps)

        # Raw entropy (not normalized)
        entropy = -(distribution * torch.log(dist_safe)).sum()

        return entropy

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
