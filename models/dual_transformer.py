"""
Dual (Bidirectional) Transformer for Neural Machine Translation.

This model contains two translation directions (e.g., ZH→EN and EN→ZH)
which enables bidirectional attention analysis for Quality Estimation.

The key insight: by comparing attention patterns from both directions,
we can detect translation errors where source-target alignment is
inconsistent (attention misalignment).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import TransformerNMT


class DualTransformerNMT(nn.Module):
    """
    Bidirectional Neural Machine Translation model.

    Contains two TransformerNMT models:
    - zh2en: Translates src → tgt (e.g., Chinese → English)
    - en2zh: Translates tgt → src (e.g., English → Chinese)

    Note: The model uses zh2en/en2zh naming to match the checkpoint format.
    For other language pairs (e.g., FR-EN), these still work as forward/backward.

    This bidirectional setup enables:
    1. Round-trip translation consistency checking
    2. Bidirectional attention comparison for QE
    3. Self-supervised quality signals

    Args:
        src_vocab_size: Source language vocabulary size
        tgt_vocab_size: Target language vocabulary size
        d_model: Model dimension
        n_heads: Number of attention heads
        n_layers: Number of encoder/decoder layers
        d_ff: Feed-forward dimension
        max_length: Maximum sequence length
        dropout: Dropout probability
        pad_token: Padding token ID
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 3,
        d_ff: int = 512,
        max_length: int = 48,
        dropout: float = 0.1,
        pad_token: int = 0
    ):
        super().__init__()

        self.d_model = d_model
        self.max_length = max_length
        self.pad_token = pad_token

        # Forward model: src → tgt (zh2en for Chinese-English)
        self.zh2en = TransformerNMT(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            max_length=max_length,
            dropout=dropout,
            pad_token=pad_token
        )

        # Backward model: tgt → src (en2zh for Chinese-English)
        self.en2zh = TransformerNMT(
            src_vocab_size=tgt_vocab_size,
            tgt_vocab_size=src_vocab_size,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            max_length=max_length,
            dropout=dropout,
            pad_token=pad_token
        )

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        return_cross_attention: bool = False
    ):
        """
        Forward pass for both directions.

        Args:
            src: Source token IDs [batch, src_len]
            tgt: Target token IDs [batch, tgt_len]
            return_cross_attention: Whether to return attention weights

        Returns:
            fwd_logits: Forward direction logits [batch, tgt_len-1, tgt_vocab]
            bwd_logits: Backward direction logits [batch, src_len-1, src_vocab]
            fwd_attention: Forward cross-attention (if requested)
            bwd_attention: Backward cross-attention (if requested)
        """
        fwd_output = self.zh2en(src, tgt, return_cross_attention)
        bwd_output = self.en2zh(tgt, src, return_cross_attention)

        if return_cross_attention:
            fwd_logits, fwd_attention = fwd_output
            bwd_logits, bwd_attention = bwd_output
            return fwd_logits, bwd_logits, fwd_attention, bwd_attention

        return fwd_output, bwd_output

    def get_cross_attention(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor
    ):
        """
        Get cross-attention weights from both directions.

        This is the key method for Quality Estimation - it extracts
        the attention patterns that show how each target token
        attends to source tokens (and vice versa).

        Args:
            src: Source token IDs [batch, src_len]
            tgt: Target token IDs [batch, tgt_len]

        Returns:
            fwd_attention: [batch, tgt_len-1, src_len] - how target attends to source
            bwd_attention: [batch, src_len-1, tgt_len] - how source attends to target
        """
        self.eval()
        with torch.no_grad():
            _, _, fwd_attention, bwd_attention = self.forward(
                src, tgt, return_cross_attention=True
            )
        return fwd_attention, bwd_attention

    @torch.no_grad()
    def translate_forward(
        self,
        src: torch.Tensor,
        sos_token: int,
        eos_token: int,
        max_length: int = None
    ) -> torch.Tensor:
        """Translate src → tgt using greedy decoding."""
        return self.zh2en.translate(src, sos_token, eos_token, max_length)

    @torch.no_grad()
    def translate_backward(
        self,
        tgt: torch.Tensor,
        sos_token: int,
        eos_token: int,
        max_length: int = None
    ) -> torch.Tensor:
        """Translate tgt → src using greedy decoding."""
        return self.en2zh.translate(tgt, sos_token, eos_token, max_length)

    def freeze_translation_models(self):
        """
        Freeze translation model parameters.

        Called when training only the QE classifier on top of
        pretrained translation models.
        """
        for param in self.zh2en.parameters():
            param.requires_grad = False
        for param in self.en2zh.parameters():
            param.requires_grad = False

    def unfreeze_translation_models(self):
        """Unfreeze translation model parameters."""
        for param in self.zh2en.parameters():
            param.requires_grad = True
        for param in self.en2zh.parameters():
            param.requires_grad = True
