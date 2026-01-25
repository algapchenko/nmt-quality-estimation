"""
Transformer model for Neural Machine Translation.

This implementation matches the architecture used for training the ZH-EN
quality estimation model. Key features:
- Pre-norm architecture (LayerNorm before attention/FFN)
- GELU activation
- Separate cross-attention modules (not integrated into decoder blocks)
- Sequential FFN module

The model is designed to be small enough to train on consumer hardware
while still demonstrating the key concepts of attention-based translation.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding.

    Adds position information to token embeddings using sine and cosine
    functions of different frequencies.
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 512):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, :x.size(1), :])


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention mechanism.

    Computes scaled dot-product attention across multiple heads.

    Args:
        d_model: Model dimension
        n_heads: Number of attention heads
        return_attention: Whether to return attention weights
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        return_attention: bool = False
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.d_proj = self.d_k * self.n_heads
        self.return_attention = return_attention

        self.W_q = nn.Linear(d_model, self.d_proj)
        self.W_k = nn.Linear(d_model, self.d_proj)
        self.W_v = nn.Linear(d_model, self.d_proj)
        self.W_o = nn.Linear(self.d_proj, d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor = None
    ):
        """
        Compute multi-head attention.

        Args:
            query: [batch, seq_q, d_model]
            key: [batch, seq_k, d_model]
            value: [batch, seq_k, d_model]
            mask: Optional attention mask

        Returns:
            output: [batch, seq_q, d_model]
            attention_weights: [batch, seq_q, seq_k] (if return_attention=True)
        """
        B, S_q, _ = query.size()
        S_k = key.size(1)

        Q = self.W_q(query).view(B, S_q, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(B, S_k, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(B, S_k, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attn_weights = F.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(B, S_q, self.d_proj)
        output = self.W_o(context)

        if self.return_attention:
            # Average attention weights across heads
            return output, attn_weights.mean(dim=1)

        return output


class TransformerBlock(nn.Module):
    """
    Transformer encoder/decoder block with self-attention and FFN.

    Uses pre-norm architecture: LayerNorm before each sub-layer.
    This block is used for both encoder and decoder self-attention.
    Cross-attention is handled separately in the TransformerModel.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1
    ):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Pre-norm self-attention with residual
        norm_x = self.norm1(x)
        attn_out = self.attention(norm_x, norm_x, norm_x, mask)
        x = x + self.dropout(attn_out)

        # Pre-norm FFN with residual
        norm_x = self.norm2(x)
        ffn_out = self.ffn(norm_x)
        return x + self.dropout(ffn_out)


class TransformerNMT(nn.Module):
    """
    Transformer model for Neural Machine Translation.

    This architecture uses:
    - Separate encoder blocks (self-attention only)
    - Separate decoder blocks (self-attention only)
    - Separate cross-attention modules between decoder and encoder

    This separation allows for easy extraction of cross-attention weights
    for Quality Estimation.

    Args:
        src_vocab_size: Source vocabulary size
        tgt_vocab_size: Target vocabulary size
        d_model: Model dimension (default: 192 for ZH-EN)
        n_heads: Number of attention heads (default: 6 for ZH-EN)
        n_layers: Number of encoder/decoder layers (default: 3 for ZH-EN)
        d_ff: Feed-forward dimension (default: 512 for ZH-EN)
        max_length: Maximum sequence length (default: 48 for ZH-EN)
        dropout: Dropout probability (default: 0.1)
        pad_token: Padding token ID (default: 0)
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

        # Embeddings
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_token)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_token)
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_length)

        # Encoder blocks (self-attention only)
        self.encoder = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # Decoder blocks (self-attention only)
        self.decoder = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # Separate cross-attention modules
        self.cross_attention = nn.ModuleList([
            MultiHeadAttention(d_model, n_heads, return_attention=True)
            for _ in range(n_layers)
        ])

        # Cross-attention layer norms
        self.cross_norm = nn.ModuleList([
            nn.LayerNorm(d_model)
            for _ in range(n_layers)
        ])

        # Output projection
        self.final_norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)

    def create_padding_mask(self, x: torch.Tensor) -> torch.Tensor:
        """Create mask for padding tokens."""
        return (x != self.pad_token).unsqueeze(1).unsqueeze(2)

    def create_causal_mask(self, size: int, device: torch.device) -> torch.Tensor:
        """Create causal mask for autoregressive decoding."""
        return torch.tril(torch.ones(size, size, device=device)).unsqueeze(0).unsqueeze(0)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Encode source sequence.

        Args:
            src: Source token IDs [batch, src_len]
            src_mask: Padding mask [batch, 1, 1, src_len]

        Returns:
            Encoder output [batch, src_len, d_model]
        """
        x = self.src_embedding(src) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)

        for layer in self.encoder:
            x = layer(x, src_mask)

        return x

    def decode(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None,
        return_cross_attention: bool = False
    ):
        """
        Decode target sequence.

        Args:
            tgt: Target token IDs [batch, tgt_len]
            memory: Encoder output [batch, src_len, d_model]
            src_mask: Source padding mask
            tgt_mask: Target causal + padding mask
            return_cross_attention: Whether to return attention weights

        Returns:
            output: Output logits [batch, tgt_len, vocab_size]
            attention: Cross-attention weights (if requested)
        """
        x = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_encoder(x)

        cross_attentions = []

        for i in range(len(self.decoder)):
            # Self-attention in decoder block
            x = self.decoder[i](x, tgt_mask)

            # Cross-attention with encoder output
            norm_x = self.cross_norm[i](x)
            cross_out, attn = self.cross_attention[i](norm_x, memory, memory, src_mask)
            x = x + self.dropout(cross_out)

            if return_cross_attention:
                cross_attentions.append(attn)

        x = self.final_norm(x)
        output = self.output_projection(x)

        if return_cross_attention:
            # Average attention across layers
            avg_attention = torch.stack(cross_attentions).mean(dim=0)
            return output, avg_attention

        return output

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        return_cross_attention: bool = False
    ):
        """
        Forward pass for training.

        Args:
            src: Source token IDs [batch, src_len]
            tgt: Target token IDs [batch, tgt_len]
            return_cross_attention: Whether to return attention weights

        Returns:
            logits: Output logits [batch, tgt_len-1, vocab_size]
            attention: Cross-attention weights (if requested)
        """
        src_mask = self.create_padding_mask(src)

        # Teacher forcing: use tgt[:-1] as input
        tgt_input = tgt[:, :-1]
        tgt_mask = self.create_padding_mask(tgt_input) * self.create_causal_mask(
            tgt_input.size(1), tgt.device
        )

        encoder_states = self.encode(src, src_mask)
        return self.decode(tgt_input, encoder_states, src_mask, tgt_mask, return_cross_attention)

    @torch.no_grad()
    def translate(
        self,
        src: torch.Tensor,
        sos_token: int,
        eos_token: int,
        max_length: int = None
    ) -> torch.Tensor:
        """
        Translate source sequence using greedy decoding.

        Args:
            src: Source token IDs [batch, src_len]
            sos_token: Start-of-sequence token ID
            eos_token: End-of-sequence token ID
            max_length: Maximum output length

        Returns:
            Generated token IDs [batch, gen_len]
        """
        self.eval()
        max_length = max_length or self.max_length
        batch_size = src.size(0)
        device = src.device

        # Encode source
        src_mask = self.create_padding_mask(src)
        encoder_output = self.encode(src, src_mask)

        # Initialize target with SOS
        tgt_ids = torch.full((batch_size, 1), sos_token, dtype=torch.long, device=device)

        for _ in range(max_length - 1):
            tgt_mask = self.create_causal_mask(tgt_ids.size(1), device)
            logits = self.decode(tgt_ids, encoder_output, src_mask, tgt_mask)

            # Greedy selection
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tgt_ids = torch.cat([tgt_ids, next_token], dim=1)

            # Check for EOS
            if (next_token == eos_token).all():
                break

        return tgt_ids
