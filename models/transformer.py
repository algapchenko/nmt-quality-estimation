"""
Transformer model for Neural Machine Translation.

This implementation follows the original "Attention Is All You Need" architecture
with some modifications for simplicity and interpretability:
- Pre-norm architecture (LayerNorm before attention/FFN)
- GELU activation instead of ReLU
- Configurable cross-attention that can return attention weights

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
    functions of different frequencies, allowing the model to learn
    relative positions without explicit position embeddings.
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]

        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input embeddings."""
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention mechanism.

    Computes scaled dot-product attention across multiple heads,
    allowing the model to jointly attend to information from
    different representation subspaces.

    Args:
        d_model: Model dimension
        n_heads: Number of attention heads
        dropout: Dropout probability
        return_attention: Whether to return attention weights
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        return_attention: bool = False
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.return_attention = return_attention

        # Linear projections for Q, K, V
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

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
        batch_size = query.size(0)
        seq_q = query.size(1)
        seq_k = key.size(1)

        # Linear projections and reshape for multi-head
        Q = self.W_q(query).view(batch_size, seq_q, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, seq_k, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, seq_k, self.n_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # Apply attention to values
        context = torch.matmul(attention_weights, V)

        # Reshape and project output
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_q, self.d_model)
        output = self.W_o(context)

        if self.return_attention:
            # Average attention weights across heads
            avg_attention = attention_weights.mean(dim=1)
            return output, avg_attention

        return output


class FeedForward(nn.Module):
    """
    Position-wise feed-forward network.

    Two linear transformations with GELU activation in between.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout(F.gelu(self.linear1(x))))


class EncoderLayer(nn.Module):
    """
    Single encoder layer with self-attention and feed-forward.

    Uses pre-norm architecture: LayerNorm is applied before
    each sub-layer rather than after.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        # Self-attention with residual
        norm_x = self.norm1(x)
        x = x + self.dropout(self.self_attention(norm_x, norm_x, norm_x, mask))

        # Feed-forward with residual
        norm_x = self.norm2(x)
        x = x + self.dropout(self.feed_forward(norm_x))

        return x


class DecoderLayer(nn.Module):
    """
    Single decoder layer with self-attention, cross-attention, and feed-forward.

    The cross-attention mechanism attends to encoder outputs, allowing
    the decoder to focus on relevant parts of the source sentence.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        return_cross_attention: bool = False
    ):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attention = MultiHeadAttention(
            d_model, n_heads, dropout, return_attention=return_cross_attention
        )
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.return_cross_attention = return_cross_attention

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None
    ):
        # Self-attention with residual
        norm_x = self.norm1(x)
        x = x + self.dropout(self.self_attention(norm_x, norm_x, norm_x, tgt_mask))

        # Cross-attention with residual
        norm_x = self.norm2(x)
        if self.return_cross_attention:
            cross_out, attention = self.cross_attention(
                norm_x, encoder_output, encoder_output, src_mask
            )
            x = x + self.dropout(cross_out)
        else:
            x = x + self.dropout(
                self.cross_attention(norm_x, encoder_output, encoder_output, src_mask)
            )

        # Feed-forward with residual
        norm_x = self.norm3(x)
        x = x + self.dropout(self.feed_forward(norm_x))

        if self.return_cross_attention:
            return x, attention
        return x


class TransformerNMT(nn.Module):
    """
    Transformer model for Neural Machine Translation.

    This model translates from source language to target language
    using the encoder-decoder architecture with attention.

    Key features:
    - Configurable architecture (layers, heads, dimensions)
    - Optional cross-attention weight extraction for QE
    - Greedy decoding for inference

    Args:
        src_vocab_size: Source vocabulary size
        tgt_vocab_size: Target vocabulary size
        d_model: Model dimension (default: 256)
        n_heads: Number of attention heads (default: 8)
        n_layers: Number of encoder/decoder layers (default: 2)
        d_ff: Feed-forward dimension (default: 1024)
        max_length: Maximum sequence length (default: 50)
        dropout: Dropout probability (default: 0.1)
        pad_token: Padding token ID (default: 0)
    """

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 2,
        d_ff: int = 1024,
        max_length: int = 50,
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
        self.pos_encoding = PositionalEncoding(d_model, max_length, dropout)

        # Encoder layers
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout)
            for _ in range(n_layers)
        ])

        # Decoder layers (with cross-attention extraction capability)
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(d_model, n_heads, d_ff, dropout, return_cross_attention=True)
            for _ in range(n_layers)
        ])

        # Output projection
        self.final_norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, tgt_vocab_size)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier uniform."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def create_padding_mask(self, x: torch.Tensor) -> torch.Tensor:
        """Create mask for padding tokens."""
        return (x != self.pad_token).unsqueeze(1).unsqueeze(2)

    def create_causal_mask(self, size: int, device: torch.device) -> torch.Tensor:
        """Create causal mask for autoregressive decoding."""
        mask = torch.tril(torch.ones(size, size, device=device))
        return mask.unsqueeze(0).unsqueeze(0)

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
        x = self.pos_encoding(x)

        for layer in self.encoder_layers:
            x = layer(x, src_mask)

        return x

    def decode(
        self,
        tgt: torch.Tensor,
        encoder_output: torch.Tensor,
        src_mask: torch.Tensor = None,
        tgt_mask: torch.Tensor = None,
        return_cross_attention: bool = False
    ):
        """
        Decode target sequence.

        Args:
            tgt: Target token IDs [batch, tgt_len]
            encoder_output: Encoder output [batch, src_len, d_model]
            src_mask: Source padding mask
            tgt_mask: Target causal + padding mask
            return_cross_attention: Whether to return attention weights

        Returns:
            logits: Output logits [batch, tgt_len, vocab_size]
            attention: Cross-attention weights (if requested)
        """
        x = self.tgt_embedding(tgt) * math.sqrt(self.d_model)
        x = self.pos_encoding(x)

        cross_attentions = []
        for layer in self.decoder_layers:
            x, attention = layer(x, encoder_output, src_mask, tgt_mask)
            if return_cross_attention:
                cross_attentions.append(attention)

        x = self.final_norm(x)
        logits = self.output_projection(x)

        if return_cross_attention:
            # Average attention across layers
            avg_attention = torch.stack(cross_attentions).mean(dim=0)
            return logits, avg_attention

        return logits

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
        # Create masks
        src_mask = self.create_padding_mask(src)

        # Teacher forcing: use tgt[:-1] as input, predict tgt[1:]
        tgt_input = tgt[:, :-1]
        tgt_padding_mask = self.create_padding_mask(tgt_input)
        tgt_causal_mask = self.create_causal_mask(tgt_input.size(1), tgt.device)
        tgt_mask = tgt_padding_mask * tgt_causal_mask

        # Encode and decode
        encoder_output = self.encode(src, src_mask)
        return self.decode(
            tgt_input, encoder_output, src_mask, tgt_mask, return_cross_attention
        )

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
