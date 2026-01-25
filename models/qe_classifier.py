"""
Quality Estimation Classifier.

This module provides the QE head that predicts token-level quality
(OK/BAD) from attention features and optional entropy features.

Architecture:
- Input projection with LayerNorm
- Two hidden layers with GELU and dropout
- Binary output (probability of BAD)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class QEClassifier(nn.Module):
    """
    Token-level Quality Estimation classifier.

    Takes extracted attention features and predicts the probability
    that each token is a translation error (BAD).

    Architecture:
        Input (75 features) → Linear(128) → LayerNorm → ReLU → Dropout
        → Linear(128) + Residual → Linear(64) → LayerNorm → ReLU → Dropout
        → Linear(1) → Sigmoid

    Args:
        input_dim: Number of input features (default: 75 attention features)
        hidden_dim: Hidden layer dimension (default: 128)
        dropout: Dropout probability (default: 0.2)
    """

    def __init__(
        self,
        input_dim: int = 75,
        hidden_dim: int = 128,
        dropout: float = 0.2
    ):
        super().__init__()

        self.input_projection = nn.Linear(input_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.hidden1 = nn.Linear(hidden_dim, hidden_dim)
        self.hidden2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.output = nn.Linear(hidden_dim // 2, 1)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim // 2)

        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Predict quality scores for each token.

        Args:
            features: [batch, seq_len, input_dim] QE features

        Returns:
            logits: [batch, seq_len] raw logits (apply sigmoid for probabilities)
        """
        x = self.input_projection(features)
        x = self.norm1(x)
        x = F.relu(x)
        x = self.dropout(x)

        # Residual connection
        h1 = self.hidden1(x)
        h1 = F.relu(h1)
        h1 = self.dropout(h1)
        x = x + h1

        x = self.hidden2(x)
        x = self.norm2(x)
        x = F.relu(x)
        x = self.dropout(x)

        return self.output(x).squeeze(-1)

    def predict_proba(self, features: torch.Tensor) -> torch.Tensor:
        """
        Predict BAD probabilities.

        Args:
            features: [batch, seq_len, input_dim] QE features

        Returns:
            probs: [batch, seq_len] probability of BAD for each token
        """
        logits = self.forward(features)
        return torch.sigmoid(logits)

    def predict(
        self,
        features: torch.Tensor,
        threshold: float = 0.5
    ) -> torch.Tensor:
        """
        Predict binary labels (0=OK, 1=BAD).

        Args:
            features: [batch, seq_len, input_dim] QE features
            threshold: Classification threshold

        Returns:
            labels: [batch, seq_len] binary predictions
        """
        probs = self.predict_proba(features)
        return (probs > threshold).long()


class QEModel(nn.Module):
    """
    Complete Quality Estimation model.

    Combines the dual translation model with feature extraction
    and the QE classifier for end-to-end quality prediction.

    Args:
        dual_model: Pretrained DualTransformerNMT
        attention_dim: Dimension of attention features (default: 75)
        use_entropy: Whether to include entropy features (default: True)
        hidden_dim: QE classifier hidden dimension
        dropout: Dropout probability
        pad_token: Padding token ID
        sos_token: Start-of-sequence token ID
        eos_token: End-of-sequence token ID
    """

    def __init__(
        self,
        dual_model,
        attention_dim: int = 75,
        use_entropy: bool = True,
        hidden_dim: int = 128,
        dropout: float = 0.2,
        pad_token: int = 0,
        sos_token: int = 1,
        eos_token: int = 2
    ):
        super().__init__()

        self.dual_model = dual_model
        self.use_entropy = use_entropy
        self.pad_token = pad_token
        self.sos_token = sos_token
        self.eos_token = eos_token

        # Feature dimensions
        input_dim = attention_dim + (1 if use_entropy else 0)

        # QE classifier
        self.classifier = QEClassifier(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            dropout=dropout
        )

        # Feature extractor (imported at runtime to avoid circular imports)
        from features.attention import AttentionFeatureExtractor
        from features.entropy import EntropyFeature

        self.attention_extractor = AttentionFeatureExtractor(
            pad_token=pad_token,
            sos_token=sos_token,
            eos_token=eos_token,
            window_size=1
        )

        if use_entropy:
            self.entropy_extractor = EntropyFeature(top_k=20, normalize=True)

    def extract_features(
        self,
        src_tokens: torch.Tensor,
        tgt_tokens: torch.Tensor
    ) -> torch.Tensor:
        """
        Extract QE features from token sequences.

        Args:
            src_tokens: Source token IDs [batch, src_len]
            tgt_tokens: Target token IDs [batch, tgt_len]

        Returns:
            features: [batch, tgt_len, feature_dim] combined features
        """
        # Get attention from both directions
        fwd_attn, bwd_attn = self.dual_model.get_cross_attention(src_tokens, tgt_tokens)

        # Extract attention features
        attn_features = self.attention_extractor.extract(
            fwd_attn, bwd_attn, src_tokens, tgt_tokens
        )

        if self.use_entropy:
            # Extract entropy features
            entropy_features = self.entropy_extractor.extract(
                self.dual_model.zh2en, src_tokens, tgt_tokens
            )
            # Combine
            features = torch.cat([attn_features, entropy_features], dim=-1)
        else:
            features = attn_features

        return features

    def forward(
        self,
        src_tokens: torch.Tensor,
        tgt_tokens: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict quality scores.

        Args:
            src_tokens: Source token IDs [batch, src_len]
            tgt_tokens: Target token IDs [batch, tgt_len]

        Returns:
            logits: [batch, tgt_len] QE logits
        """
        features = self.extract_features(src_tokens, tgt_tokens)
        return self.classifier(features)

    def predict(
        self,
        src_tokens: torch.Tensor,
        tgt_tokens: torch.Tensor,
        threshold: float = 0.5
    ):
        """
        Predict token-level quality labels.

        Args:
            src_tokens: Source token IDs [batch, src_len]
            tgt_tokens: Target token IDs [batch, tgt_len]
            threshold: Classification threshold

        Returns:
            probs: [batch, tgt_len] BAD probabilities
            labels: [batch, tgt_len] binary predictions (0=OK, 1=BAD)
        """
        features = self.extract_features(src_tokens, tgt_tokens)
        probs = self.classifier.predict_proba(features)
        labels = (probs > threshold).long()
        return probs, labels

    def freeze_translation_models(self):
        """Freeze translation model parameters for QE training."""
        self.dual_model.freeze_translation_models()

    def unfreeze_translation_models(self):
        """Unfreeze translation model parameters."""
        self.dual_model.unfreeze_translation_models()
