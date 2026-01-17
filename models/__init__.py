"""
Neural Machine Translation models with Quality Estimation.

This module provides:
- TransformerNMT: Single-direction translation model
- DualTransformerNMT: Bidirectional translation model
- QEClassifier: Token-level quality estimation head
"""

from .transformer import TransformerNMT
from .dual_transformer import DualTransformerNMT
from .qe_classifier import QEClassifier
