"""
Feature extraction for Quality Estimation.

This module provides two types of uncertainty signals:

1. Attention-based features (attention.py):
   - Bidirectional attention alignment
   - Attention sink patterns
   - Reciprocity measures

2. Output entropy (entropy.py):
   - Softmax distribution entropy
   - Top-k normalized entropy
"""

from .attention import AttentionFeatureExtractor
from .entropy import compute_output_entropy
