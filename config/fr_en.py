"""
Configuration for French-English translation model.

This configuration defines a compact transformer suitable for
training on consumer hardware while still achieving reasonable
translation quality for QE demonstration purposes.
"""

import os

_CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_CONFIG_DIR)

FR_EN_CONFIG = {
    # Special tokens
    "PAD_TOKEN": 0,
    "SOS_TOKEN": 1,
    "EOS_TOKEN": 2,
    "UNK_TOKEN": 3,

    # Sequence length
    "MAX_LENGTH": 25,

    # Model architecture
    "D_MODEL": 256,
    "N_HEADS": 8,
    "N_LAYERS": 2,
    "D_FF": 1024,
    "DROPOUT": 0.1,

    # QE features
    "BASE_FEATURES": 25,      # Alignment (12) + reciprocity (2) + sink (11)
    "WINDOW_SIZE": 1,         # Context window: [-1, 0, +1]
    "ATTN_FEATURES": 75,      # BASE_FEATURES * (2 * WINDOW_SIZE + 1)

    # Training
    "BATCH_SIZE": 64,
    "LEARNING_RATE": 1e-4,
    "NMT_EPOCHS": 20,
    "QE_EPOCHS": 15,

    # Paths (absolute)
    "VOCAB_PATH": os.path.join(_PROJECT_ROOT, "data/fr_en/vocab.pkl"),
    "NMT_MODEL_PATH": os.path.join(_PROJECT_ROOT, "checkpoints/fr_en/nmt_model.pth"),
    "QE_MODEL_PATH": os.path.join(_PROJECT_ROOT, "checkpoints/fr_en/qe_model_attn75.pth"),
    "ANNOTATIONS_PATH": os.path.join(_PROJECT_ROOT, "data/fr_en/qe_annotations.json"),
}
