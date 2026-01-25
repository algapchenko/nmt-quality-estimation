"""
Configuration for Chinese-English translation model.

Chinese-English is a more challenging language pair due to:
- Different writing systems (logographic vs alphabetic)
- Different word segmentation approaches
- Greater structural differences between languages

This configuration uses a slightly deeper model with longer
sequence length to handle these challenges.
"""

import os

_CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_CONFIG_DIR)

ZH_EN_CONFIG = {
    # Special tokens
    "PAD_TOKEN": 0,
    "SOS_TOKEN": 1,
    "EOS_TOKEN": 2,
    "UNK_TOKEN": 3,

    # Sequence length (longer for Chinese)
    "MAX_LENGTH": 48,

    # Model architecture
    "D_MODEL": 192,
    "N_HEADS": 6,
    "N_LAYERS": 3,
    "D_FF": 512,
    "DROPOUT": 0.1,

    # QE features
    "BASE_FEATURES": 25,      # Alignment (12) + reciprocity (2) + sink (11)
    "WINDOW_SIZE": 1,         # Context window: [-1, 0, +1]
    "ATTN_FEATURES": 75,      # BASE_FEATURES * (2 * WINDOW_SIZE + 1)

    # Training
    "BATCH_SIZE": 32,
    "LEARNING_RATE": 1e-4,
    "NMT_EPOCHS": 15,
    "QE_EPOCHS": 15,

    # Tokenization
    "ZH_SP_VOCAB_SIZE": 16000,   # SentencePiece for Chinese
    "EN_MIN_FREQ": 4,           # Word-level for English

    # Paths (absolute)
    "ZH_SP_MODEL": os.path.join(_PROJECT_ROOT, "data/zh_en/sp_zh.model"),
    "EN_VOCAB_PATH": os.path.join(_PROJECT_ROOT, "data/zh_en/en_vocab.pkl"),
    "NMT_MODEL_PATH": os.path.join(_PROJECT_ROOT, "checkpoints/zh_en/nmt_model.pth"),
    "QE_MODEL_PATH": os.path.join(_PROJECT_ROOT, "checkpoints/zh_en/qe_model_attn75.pth"),
    "ANNOTATIONS_PATH": os.path.join(_PROJECT_ROOT, "data/zh_en/qe_annotations.json"),
}
