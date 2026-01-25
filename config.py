"""
Configuration for NMT Quality Estimation models.

Contains hyperparameters and paths for:
- ZH-EN (Chinese-English) model
- FR-EN (French-English) model
"""

import os

# Get the project root directory
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


# ============= ZH-EN Configuration =============
ZH_EN_CONFIG = {
    # Model architecture
    'D_MODEL': 192,
    'N_HEADS': 6,
    'N_LAYERS': 3,
    'D_FF': 512,
    'MAX_LENGTH': 48,

    # Tokens
    'PAD_TOKEN': 0,
    'SOS_TOKEN': 1,
    'EOS_TOKEN': 2,
    'UNK_TOKEN': 3,

    # Feature dimensions
    'ATTN_FEATURES': 75,  # 25 base * 3 context positions

    # Paths (relative to project root)
    'ZH_SP_MODEL': os.path.join(PROJECT_ROOT, 'data', 'zh_en', 'sp_zh.model'),
    'EN_VOCAB_PATH': os.path.join(PROJECT_ROOT, 'data', 'zh_en', 'en_vocab.pkl'),
    'QE_MODEL_PATH': os.path.join(PROJECT_ROOT, 'checkpoints', 'zh_en', 'qe_model.pth'),
}


# ============= FR-EN Configuration =============
FR_EN_CONFIG = {
    # Model architecture
    'D_MODEL': 256,
    'N_HEADS': 8,
    'N_LAYERS': 2,
    'D_FF': 1024,
    'MAX_LENGTH': 25,

    # Tokens
    'PAD_TOKEN': 0,
    'SOS_TOKEN': 1,
    'EOS_TOKEN': 2,
    'UNK_TOKEN': 3,

    # Feature dimensions
    'ATTN_FEATURES': 75,  # 25 base * 3 context positions

    # Paths (relative to project root)
    'VOCAB_PATH': os.path.join(PROJECT_ROOT, 'data', 'fr_en', 'vocab.pkl'),
    'QE_MODEL_PATH': os.path.join(PROJECT_ROOT, 'checkpoints', 'fr_en', 'qe_model.pth'),
}
