# Bidirectional Attention-Based Quality Estimation for Neural Machine Translation

This repository implements a novel approach to **token-level Quality Estimation (QE)** for machine translation using bidirectional cross-attention analysis.

## Key Idea

Traditional QE methods rely on external quality labels or complex pretrained models. Our approach leverages **internal attention patterns** from a bidirectional translation model to detect translation errors without external resources.

The key insight: **Attention misalignment between forward (src→tgt) and backward (tgt→src) directions correlates with translation errors.**

![QE Architecture](docs/architecture.png)

## Features

- **Bidirectional attention analysis** - Compare attention patterns from both translation directions
- **75 attention-based features** including:
  - Alignment confidence scores
  - Reciprocal alignment consistency
  - Attention sink patterns
  - Attention entropy
- **Optional entropy features** - Output distribution uncertainty
- **Token-level predictions** - OK/BAD classification for each word
- **Support for multiple language pairs** - ZH-EN and FR-EN

## Results

### Ablation Study: Attention vs Entropy Features

We conducted an ablation study to understand the contribution of each feature type:

#### ZH-EN (Chinese → English)

| Model | Features | ROC-AUC | F1 (BAD) | Precision | Recall |
|-------|----------|---------|----------|-----------|--------|
| Entropy-only | 1 | 0.7164 | 0.493 | 0.415 | 0.607 |
| **Attention-only** | 75 | **0.7724** | **0.543** | 0.456 | 0.671 |
| Attention + Entropy | 76 | **0.8046** | **0.575** | 0.502 | 0.673 |

#### FR-EN (French → English)

| Model | Features | ROC-AUC | F1 (BAD) | Precision | Recall |
|-------|----------|---------|----------|-----------|--------|
| Attention-only | 75 | 0.8027 | 0.462 | 0.391 | 0.563 |
| **Entropy-only** | 1 | **0.8109** | **0.481** | 0.405 | 0.592 |
| Attention + Entropy | 76 | **0.8624** | **0.541** | 0.498 | 0.593 |

### Key Findings

1. **Language pair matters**:
   - ZH-EN: Attention features outperform entropy (+7.8% ROC-AUC)
   - FR-EN: Entropy slightly outperforms attention (-1.0% ROC-AUC)

2. **Complementary signals**: Combining attention + entropy improves results for **both** language pairs (+4-7% over best single feature type)

3. **Interpretation**:
   - **Attention features** capture alignment errors (word order, untranslated words)
   - **Entropy features** capture model uncertainty (rare words, ambiguous translations)
   - Distant language pairs (ZH-EN) benefit more from alignment analysis
   - Similar language pairs (FR-EN) have cleaner alignments, so entropy helps more

## Installation

```bash
git clone https://github.com/algapchenko/nmt-quality-estimation.git
cd nmt-quality-estimation
pip install -r requirements.txt
```

## Quick Start

### Using Pretrained Models

Download pretrained models from [HuggingFace](https://huggingface.co/alex-gapch/nmt-qe-models):

```python
from huggingface_hub import hf_hub_download

# Download ZH-EN model
model_path = hf_hub_download(
    repo_id="alex-gapch/nmt-qe-models",
    filename="zh_en/qe_model.pth"
)
```

### Run Demo

```bash
# Interactive demo
python inference/demo.py --lang zh-en --interactive

# Batch demo with examples
python inference/demo.py --lang zh-en
```

### Example Output

```
[1] Source: 我不明白她昨天为什么没有来参加会议
    Reference: I do not understand why she did not come to the meeting yesterday
    MT: i don't understand why she did not attend the meeting yesterday.
    QE: i don't understand why she did(0.54) not attend(0.54) the meeting yesterday.(0.56)
    BAD: 3/11
```

Tokens with probability > 0.5 are marked as potentially erroneous.

## Training Your Own Model

### 1. Prepare Data

Parallel corpus format (tab-separated):
```
source_sentence\ttarget_sentence
源句子\tTarget sentence
```

### 2. Train NMT Model

```bash
python training/train_nmt.py \
    --lang zh-en \
    --data data/zh_en/train.txt \
    --epochs 15
```

### 3. Generate QE Annotations

Use Gemini API to annotate translation quality:

```bash
python training/annotate_qe.py \
    --input data/zh_en/translations.json \
    --output data/zh_en/annotations.json \
    --api-key YOUR_GEMINI_API_KEY
```

### 4. Train QE Classifier

```bash
python training/train_qe.py \
    --lang zh-en \
    --annotations data/zh_en/annotations.json \
    --use-entropy
```

## Project Structure

```
nmt-quality-estimation/
├── config/
│   ├── fr_en.py          # FR-EN configuration
│   └── zh_en.py          # ZH-EN configuration
├── models/
│   ├── transformer.py    # Transformer architecture
│   ├── dual_transformer.py  # Bidirectional model
│   └── qe_classifier.py  # QE classification head
├── features/
│   ├── attention.py      # Attention feature extraction
│   └── entropy.py        # Output entropy computation
├── training/
│   ├── train_nmt.py      # NMT training script
│   ├── annotate_qe.py    # QE annotation with Gemini
│   └── train_qe.py       # QE classifier training
├── inference/
│   └── demo.py           # Interactive demo
├── data/                 # Data directory (not included)
└── checkpoints/          # Model checkpoints (not included)
```

## Feature Description

### Alignment Features (12 dimensions)
- **Top-3 forward attention scores**: Confidence of target-to-source alignment
- **Backward scores for aligned sources**: How well sources align back

### Reciprocity Features (2 dimensions)
- **Self-cycle consistency**: Soft bidirectional alignment measure
- **Hard reciprocity**: Binary indicator of mutual best alignment

### Attention Sink Features (11 dimensions)
- **Sink to special tokens**: Attention to SOS, EOS, PAD (indicates uncertainty)
- **Attention entropy**: Distribution spread
- **Concentration ratio**: How focused the attention is

### Context Window
Features are computed for positions [t-1, t, t+1], giving 25 × 3 = 75 total dimensions.

## Citation

If you use this code, please cite:

```bibtex
@misc{nmt-qe-attention,
  author = {Alexander Gapchenko},
  title = {Bidirectional Attention-Based Quality Estimation for NMT},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/algapchenko/nmt-quality-estimation}
}
```

## License

MIT License

## Acknowledgments

- Training data from [Tatoeba](https://tatoeba.org/) and [OPUS](https://opus.nlpl.eu/)
- QE annotations generated using [Google Gemini](https://deepmind.google/technologies/gemini/)
