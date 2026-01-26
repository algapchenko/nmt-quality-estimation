# Detecting Translation Hallucinations with Bidirectional Attention

*Output uncertainty tells you the model is confused. Attention patterns may tell you why.*

Neural machine translation still produces hallucinations — especially for low-resource language pairs. The ideal translator should not only translate, but also indicate where it's uncertain at the token level.

**The key insight:** By comparing cross-attention patterns from forward (src→tgt) and backward (tgt→src) translation directions, we can detect hallucinations without sampling overhead while getting interpretable, token-level signals.

**Key advantage:** If you already have bidirectional translators (common in back-translation pipelines), no backbone retraining is required. The translation models remain frozen — only a lightweight classifier head needs training on extracted attention features.

## Quick Start

```bash
git clone https://github.com/algapchenko/nmt-quality-estimation
cd nmt-quality-estimation
pip install -r requirements.txt

# Run interactive demo (downloads models automatically)
python inference/demo.py --lang zh-en --interactive
```

```python
from inference.demo import QEDemo

# Initialize (downloads models from HuggingFace automatically)
demo = QEDemo(lang_pair='zh-en')

# Translate with quality estimation
result = demo.translate_with_qe("她喜欢吃苹果")

print(result['translation'])  # "she likes eating apples"
print(result['tokens'])       # ['she', 'likes', 'eating', 'apples']
print(result['probs'])        # (P(BAD) per token)
print(result['tags'])         # ['OK', 'OK', 'OK', 'OK']
```

## How Correct and Wrong Look Like

### Correct Translation

> Elle aime manger des pommes → She likes to eat apples

![Bidirectional attention for correct translation](docs/heatmap_fren_correct_bidirectional.png)
*Correct translation. The diagonal pattern in Reciprocal Attention (bottom-right) shows clear alignment — "She"↔"Elle", "likes"↔"aime", "apples"↔"pommes". This is what grounded translation looks like.*

### Hallucination Example

> La femme dont je t'ai parlé travaille à cette université
> (The woman I told you about works at this university)

The model generated:
> The woman whose **wife** I told you about that university

Where did "wife" come from? The French "femme" means "woman" — but the model hallucinated "wife".

![Bidirectional attention showing phantom hallucination](docs/heatmap_fren_18_bidirectional.png)
*Phantom "wife" hallucination. The diagonal breaks — "wife" has no corresponding source token. The Attention Difference map (bottom-left) shows high divergence. The Reciprocal map (bottom-right) confirms it: strong green for "woman" and "told", near-zero for "wife".*

### Semantic Inversion (Chinese→English)

> 这家公司的产品质量越来越**差**客户都很**不满意**
> (Product quality is getting **worse**, customers are **dissatisfied**)

The model generated:
> The quality of products is increasingly **satisfied** with the customer.

The word "不满意" means "dissatisfied" — but the model produced the **exact opposite**.

![Bidirectional attention for semantic inversion](docs/heatmap_zhen_satisfied_inversion.png)
*The "satisfied" semantic inversion. The Reciprocal Attention weakens significantly in the second half — exactly where the semantic error occurs.*

## Features (75 dimensions)

| Category | Dims | Description |
|----------|------|-------------|
| **Alignment** | 12 | Top-3 forward attention + backward scores for aligned sources |
| **Reciprocity** | 2 | Self-cycle consistency + hard reciprocity indicator |
| **Sink** | 11 | Attention to special tokens (SOS/EOS/PAD), entropy, concentration |

Features computed for context window [t-1, t, t+1]: 25 × 3 = **75 dimensions**

## Results

### ZH-EN (Chinese → English)

| Model | Features | ROC-AUC | F1 (BAD) | Precision | Recall |
|-------|----------|---------|----------|-----------|--------|
| Entropy-only | 1 | 0.716 | 0.493 | 0.415 | 0.607 |
| **Attention-only** | 75 | **0.772** | **0.543** | 0.456 | 0.671 |
| Attention + Entropy | 76 | **0.805** | **0.575** | 0.502 | 0.673 |

### FR-EN (French → English)

| Model | Features | ROC-AUC | F1 (BAD) | Precision | Recall |
|-------|----------|---------|----------|-----------|--------|
| Attention-only | 75 | 0.803 | 0.462 | 0.391 | 0.563 |
| **Entropy-only** | 1 | **0.811** | **0.481** | 0.405 | 0.592 |
| Attention + Entropy | 76 | **0.862** | **0.541** | 0.498 | 0.593 |

### Key Findings

1. **Language pair matters**: ZH-EN benefits more from attention (+7.8% AUC), FR-EN slightly favors entropy
2. **Complementary signals**: Combined features improve both pairs (+4-7% over best single type)
3. **Interpretation**: Attention captures alignment errors (word order), entropy captures uncertainty (rare words)

## Project Structure

```
nmt-quality-estimation/
├── config/               # Language pair configurations
├── models/
│   ├── transformer.py    # Transformer architecture
│   ├── dual_transformer.py  # Bidirectional model
│   └── qe_classifier.py  # QE classification head
├── features/
│   └── attention.py      # Attention feature extraction (75 dims)
├── training/
│   ├── train_nmt.py      # NMT training
│   ├── annotate_qe.py    # QE annotation with Gemini
│   └── train_qe.py       # QE classifier training
└── inference/
    └── demo.py           # Interactive demo
```

## Resources

- **GitHub**: [github.com/algapchenko/nmt-quality-estimation](https://github.com/algapchenko/nmt-quality-estimation)
- **Models**: [huggingface.co/alex-gapch/nmt-qe-models](https://huggingface.co/alex-gapch/nmt-qe-models)

## Citation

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
