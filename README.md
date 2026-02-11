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

### Evaluation Setup

- Sentence-level split: 70% train / 15% validation / 15% test
- Best epoch selected by validation ROC-AUC
- Classification threshold selected by validation F1(BAD)
- Final numbers reported on held-out test only

### Held-Out Test Metrics

| Features | ZH-EN ROC-AUC | ZH-EN PR-AUC | ZH-EN F1(BAD) | FR-EN ROC-AUC | FR-EN PR-AUC | FR-EN F1(BAD) |
|----------|---------------|--------------|---------------|---------------|--------------|---------------|
| Entropy-only (1) | 0.6627 | 0.3799 | 0.4408 | 0.7974 | 0.4560 | 0.4699 |
| Attention-only (75) | 0.7305 | 0.4864 | 0.4884 | 0.7962 | 0.4408 | 0.4574 |
| Attention + Entropy (76) | **0.7495** | **0.5058** | **0.5052** | **0.8495** | **0.5462** | **0.5302** |

### Reproducible Ablation

```bash
# FR-EN
python experiments/ablation.py \
  --lang fr-en \
  --annotations data_download/fr_en/qe_annotations.json \
  --nmt-model checkpoints/fr_en/qe_model_attn75.pth \
  --output experiments/ablation_results_fr_en.json \
  --seed 42

# ZH-EN
python experiments/ablation.py \
  --lang zh-en \
  --annotations data_download/zh_en/qe_annotations.json \
  --nmt-model checkpoints/zh_en/qe_model_attn75.pth \
  --output experiments/ablation_results_zh_en.json \
  --seed 42
```

### Key Findings

1. Combined features are strongest on both language pairs
2. Attention features remain especially valuable for ZH-EN
3. Entropy and attention provide complementary signals on FR-EN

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
