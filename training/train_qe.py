"""
Train Quality Estimation classifier.

This script trains the QE head on top of a pretrained bidirectional
translation model. It extracts attention features and optionally
entropy features, then trains a classifier to predict OK/BAD.

Usage:
    python train_qe.py --lang fr-en --annotations data/fr_en/annotations.json
    python train_qe.py --lang zh-en --annotations data/zh_en/annotations.json --use-entropy
"""

import os
import sys
import json
import argparse
import pickle

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import DualTransformerNMT
from models.qe_classifier import QEClassifier
from features.attention import AttentionFeatureExtractor
from features.entropy import compute_output_entropy
from config import FR_EN_CONFIG, ZH_EN_CONFIG


def get_config(lang_pair: str):
    """Get configuration for language pair."""
    configs = {
        'fr-en': FR_EN_CONFIG,
        'zh-en': ZH_EN_CONFIG,
    }
    if lang_pair not in configs:
        raise ValueError(f"Unknown language pair: {lang_pair}")
    return configs[lang_pair]


def load_annotations(filepath: str):
    """Load QE annotations."""
    print(f"Loading annotations from {filepath}...")
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # Filter valid samples
    valid = []
    for item in data:
        tags = item.get('token_tags') or item.get('word_tags')
        mt_tokens = item.get('mt_tokens')
        if mt_tokens and tags and len(mt_tokens) == len(tags):
            item['tags'] = tags
            valid.append(item)

    ok_count = sum(1 for item in valid for tag in item['tags'] if tag == 'OK')
    bad_count = sum(1 for item in valid for tag in item['tags'] if tag == 'BAD')
    print(f"Loaded {len(valid)} samples (OK: {ok_count:,}, BAD: {bad_count:,})")

    return valid


def load_tokenizers(config: dict, lang_pair: str):
    """Load tokenizers for language pair."""
    if lang_pair == 'zh-en':
        from training.train_nmt import SentencePieceTokenizer, WordTokenizer

        src_tokenizer = SentencePieceTokenizer()
        src_tokenizer.load(config['ZH_SP_MODEL'])

        tgt_tokenizer = WordTokenizer()
        tgt_tokenizer.load(config['EN_VOCAB_PATH'])

        return src_tokenizer, tgt_tokenizer, src_tokenizer.vocab_size, tgt_tokenizer.n_words

    else:  # fr-en
        from training.train_nmt import WordTokenizer

        with open(config['VOCAB_PATH'], 'rb') as f:
            vocab_data = pickle.load(f)

        src_word2idx = vocab_data.get('src_word2idx') or vocab_data.get('src_word2index')
        tgt_word2idx = vocab_data.get('tgt_word2idx') or vocab_data.get('tgt_word2index')
        if src_word2idx is None or tgt_word2idx is None:
            raise KeyError("Unsupported FR-EN vocab format: missing src/tgt word2idx keys")

        src_tokenizer = WordTokenizer()
        src_tokenizer.word2idx = src_word2idx
        src_tokenizer.idx2word = vocab_data['src_index2word']
        src_tokenizer.n_words = vocab_data['src_n_words']

        tgt_tokenizer = WordTokenizer()
        tgt_tokenizer.word2idx = tgt_word2idx
        tgt_tokenizer.idx2word = vocab_data['tgt_index2word']
        tgt_tokenizer.n_words = vocab_data['tgt_n_words']

        return src_tokenizer, tgt_tokenizer, src_tokenizer.n_words, tgt_tokenizer.n_words


def create_tensor(tokens: list, tokenizer, max_length: int, device: torch.device, is_src: bool = True):
    """Create tensor from tokens."""
    tensor = torch.full((1, max_length), 0, dtype=torch.long, device=device)

    if is_src:
        # Source: encode from text
        ids = [1] + tokenizer.encode(tokens if isinstance(tokens, str) else ' '.join(tokens))[:max_length-2] + [2]
    else:
        # Target: encode from token list
        if hasattr(tokenizer, 'encode'):
            text = ' '.join(tokens) if isinstance(tokens, list) else tokens
            ids = [1] + tokenizer.encode(text)[:max_length-2] + [2]
        else:
            ids = [1] + [tokenizer.word2idx.get(t.lower(), 3) for t in tokens][:max_length-2] + [2]

    tensor[0, :len(ids)] = torch.tensor(ids)
    return tensor


def extract_features(
    dual_model: DualTransformerNMT,
    data: list,
    src_tokenizer,
    tgt_tokenizer,
    config: dict,
    device: torch.device,
    use_entropy: bool = True
):
    """Extract features and labels from data."""
    dual_model.eval()

    attention_extractor = AttentionFeatureExtractor(
        pad_token=config['PAD_TOKEN'],
        sos_token=config['SOS_TOKEN'],
        eos_token=config['EOS_TOKEN'],
        window_size=config.get('WINDOW_SIZE', 1)
    )

    all_features = []
    all_labels = []

    print("Extracting features...")
    with torch.no_grad():
        for idx, item in enumerate(tqdm(data)):
            if idx % 1000 == 0 and idx > 0:
                print(f"  Processed {idx}/{len(data)}...")

            source = item['source']
            mt_tokens = item['mt_tokens']
            tags = item['tags']

            if len(mt_tokens) > config['MAX_LENGTH'] - 2:
                continue

            # Create tensors
            src_tensor = create_tensor(source, src_tokenizer, config['MAX_LENGTH'], device, is_src=True)
            tgt_tensor = create_tensor(mt_tokens, tgt_tokenizer, config['MAX_LENGTH'], device, is_src=False)

            # Get cross-attention
            fwd_attn, bwd_attn = dual_model.get_cross_attention(src_tensor, tgt_tensor)

            # Extract attention features
            attn_features = attention_extractor.extract(
                fwd_attn, bwd_attn, src_tensor, tgt_tensor
            )[0]  # [tgt_len, 75]

            # Extract entropy if requested
            if use_entropy:
                entropy = compute_output_entropy(
                    dual_model.zh2en, src_tensor, tgt_tensor
                )[0]  # [tgt_len]

                # Combine features
                features = torch.cat([
                    attn_features,
                    entropy.unsqueeze(-1)
                ], dim=-1)  # [tgt_len, 76]
            else:
                features = attn_features  # [tgt_len, 75]

            # Collect features for content tokens
            for t_idx, tag in enumerate(tags):
                pos = t_idx + 1  # +1 for SOS
                if pos < features.size(0):
                    all_features.append(features[pos].cpu().numpy())
                    all_labels.append(1 if tag == 'BAD' else 0)

    X = np.array(all_features)
    y = np.array(all_labels)

    print(f"Extracted {len(y)} samples (features: {X.shape[1]})")
    print(f"  BAD: {y.sum():,} ({y.mean()*100:.1f}%)")
    print(f"  OK: {len(y) - y.sum():,} ({(1-y.mean())*100:.1f}%)")

    return X, y


def train_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: dict,
    device: torch.device
):
    """Train QE classifier."""
    input_dim = X_train.shape[1]

    # Class weights for imbalanced data
    n_bad = y_train.sum()
    n_ok = len(y_train) - n_bad
    pos_weight = torch.tensor([n_ok / n_bad]).to(device)

    # Initialize classifier
    classifier = QEClassifier(
        input_dim=input_dim,
        hidden_dim=128,
        dropout=0.2
    ).to(device)

    optimizer = optim.Adam(classifier.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Create data loader
    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).to(device)
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    # Training
    epochs = config.get('QE_EPOCHS', 15)
    best_auc = 0
    best_state = None

    print(f"\nTraining classifier for {epochs} epochs...")
    for epoch in range(epochs):
        classifier.train()
        total_loss = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = classifier(batch_x.unsqueeze(1)).squeeze(1)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        # Evaluate
        classifier.eval()
        with torch.no_grad():
            X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
            val_logits = classifier(X_val_t.unsqueeze(1)).squeeze(1)
            val_probs = torch.sigmoid(val_logits).cpu().numpy()

        auc = roc_auc_score(y_val, val_probs)

        if auc > best_auc:
            best_auc = auc
            best_state = classifier.state_dict().copy()

        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1}/{epochs}: Loss={total_loss/len(train_loader):.4f}, AUC={auc:.4f}")

    classifier.load_state_dict(best_state)
    return classifier, best_auc


def evaluate_classifier(classifier, X_test, y_test, device):
    """Evaluate trained classifier."""
    classifier.eval()

    with torch.no_grad():
        X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        logits = classifier(X_test_t.unsqueeze(1)).squeeze(1)
        probs = torch.sigmoid(logits).cpu().numpy()

    # Find optimal threshold
    precision, recall, thresholds = precision_recall_curve(y_test, probs)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-9)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

    # Metrics
    preds = (probs > best_threshold).astype(int)
    auc = roc_auc_score(y_test, probs)
    f1 = f1_scores[best_idx]

    tp = ((preds == 1) & (y_test == 1)).sum()
    fp = ((preds == 1) & (y_test == 0)).sum()
    fn = ((preds == 0) & (y_test == 1)).sum()

    precision_val = tp / (tp + fp + 1e-9)
    recall_val = tp / (tp + fn + 1e-9)

    return {
        'roc_auc': auc,
        'f1': f1,
        'precision': precision_val,
        'recall': recall_val,
        'threshold': best_threshold
    }


def main():
    parser = argparse.ArgumentParser(description='Train QE classifier')
    parser.add_argument('--lang', type=str, required=True, help='Language pair (fr-en or zh-en)')
    parser.add_argument('--annotations', type=str, required=True, help='Path to annotations JSON')
    parser.add_argument('--nmt-model', type=str, default=None, help='Path to NMT model')
    parser.add_argument('--output', type=str, default=None, help='Output QE model path')
    parser.add_argument('--use-entropy', action='store_true', help='Include entropy features')
    parser.add_argument('--test-split', type=float, default=0.2, help='Test split ratio')
    args = parser.parse_args()

    # Load config
    config = get_config(args.lang)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load tokenizers
    src_tokenizer, tgt_tokenizer, src_vocab, tgt_vocab = load_tokenizers(config, args.lang)
    print(f"Vocab: src={src_vocab:,}, tgt={tgt_vocab:,}")

    # Load annotations
    data = load_annotations(args.annotations)

    # Split data
    split_idx = int((1 - args.test_split) * len(data))
    train_data = data[:split_idx]
    test_data = data[split_idx:]
    print(f"Train: {len(train_data)}, Test: {len(test_data)}")

    # Load NMT model
    nmt_path = args.nmt_model or config['NMT_MODEL_PATH']
    print(f"\nLoading NMT model from {nmt_path}...")

    dual_model = DualTransformerNMT(
        src_vocab_size=src_vocab,
        tgt_vocab_size=tgt_vocab,
        d_model=config['D_MODEL'],
        n_heads=config['N_HEADS'],
        n_layers=config['N_LAYERS'],
        d_ff=config['D_FF'],
        max_length=config['MAX_LENGTH'],
        dropout=config['DROPOUT'],
        pad_token=config['PAD_TOKEN']
    ).to(device)

    state_dict = torch.load(nmt_path, map_location=device)
    # Filter out QE-specific weights if present
    state_dict = {k: v for k, v in state_dict.items()
                  if not k.startswith('classifier')
                  and not k.startswith('qe_classifier')
                  and not k.startswith('uncertainty')}
    dual_model.load_state_dict(state_dict, strict=False)
    dual_model.freeze_translation_models()
    print("NMT model loaded!")

    # Extract features
    print("\nExtracting training features...")
    X_train, y_train = extract_features(
        dual_model, train_data, src_tokenizer, tgt_tokenizer,
        config, device, use_entropy=args.use_entropy
    )

    print("\nExtracting test features...")
    X_test, y_test = extract_features(
        dual_model, test_data, src_tokenizer, tgt_tokenizer,
        config, device, use_entropy=args.use_entropy
    )

    # Train classifier
    classifier, val_auc = train_classifier(
        X_train, y_train, X_test, y_test, config, device
    )

    # Evaluate
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)

    metrics = evaluate_classifier(classifier, X_test, y_test, device)

    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"F1:        {metrics['f1']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"Threshold: {metrics['threshold']:.4f}")

    # Save model
    output_path = args.output or config['QE_MODEL_PATH']
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save combined model (NMT + QE classifier)
    save_dict = dual_model.state_dict()
    # Save under both prefixes for compatibility with older and newer loaders.
    save_dict.update({f'qe_classifier.{k}': v for k, v in classifier.state_dict().items()})
    save_dict.update({f'classifier.{k}': v for k, v in classifier.state_dict().items()})
    torch.save(save_dict, output_path)

    print(f"\nModel saved to: {output_path}")
    print("="*60)


if __name__ == '__main__':
    main()
