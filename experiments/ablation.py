"""
QE ablation with a strict train/val/test protocol.

This script uses a reproducible evaluation protocol:
1) selecting the best epoch on validation only,
2) selecting threshold on validation only,
3) reporting final metrics on held-out test only.

Usage:
  python experiments/ablation.py --lang fr-en --annotations data_download/fr_en/qe_annotations.json
  python experiments/ablation.py --lang zh-en --annotations data_download/zh_en/qe_annotations.json
"""

import os
import sys
import json
import argparse
import random
import pickle
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    balanced_accuracy_score,
    matthews_corrcoef,
    precision_recall_curve,
)

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from models import DualTransformerNMT
from models.qe_classifier import QEClassifier
from config import FR_EN_CONFIG, ZH_EN_CONFIG
from training.train_qe import load_annotations, extract_features
from training.train_nmt import WordTokenizer, SentencePieceTokenizer


def remap_checkpoint_keys(state_dict: dict):
    """Map legacy checkpoint naming to current module naming."""
    mapped = {}
    for k, v in state_dict.items():
        nk = k
        nk = nk.replace("forward_model.", "zh2en.")
        nk = nk.replace("backward_model.", "en2zh.")
        mapped[nk] = v
    return mapped


def get_config(lang_pair: str):
    configs = {
        "fr-en": FR_EN_CONFIG,
        "zh-en": ZH_EN_CONFIG,
    }
    if lang_pair not in configs:
        raise ValueError(f"Unknown language pair: {lang_pair}")
    return configs[lang_pair]


def load_tokenizers_robust(config: dict, lang_pair: str):
    """Load tokenizers for both old and new vocab key naming."""
    if lang_pair == "zh-en":
        src_tokenizer = SentencePieceTokenizer()
        src_tokenizer.load(config["ZH_SP_MODEL"])

        tgt_tokenizer = WordTokenizer()
        tgt_tokenizer.load(config["EN_VOCAB_PATH"])

        src_vocab = src_tokenizer.vocab_size
        tgt_vocab = tgt_tokenizer.n_words
        return src_tokenizer, tgt_tokenizer, src_vocab, tgt_vocab

    vocab_path = config["VOCAB_PATH"]
    with open(vocab_path, "rb") as f:
        vocab_data = pickle.load(f)

    src_tokenizer = WordTokenizer()
    src_tokenizer.word2idx = vocab_data.get("src_word2idx") or vocab_data.get("src_word2index")
    src_tokenizer.idx2word = vocab_data.get("src_index2word")
    src_tokenizer.n_words = vocab_data.get("src_n_words", len(src_tokenizer.word2idx or {}))

    tgt_tokenizer = WordTokenizer()
    tgt_tokenizer.word2idx = vocab_data.get("tgt_word2idx") or vocab_data.get("tgt_word2index")
    tgt_tokenizer.idx2word = vocab_data.get("tgt_index2word")
    tgt_tokenizer.n_words = vocab_data.get("tgt_n_words", len(tgt_tokenizer.word2idx or {}))

    if src_tokenizer.word2idx is None or tgt_tokenizer.word2idx is None:
        raise ValueError("Unsupported FR-EN vocab format in vocab.pkl")

    return src_tokenizer, tgt_tokenizer, src_tokenizer.n_words, tgt_tokenizer.n_words


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_sentences(data: list, train_ratio: float, val_ratio: float, seed: int):
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("Invalid split ratios. Need train>0, val>0, and train+val<1.")

    n = len(data)
    indices = np.arange(n)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    train_data = [data[i] for i in train_idx]
    val_data = [data[i] for i in val_idx]
    test_data = [data[i] for i in test_idx]

    return train_data, val_data, test_data


def train_classifier_val(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    hidden_dim: int,
    dropout: float,
    device: torch.device,
):
    input_dim = X_train.shape[1]

    n_bad = max(int(y_train.sum()), 1)
    n_ok = max(int(len(y_train) - y_train.sum()), 1)
    pos_weight = torch.tensor([n_ok / n_bad], device=device, dtype=torch.float32)

    model = QEClassifier(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32, device=device)
    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size,
        shuffle=True,
    )

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)

    best_auc = -1.0
    best_state = None
    history = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x.unsqueeze(1)).squeeze(1)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t.unsqueeze(1)).squeeze(1)
            val_probs = torch.sigmoid(val_logits).cpu().numpy()

        val_auc = roc_auc_score(y_val, val_probs)
        avg_loss = epoch_loss / max(len(train_loader), 1)
        history.append({"epoch": epoch + 1, "loss": float(avg_loss), "val_roc_auc": float(val_auc)})

        if val_auc > best_auc:
            best_auc = float(val_auc)
            best_state = deepcopy(model.state_dict())

    if best_state is None:
        raise RuntimeError("Training failed: no best state captured.")

    model.load_state_dict(best_state)
    return model, best_auc, history


def pick_threshold_on_val(y_val: np.ndarray, val_probs: np.ndarray):
    precision, recall, thresholds = precision_recall_curve(y_val, val_probs)

    if thresholds.size == 0:
        return 0.5

    f1_vals = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-9)
    best_idx = int(np.argmax(f1_vals))
    return float(thresholds[best_idx])


def evaluate_fixed_threshold(y_true: np.ndarray, probs: np.ndarray, threshold: float):
    preds = (probs >= threshold).astype(int)

    roc_auc = roc_auc_score(y_true, probs)
    pr_auc = average_precision_score(y_true, probs)

    f1_bad = f1_score(y_true, preds, zero_division=0)
    precision_bad = precision_score(y_true, preds, zero_division=0)
    recall_bad = recall_score(y_true, preds, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp + 1e-9)
    bal_acc = balanced_accuracy_score(y_true, preds)
    mcc = matthews_corrcoef(y_true, preds)

    return {
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "f1_bad": float(f1_bad),
        "precision_bad": float(precision_bad),
        "recall_bad": float(recall_bad),
        "specificity_ok": float(specificity),
        "balanced_accuracy": float(bal_acc),
        "mcc": float(mcc),
        "threshold": float(threshold),
        "support": {
            "n_tokens": int(len(y_true)),
            "n_bad": int(y_true.sum()),
            "n_ok": int(len(y_true) - y_true.sum()),
        },
    }


def get_probs(model, X: np.ndarray, device: torch.device):
    model.eval()
    with torch.no_grad():
        x_t = torch.tensor(X, dtype=torch.float32, device=device)
        logits = model(x_t.unsqueeze(1)).squeeze(1)
        probs = torch.sigmoid(logits).cpu().numpy()
    return probs


def run_ablation(args):
    set_seed(args.seed)

    config = get_config(args.lang)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    src_tok, tgt_tok, src_vocab, tgt_vocab = load_tokenizers_robust(config, args.lang)
    print(f"Vocab: src={src_vocab:,}, tgt={tgt_vocab:,}")

    data = load_annotations(args.annotations)
    train_data, val_data, test_data = split_sentences(
        data,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    print(
        f"Sentence split -> train={len(train_data):,}, val={len(val_data):,}, test={len(test_data):,}"
    )

    nmt_path = args.nmt_model or config["NMT_MODEL_PATH"]
    if not os.path.exists(nmt_path):
        raise FileNotFoundError(f"NMT model not found: {nmt_path}")

    dual_model = DualTransformerNMT(
        src_vocab_size=src_vocab,
        tgt_vocab_size=tgt_vocab,
        d_model=config["D_MODEL"],
        n_heads=config["N_HEADS"],
        n_layers=config["N_LAYERS"],
        d_ff=config["D_FF"],
        max_length=config["MAX_LENGTH"],
        dropout=config["DROPOUT"],
        pad_token=config["PAD_TOKEN"],
    ).to(device)

    state_dict = remap_checkpoint_keys(torch.load(nmt_path, map_location=device))
    state_dict = {
        k: v
        for k, v in state_dict.items()
        if not k.startswith("classifier")
        and not k.startswith("uncertainty")
        and not k.startswith("qe_classifier")
    }
    dual_model.load_state_dict(state_dict, strict=False)
    dual_model.freeze_translation_models()
    dual_model.eval()

    print("Extracting TRAIN features (attention+entropy once)...")
    X_train_all, y_train = extract_features(
        dual_model, train_data, src_tok, tgt_tok, config, device, use_entropy=True
    )

    print("Extracting VAL features (attention+entropy once)...")
    X_val_all, y_val = extract_features(
        dual_model, val_data, src_tok, tgt_tok, config, device, use_entropy=True
    )

    print("Extracting TEST features (attention+entropy once)...")
    X_test_all, y_test = extract_features(
        dual_model, test_data, src_tok, tgt_tok, config, device, use_entropy=True
    )

    X_train_attn = X_train_all[:, :-1]
    X_val_attn = X_val_all[:, :-1]
    X_test_attn = X_test_all[:, :-1]

    X_train_ent = X_train_all[:, -1:]
    X_val_ent = X_val_all[:, -1:]
    X_test_ent = X_test_all[:, -1:]

    variants = {
        "attention_only": (X_train_attn, X_val_attn, X_test_attn),
        "entropy_only": (X_train_ent, X_val_ent, X_test_ent),
        "combined": (X_train_all, X_val_all, X_test_all),
    }

    results = {
        "lang": args.lang,
        "protocol": {
            "split": {
                "train_ratio": args.train_ratio,
                "val_ratio": args.val_ratio,
                "test_ratio": 1.0 - args.train_ratio - args.val_ratio,
            },
            "selection": "best_epoch_on_val_roc_auc",
            "threshold": "selected_on_val_f1_bad",
            "seed": args.seed,
        },
        "sizes": {
            "train_sentences": len(train_data),
            "val_sentences": len(val_data),
            "test_sentences": len(test_data),
        },
        "variants": {},
    }

    for name, (X_tr, X_va, X_te) in variants.items():
        print(f"\nTraining variant: {name}")
        model, best_val_auc, history = train_classifier_val(
            X_train=X_tr,
            y_train=y_train,
            X_val=X_va,
            y_val=y_val,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            device=device,
        )

        val_probs = get_probs(model, X_va, device)
        threshold = pick_threshold_on_val(y_val, val_probs)

        test_probs = get_probs(model, X_te, device)
        test_metrics = evaluate_fixed_threshold(y_test, test_probs, threshold)

        results["variants"][name] = {
            "best_val_roc_auc": float(best_val_auc),
            "threshold_from_val": float(threshold),
            "test_metrics": test_metrics,
            "history": history,
        }

        print(
            f"  test ROC-AUC={test_metrics['roc_auc']:.4f} | "
            f"PR-AUC={test_metrics['pr_auc']:.4f} | "
            f"F1_BAD={test_metrics['f1_bad']:.4f}"
        )

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nSaved results: {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QE ablation (train/val/test protocol)")
    parser.add_argument("--lang", type=str, required=True, choices=["fr-en", "zh-en"])
    parser.add_argument("--annotations", type=str, required=True)
    parser.add_argument("--nmt-model", type=str, default=None)
    parser.add_argument("--output", type=str, required=True)

    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)

    args = parser.parse_args()
    run_ablation(args)