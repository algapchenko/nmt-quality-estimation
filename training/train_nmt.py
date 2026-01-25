"""
Train bidirectional Neural Machine Translation model.

This script trains a DualTransformerNMT model on parallel corpus data.
Supports both FR-EN and ZH-EN language pairs.

Usage:
    python train_nmt.py --lang fr-en --data data/fr_en/train.txt --epochs 20
    python train_nmt.py --lang zh-en --data data/zh_en/train.txt --epochs 15
"""

import os
import sys
import argparse
import random
import pickle
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import DualTransformerNMT
from config import FR_EN_CONFIG, ZH_EN_CONFIG


def get_config(lang_pair: str):
    """Get configuration for language pair."""
    configs = {
        'fr-en': FR_EN_CONFIG,
        'zh-en': ZH_EN_CONFIG,
    }
    if lang_pair not in configs:
        raise ValueError(f"Unknown language pair: {lang_pair}. Choose from: {list(configs.keys())}")
    return configs[lang_pair]


# ============= Tokenization =============

class WordTokenizer:
    """Simple word-level tokenizer."""

    def __init__(self, vocab_size: int = None, min_freq: int = 1):
        self.word2idx = {'<PAD>': 0, '<SOS>': 1, '<EOS>': 2, '<UNK>': 3}
        self.idx2word = {0: '<PAD>', 1: '<SOS>', 2: '<EOS>', 3: '<UNK>'}
        self.vocab_size = vocab_size
        self.min_freq = min_freq
        self.n_words = 4

    def build_vocab(self, sentences: list):
        """Build vocabulary from sentences."""
        word_counts = Counter()
        for sent in sentences:
            tokens = self._tokenize(sent)
            word_counts.update(tokens)

        # Filter by frequency and limit vocab size
        sorted_words = sorted(word_counts.items(), key=lambda x: -x[1])

        for word, count in sorted_words:
            if count < self.min_freq:
                continue
            if self.vocab_size and self.n_words >= self.vocab_size:
                break
            if word not in self.word2idx:
                self.word2idx[word] = self.n_words
                self.idx2word[self.n_words] = word
                self.n_words += 1

    def _tokenize(self, sentence: str) -> list:
        """Tokenize sentence into words."""
        # Handle punctuation
        for punct in ['.', ',', '!', '?', ':', ';', '"', "'", '(', ')', '-']:
            sentence = sentence.replace(punct, f' {punct} ')
        return [t.strip().lower() for t in sentence.split() if t.strip()]

    def encode(self, sentence: str) -> list:
        """Encode sentence to token IDs."""
        tokens = self._tokenize(sentence)
        return [self.word2idx.get(t, 3) for t in tokens]  # 3 = UNK

    def decode(self, ids: list) -> str:
        """Decode token IDs to sentence."""
        words = [self.idx2word.get(i, '<UNK>') for i in ids if i not in [0, 1, 2]]
        return ' '.join(words)

    def save(self, path: str):
        """Save tokenizer to file."""
        data = {
            'word2idx': self.word2idx,
            'idx2word': self.idx2word,
            'n_words': self.n_words
        }
        with open(path, 'wb') as f:
            pickle.dump(data, f)

    def load(self, path: str):
        """Load tokenizer from file."""
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.word2idx = data['word2idx']
        self.idx2word = data['idx2word']
        self.n_words = data.get('n_words', len(self.word2idx))


class SentencePieceTokenizer:
    """SentencePiece tokenizer for Chinese."""

    def __init__(self, model_path: str = None, vocab_size: int = 16000):
        self.vocab_size = vocab_size
        self.model_path = model_path
        self.sp = None

        if model_path and os.path.exists(model_path):
            self.load(model_path)

    def train(self, data_file: str, model_prefix: str):
        """Train SentencePiece model."""
        import sentencepiece as spm

        spm.SentencePieceTrainer.train(
            input=data_file,
            model_prefix=model_prefix,
            vocab_size=self.vocab_size,
            character_coverage=0.9995,
            model_type='unigram',
            pad_id=0,
            unk_id=3,
            bos_id=1,
            eos_id=2,
            pad_piece='<PAD>',
            unk_piece='<UNK>',
            bos_piece='<SOS>',
            eos_piece='<EOS>',
        )

        self.model_path = f"{model_prefix}.model"
        self.load(self.model_path)

    def load(self, path: str):
        """Load trained model."""
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(path)
        self.vocab_size = self.sp.get_piece_size()

    def encode(self, sentence: str) -> list:
        """Encode sentence to token IDs."""
        return self.sp.encode(sentence, out_type=int)

    def decode(self, ids: list) -> str:
        """Decode token IDs to sentence."""
        return self.sp.decode([i for i in ids if i not in [0, 1, 2]])


# ============= Data Loading =============

def load_parallel_data(filepath: str, max_length: int = 50, max_pairs: int = None):
    """
    Load parallel sentence pairs from file.

    Expected format: source_sentence\ttarget_sentence (tab-separated)

    Args:
        filepath: Path to parallel corpus file
        max_length: Maximum sentence length (in words/tokens)
        max_pairs: Maximum number of pairs to load

    Returns:
        List of (source, target) tuples
    """
    print(f"Loading data from {filepath}...")

    pairs = []
    skipped = 0

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if '\t' not in line:
                skipped += 1
                continue

            parts = line.split('\t')
            if len(parts) < 2:
                skipped += 1
                continue

            src, tgt = parts[0].strip(), parts[1].strip()

            # Filter by length
            if len(src.split()) > max_length - 2 or len(tgt.split()) > max_length - 2:
                skipped += 1
                continue

            if not src or not tgt:
                skipped += 1
                continue

            pairs.append((src, tgt))

            if max_pairs and len(pairs) >= max_pairs:
                break

    print(f"Loaded {len(pairs):,} pairs (skipped {skipped:,})")
    return pairs


def create_tensor(sentences: list, tokenizer, max_length: int, device: torch.device):
    """Create tensor from sentences."""
    tensor = torch.full((len(sentences), max_length), 0, dtype=torch.long, device=device)

    for i, sent in enumerate(sentences):
        ids = [1] + tokenizer.encode(sent)[:max_length-2] + [2]  # SOS ... EOS
        tensor[i, :len(ids)] = torch.tensor(ids)

    return tensor


# ============= Training =============

def compute_loss(logits: torch.Tensor, targets: torch.Tensor, pad_token: int = 0):
    """Compute cross-entropy loss with label smoothing."""
    # Flatten
    logits_flat = logits.reshape(-1, logits.size(-1))
    targets_flat = targets[:, 1:].reshape(-1)  # Shift targets

    # Mask padding
    mask = (targets_flat != pad_token)

    # Cross-entropy
    loss = nn.functional.cross_entropy(
        logits_flat[mask],
        targets_flat[mask],
        label_smoothing=0.1
    )

    return loss


def train_epoch(
    model: DualTransformerNMT,
    train_pairs: list,
    src_tokenizer,
    tgt_tokenizer,
    optimizer: optim.Optimizer,
    config: dict,
    device: torch.device
):
    """Train for one epoch."""
    model.train()
    random.shuffle(train_pairs)

    total_loss_fwd = 0
    total_loss_bwd = 0
    n_batches = 0

    batch_size = config['BATCH_SIZE']
    max_length = config['MAX_LENGTH']

    progress = tqdm(range(0, len(train_pairs), batch_size), desc="Training")

    for i in progress:
        batch = train_pairs[i:i+batch_size]
        src_sents = [p[0] for p in batch]
        tgt_sents = [p[1] for p in batch]

        # Create tensors
        src_tensor = create_tensor(src_sents, src_tokenizer, max_length, device)
        tgt_tensor = create_tensor(tgt_sents, tgt_tokenizer, max_length, device)

        # Forward pass both directions
        optimizer.zero_grad()

        fwd_logits, bwd_logits = model(src_tensor, tgt_tensor)

        loss_fwd = compute_loss(fwd_logits, tgt_tensor)
        loss_bwd = compute_loss(bwd_logits, src_tensor)
        loss = loss_fwd + loss_bwd

        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss_fwd += loss_fwd.item()
        total_loss_bwd += loss_bwd.item()
        n_batches += 1

        progress.set_postfix({
            'fwd': f'{loss_fwd.item():.3f}',
            'bwd': f'{loss_bwd.item():.3f}'
        })

    return total_loss_fwd / n_batches, total_loss_bwd / n_batches


def evaluate(
    model: DualTransformerNMT,
    val_pairs: list,
    src_tokenizer,
    tgt_tokenizer,
    config: dict,
    device: torch.device,
    n_samples: int = 500
):
    """Evaluate model on validation set."""
    model.eval()

    samples = val_pairs[:min(len(val_pairs), n_samples)]
    correct = 0
    total = 0

    with torch.no_grad():
        for src, tgt in samples:
            # Tokenize source
            src_ids = [1] + src_tokenizer.encode(src)[:config['MAX_LENGTH']-2] + [2]
            src_tensor = torch.tensor([src_ids], device=device)

            # Translate
            output_ids = model.translate_forward(
                src_tensor,
                sos_token=1,
                eos_token=2,
                max_length=config['MAX_LENGTH']
            )[0].tolist()

            # Simple word-level accuracy
            pred_words = set(tgt_tokenizer.decode(output_ids).lower().split())
            ref_words = set(tgt.lower().split())

            if ref_words:
                overlap = len(pred_words & ref_words)
                correct += overlap
                total += len(ref_words)

    return correct / total if total > 0 else 0


def main():
    parser = argparse.ArgumentParser(description='Train NMT model')
    parser.add_argument('--lang', type=str, required=True, help='Language pair (fr-en or zh-en)')
    parser.add_argument('--data', type=str, required=True, help='Path to training data')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--output', type=str, default=None, help='Output model path')
    parser.add_argument('--max-pairs', type=int, default=None, help='Max training pairs')
    args = parser.parse_args()

    # Load config
    config = get_config(args.lang)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Override epochs if specified
    epochs = args.epochs or config['NMT_EPOCHS']

    # Load data
    pairs = load_parallel_data(
        args.data,
        max_length=config['MAX_LENGTH'],
        max_pairs=args.max_pairs
    )

    # Split train/val
    split_idx = int(0.9 * len(pairs))
    train_pairs = pairs[:split_idx]
    val_pairs = pairs[split_idx:]
    print(f"Train: {len(train_pairs):,}, Val: {len(val_pairs):,}")

    # Initialize tokenizers
    src_sents = [p[0] for p in pairs]
    tgt_sents = [p[1] for p in pairs]

    if args.lang == 'zh-en':
        # SentencePiece for Chinese
        src_tokenizer = SentencePieceTokenizer(vocab_size=config['ZH_SP_VOCAB_SIZE'])

        # Train or load
        sp_model = config['ZH_SP_MODEL']
        if not os.path.exists(sp_model):
            print("Training SentencePiece for Chinese...")
            temp_file = 'temp_zh_sentences.txt'
            with open(temp_file, 'w', encoding='utf-8') as f:
                f.write('\n'.join(src_sents))
            src_tokenizer.train(temp_file, sp_model.replace('.model', ''))
            os.remove(temp_file)
        else:
            src_tokenizer.load(sp_model)

        tgt_tokenizer = WordTokenizer(min_freq=config['EN_MIN_FREQ'])
        vocab_path = config['EN_VOCAB_PATH']
        if os.path.exists(vocab_path):
            tgt_tokenizer.load(vocab_path)
        else:
            tgt_tokenizer.build_vocab(tgt_sents)
            os.makedirs(os.path.dirname(vocab_path), exist_ok=True)
            tgt_tokenizer.save(vocab_path)

        src_vocab_size = src_tokenizer.vocab_size
        tgt_vocab_size = tgt_tokenizer.n_words

    else:  # fr-en
        src_tokenizer = WordTokenizer()
        tgt_tokenizer = WordTokenizer()

        vocab_path = config['VOCAB_PATH']
        if os.path.exists(vocab_path):
            with open(vocab_path, 'rb') as f:
                vocab_data = pickle.load(f)
            src_tokenizer.word2idx = vocab_data['src_word2idx']
            src_tokenizer.idx2word = vocab_data['src_index2word']
            src_tokenizer.n_words = vocab_data['src_n_words']
            tgt_tokenizer.word2idx = vocab_data['tgt_word2idx']
            tgt_tokenizer.idx2word = vocab_data['tgt_index2word']
            tgt_tokenizer.n_words = vocab_data['tgt_n_words']
        else:
            src_tokenizer.build_vocab(src_sents)
            tgt_tokenizer.build_vocab(tgt_sents)

            os.makedirs(os.path.dirname(vocab_path), exist_ok=True)
            vocab_data = {
                'src_word2idx': src_tokenizer.word2idx,
                'src_index2word': src_tokenizer.idx2word,
                'src_n_words': src_tokenizer.n_words,
                'tgt_word2idx': tgt_tokenizer.word2idx,
                'tgt_index2word': tgt_tokenizer.idx2word,
                'tgt_n_words': tgt_tokenizer.n_words,
            }
            with open(vocab_path, 'wb') as f:
                pickle.dump(vocab_data, f)

        src_vocab_size = src_tokenizer.n_words
        tgt_vocab_size = tgt_tokenizer.n_words

    print(f"Vocab sizes: src={src_vocab_size:,}, tgt={tgt_vocab_size:,}")

    # Initialize model
    model = DualTransformerNMT(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=config['D_MODEL'],
        n_heads=config['N_HEADS'],
        n_layers=config['N_LAYERS'],
        d_ff=config['D_FF'],
        max_length=config['MAX_LENGTH'],
        dropout=config['DROPOUT'],
        pad_token=config['PAD_TOKEN']
    ).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=config['LEARNING_RATE'], weight_decay=0.01)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    # Training loop
    best_acc = 0
    output_path = args.output or config['NMT_MODEL_PATH']
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    print(f"\nTraining for {epochs} epochs...")
    for epoch in range(epochs):
        loss_fwd, loss_bwd = train_epoch(
            model, train_pairs, src_tokenizer, tgt_tokenizer,
            optimizer, config, device
        )

        acc = evaluate(model, val_pairs, src_tokenizer, tgt_tokenizer, config, device)

        print(f"Epoch {epoch+1}/{epochs}: Loss FWD={loss_fwd:.4f}, BWD={loss_bwd:.4f}, Acc={acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), output_path)
            print(f"  Saved best model (acc={acc:.4f})")

        scheduler.step()

    print(f"\nTraining complete! Best accuracy: {best_acc:.4f}")
    print(f"Model saved to: {output_path}")


if __name__ == '__main__':
    main()
