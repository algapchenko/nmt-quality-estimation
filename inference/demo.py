"""
Interactive Quality Estimation Demo.

This script demonstrates the QE system with:
- Bidirectional translation
- Token-level quality prediction
- Highlighted output showing potential errors

Usage:
    python demo.py --lang zh-en
    python demo.py --lang fr-en --interactive
"""

import os
import sys
import argparse
import pickle
import io

# Fix Windows console encoding for non-ASCII characters
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import torch

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import DualTransformerNMT
from models.qe_classifier import QEClassifier
from features.attention import AttentionFeatureExtractor
from config import FR_EN_CONFIG, ZH_EN_CONFIG, PROJECT_ROOT


# HuggingFace model repository
HF_REPO = "alex-gapch/nmt-qe-models"

# Files to download for each language pair
HF_FILES = {
    'zh-en': {
        'data/zh_en/sp_zh.model': 'zh_en/sp_zh.model',
        'data/zh_en/en_vocab.pkl': 'zh_en/en_vocab.pkl',
        'checkpoints/zh_en/qe_model_attn75.pth': 'zh_en/qe_model_attn75.pth',
    },
    'fr-en': {
        'data/fr_en/vocab.pkl': 'fr_en/vocab.pkl',
        'checkpoints/fr_en/qe_model_attn75.pth': 'fr_en/qe_model_attn75.pth',
    }
}


def download_models(lang_pair: str):
    """Download models from HuggingFace if not present locally."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("Installing huggingface_hub...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub", "-q"])
        from huggingface_hub import hf_hub_download

    files = HF_FILES.get(lang_pair, {})

    for local_path, hf_path in files.items():
        full_local_path = os.path.join(PROJECT_ROOT, local_path)

        if os.path.exists(full_local_path):
            continue

        print(f"Downloading {hf_path}...")
        os.makedirs(os.path.dirname(full_local_path), exist_ok=True)

        downloaded = hf_hub_download(
            repo_id=HF_REPO,
            filename=hf_path,
            local_dir=os.path.join(PROJECT_ROOT, '.hf_cache'),
        )

        # Copy to expected location
        import shutil
        shutil.copy(downloaded, full_local_path)
        print(f"  -> {local_path}")


# ANSI colors for terminal output
class Colors:
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RESET = '\033[0m'
    BOLD = '\033[1m'


def get_config(lang_pair: str):
    """Get configuration for language pair."""
    configs = {
        'fr-en': FR_EN_CONFIG,
        'zh-en': ZH_EN_CONFIG,
    }
    return configs.get(lang_pair, FR_EN_CONFIG)


def load_tokenizers(config: dict, lang_pair: str):
    """Load tokenizers."""
    if lang_pair == 'zh-en':
        from training.train_nmt import SentencePieceTokenizer, WordTokenizer

        src_tokenizer = SentencePieceTokenizer()
        src_tokenizer.load(config['ZH_SP_MODEL'])

        tgt_tokenizer = WordTokenizer()
        tgt_tokenizer.load(config['EN_VOCAB_PATH'])

        return src_tokenizer, tgt_tokenizer

    else:  # fr-en
        from training.train_nmt import WordTokenizer

        with open(config['VOCAB_PATH'], 'rb') as f:
            vocab_data = pickle.load(f)

        src_tokenizer = WordTokenizer()
        # Support both naming conventions
        src_tokenizer.word2idx = vocab_data.get('src_word2idx') or vocab_data.get('src_word2index')
        src_tokenizer.idx2word = vocab_data.get('src_index2word')
        src_tokenizer.n_words = vocab_data['src_n_words']

        tgt_tokenizer = WordTokenizer()
        tgt_tokenizer.word2idx = vocab_data.get('tgt_word2idx') or vocab_data.get('tgt_word2index')
        tgt_tokenizer.idx2word = vocab_data.get('tgt_index2word')
        tgt_tokenizer.n_words = vocab_data['tgt_n_words']

        return src_tokenizer, tgt_tokenizer


class QEDemo:
    """
    Quality Estimation demonstration class.

    Provides easy-to-use methods for:
    - Translation with QE
    - Interactive mode
    - Batch processing
    """

    def __init__(
        self,
        lang_pair: str = 'zh-en',
        model_path: str = None,
        threshold: float = 0.5,
        device: str = None
    ):
        """
        Initialize the demo.

        Args:
            lang_pair: Language pair ('zh-en' or 'fr-en')
            model_path: Path to trained QE model
            threshold: QE classification threshold
            device: Device to use ('cuda' or 'cpu')
        """
        self.lang_pair = lang_pair
        self.config = get_config(lang_pair)
        self.threshold = threshold

        # Download models from HuggingFace if needed
        download_models(lang_pair)

        # Device
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print(f"Using device: {self.device}")

        # Load tokenizers
        print("Loading tokenizers...")
        self.src_tokenizer, self.tgt_tokenizer = load_tokenizers(self.config, lang_pair)

        # Get vocab sizes (n_words for WordTokenizer, vocab_size for SentencePiece)
        if hasattr(self.src_tokenizer, 'n_words'):
            src_vocab = self.src_tokenizer.n_words
        else:
            src_vocab = self.src_tokenizer.vocab_size

        if hasattr(self.tgt_tokenizer, 'n_words'):
            tgt_vocab = self.tgt_tokenizer.n_words
        else:
            tgt_vocab = self.tgt_tokenizer.vocab_size

        # Load model
        model_path = model_path or self.config['QE_MODEL_PATH']
        print(f"Loading model from {model_path}...")

        self.dual_model = DualTransformerNMT(
            src_vocab_size=src_vocab,
            tgt_vocab_size=tgt_vocab,
            d_model=self.config['D_MODEL'],
            n_heads=self.config['N_HEADS'],
            n_layers=self.config['N_LAYERS'],
            d_ff=self.config['D_FF'],
            max_length=self.config['MAX_LENGTH'],
            dropout=0.0,  # No dropout for inference
            pad_token=self.config['PAD_TOKEN']
        ).to(self.device)

        # Load QE classifier (75 attention features only, no entropy)
        input_dim = self.config['ATTN_FEATURES']
        self.classifier = QEClassifier(input_dim=input_dim).to(self.device)

        # Load weights
        state_dict = torch.load(model_path, map_location=self.device)

        # Map FR-EN naming (forward_model/backward_model) to code naming (zh2en/en2zh)
        # This handles both ZH-EN (already correct) and FR-EN (needs mapping)
        mapped_state = {}
        for k, v in state_dict.items():
            new_key = k.replace('forward_model.', 'zh2en.').replace('backward_model.', 'en2zh.')
            mapped_state[new_key] = v

        # Separate NMT and classifier weights.
        # Support both checkpoint prefixes for classifier weights.
        nmt_state = {k: v for k, v in mapped_state.items()
                     if not k.startswith(('qe_classifier.', 'classifier.',
                                          'uncertainty_estimator.', 'decoder_hidden_proj.'))}

        cls_state = {k.replace('qe_classifier.', ''): v for k, v in mapped_state.items()
                     if k.startswith('qe_classifier.')}
        if not cls_state:
            cls_state = {k.replace('classifier.', ''): v for k, v in mapped_state.items()
                         if k.startswith('classifier.')}

        if not cls_state:
            key_prefixes = sorted({k.split('.', 1)[0] for k in mapped_state.keys()})
            raise ValueError(
                f"Checkpoint '{model_path}' has no QE head weights "
                "(expected 'qe_classifier.*' or 'classifier.*'). "
                f"Found prefixes: {key_prefixes}. "
                "Use an attention-QE checkpoint such as '*_attn75.pth'."
            )

        self.dual_model.load_state_dict(nmt_state, strict=False)
        self.classifier.load_state_dict(cls_state, strict=True)

        self.dual_model.eval()
        self.classifier.eval()

        # Feature extractor
        self.attention_extractor = AttentionFeatureExtractor(
            pad_token=self.config['PAD_TOKEN'],
            sos_token=self.config['SOS_TOKEN'],
            eos_token=self.config['EOS_TOKEN'],
            window_size=1
        )

        print("Model loaded!")

    def _create_tensor(self, text, tokenizer, is_src=True):
        """Create tensor from text."""
        max_len = self.config['MAX_LENGTH']
        tensor = torch.full((1, max_len), 0, dtype=torch.long, device=self.device)

        if is_src:
            ids = [1] + tokenizer.encode(text)[:max_len-2] + [2]
        else:
            if isinstance(text, list):
                text = ' '.join(text)
            ids = [1] + tokenizer.encode(text)[:max_len-2] + [2]

        tensor[0, :len(ids)] = torch.tensor(ids)
        return tensor

    def translate_with_qe(self, source_text: str):
        """
        Translate text and provide quality estimation.

        Args:
            source_text: Source text to translate

        Returns:
            dict with:
                - translation: Generated translation
                - tokens: List of tokens
                - probs: BAD probability for each token
                - tags: Predicted tags (OK/BAD)
        """
        with torch.no_grad():
            # Encode source
            src_tensor = self._create_tensor(source_text, self.src_tokenizer, is_src=True)

            # Translate
            output_ids = self.dual_model.translate_forward(
                src_tensor,
                sos_token=1,
                eos_token=2,
                max_length=self.config['MAX_LENGTH']
            )[0]

            # Create target tensor
            tgt_tensor = torch.zeros(1, self.config['MAX_LENGTH'], dtype=torch.long, device=self.device)
            tgt_tensor[0, :len(output_ids)] = output_ids

            # Get attention
            fwd_attn, bwd_attn = self.dual_model.get_cross_attention(src_tensor, tgt_tensor)

            # Extract attention features (75 features, no entropy)
            attn_features = self.attention_extractor.extract(
                fwd_attn, bwd_attn, src_tensor, tgt_tensor
            )[0]

            # Predict quality using attention features only
            probs = self.classifier.predict_proba(attn_features.unsqueeze(0))[0]

            # Decode tokens
            tokens = []
            token_probs = []
            token_tags = []

            for i, idx in enumerate(output_ids.tolist()):
                if idx in [0, 1, 2]:  # Skip special tokens
                    continue

                word = self.tgt_tokenizer.decode([idx])
                prob = probs[i].item()

                tokens.append(word)
                token_probs.append(prob)
                token_tags.append('BAD' if prob > self.threshold else 'OK')

            # Reconstruct translation
            translation = ' '.join(tokens)
            for punct in ['.', ',', '!', '?', ':', ';', "'", '"']:
                translation = translation.replace(f' {punct}', punct)

            return {
                'translation': translation,
                'tokens': tokens,
                'probs': token_probs,
                'tags': token_tags
            }

    def format_output(self, result: dict, use_colors: bool = True):
        """
        Format QE result for display.

        Args:
            result: Output from translate_with_qe
            use_colors: Whether to use ANSI colors

        Returns:
            Formatted string
        """
        lines = []
        lines.append(f"Translation: {result['translation']}")

        # QE line with highlighting
        qe_parts = []
        for token, prob, tag in zip(result['tokens'], result['probs'], result['tags']):
            if tag == 'BAD' and use_colors:
                qe_parts.append(f"{Colors.RED}{token}({prob:.2f}){Colors.RESET}")
            elif tag == 'BAD':
                qe_parts.append(f"{token}({prob:.2f})")
            else:
                qe_parts.append(token)

        lines.append(f"QE: {' '.join(qe_parts)}")

        bad_count = sum(1 for t in result['tags'] if t == 'BAD')
        lines.append(f"BAD tokens: {bad_count}/{len(result['tags'])}")

        return '\n'.join(lines)

    def interactive(self):
        """Run interactive demo."""
        print("\n" + "="*60)
        print(f"INTERACTIVE QE DEMO ({self.lang_pair.upper()})")
        print("="*60)
        print("Enter source text (or 'quit' to exit)")
        print("="*60 + "\n")

        while True:
            try:
                source = input("> ").strip()
            except (KeyboardInterrupt, EOFError):
                break

            if source.lower() in ['quit', 'exit', 'q']:
                break

            if not source:
                continue

            result = self.translate_with_qe(source)
            print()
            print(self.format_output(result))
            print()

        print("Goodbye!")


# Example sentences for demonstration
DEMO_SENTENCES = {
    'zh-en': [
        ("我不明白她昨天为什么没有来参加会议", "I do not understand why she did not come to the meeting yesterday"),
        ("这是他第一次参观这个著名的博物馆", "This is the first time he visits this famous museum"),
        ("如果我有更多时间，我会去环游世界", "If I had more time, I would travel around the world"),
        ("科学家在热带雨林中发现了一个新物种", "Scientists discovered a new species in the tropical rainforest"),
        ("政府宣布了保护环境的新措施", "The government announced new measures to protect the environment"),
    ],
    'fr-en': [
        ("Je ne comprends pas pourquoi elle n'est pas venue à la réunion hier", "I do not understand why she did not come to the meeting yesterday"),
        ("C'est la première fois qu'il visite ce célèbre musée", "This is the first time he visits this famous museum"),
        ("Si j'avais plus de temps, je voyagerais autour du monde", "If I had more time, I would travel around the world"),
        ("Les scientifiques ont découvert une nouvelle espèce dans la forêt tropicale", "Scientists discovered a new species in the tropical rainforest"),
        ("Le gouvernement a annoncé de nouvelles mesures pour protéger l'environnement", "The government announced new measures to protect the environment"),
    ]
}


def main():
    parser = argparse.ArgumentParser(description='QE Demo')
    parser.add_argument('--lang', type=str, default='zh-en', help='Language pair')
    parser.add_argument('--model', type=str, default=None, help='Model path')
    parser.add_argument('--threshold', type=float, default=0.5, help='QE threshold')
    parser.add_argument('--interactive', action='store_true', help='Interactive mode')
    parser.add_argument('--no-color', action='store_true', help='Disable colors')
    args = parser.parse_args()

    # Initialize demo
    demo = QEDemo(
        lang_pair=args.lang,
        model_path=args.model,
        threshold=args.threshold
    )

    if args.interactive:
        demo.interactive()
    else:
        # Run demo sentences
        print("\n" + "="*70)
        print(f"QE DEMO - {args.lang.upper()}")
        print("="*70)

        sentences = DEMO_SENTENCES.get(args.lang, DEMO_SENTENCES['zh-en'])

        for i, (source, reference) in enumerate(sentences, 1):
            print(f"\n[{i}] Source: {source}")
            print(f"    Reference: {reference}")

            result = demo.translate_with_qe(source)
            print(f"    MT: {result['translation']}")
            print(f"    {demo.format_output(result, use_colors=not args.no_color).split(chr(10))[1]}")

        print("\n" + "="*70)


if __name__ == '__main__':
    main()
