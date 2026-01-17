"""
Generate QE annotations using Gemini API.

This script uses Google's Gemini model to annotate translation quality
at the token level. Each token is labeled as OK or BAD based on whether
it represents a translation error.

Usage:
    python annotate_qe.py --input translations.json --output annotations.json --api-key YOUR_KEY
"""

import os
import sys
import json
import argparse
import time
import re
from tqdm import tqdm

import google.generativeai as genai

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


QE_PROMPT_TEMPLATE = """You are a translation quality evaluator. Given a source sentence and its machine translation, evaluate each word in the translation.

Source ({src_lang}): {source}
Translation ({tgt_lang}): {translation}

For each word in the translation, determine if it is:
- OK: The word correctly conveys meaning from the source
- BAD: The word is incorrect, mistranslated, unnecessary, or missing context

Return ONLY a JSON object with this exact format:
{{"tags": ["OK", "BAD", "OK", ...]}}

The number of tags must exactly match the number of words in the translation.
Words in translation: {words}

Evaluate each word carefully. Common errors include:
- Wrong word choice (mistranslation)
- Grammar errors (wrong tense, agreement)
- Missing or extra words
- Word order problems
- Untranslated words

Return only the JSON, no explanations."""


def annotate_translation(
    source: str,
    translation: str,
    model,
    src_lang: str = "Chinese",
    tgt_lang: str = "English",
    max_retries: int = 3
):
    """
    Annotate a single translation using Gemini.

    Args:
        source: Source sentence
        translation: Machine translation
        model: Gemini model instance
        src_lang: Source language name
        tgt_lang: Target language name
        max_retries: Number of retry attempts

    Returns:
        List of tags (OK/BAD) for each token, or None if failed
    """
    words = translation.split()

    prompt = QE_PROMPT_TEMPLATE.format(
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        source=source,
        translation=translation,
        words=words
    )

    for attempt in range(max_retries):
        try:
            response = model.generate_content(prompt)
            text = response.text.strip()

            # Extract JSON from response
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                tags = result.get('tags', [])

                # Validate
                if len(tags) == len(words):
                    # Normalize tags
                    tags = ['OK' if t.upper() == 'OK' else 'BAD' for t in tags]
                    return tags

            # Length mismatch - try again
            time.sleep(0.5)

        except json.JSONDecodeError:
            time.sleep(0.5)
        except Exception as e:
            if 'quota' in str(e).lower() or 'rate' in str(e).lower():
                time.sleep(60)  # Rate limit
            else:
                time.sleep(1)

    return None


def load_translations(filepath: str):
    """Load translations from JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_annotations(data: list, filepath: str):
    """Save annotations to JSON file."""
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description='Generate QE annotations')
    parser.add_argument('--input', type=str, required=True, help='Input translations JSON')
    parser.add_argument('--output', type=str, required=True, help='Output annotations JSON')
    parser.add_argument('--api-key', type=str, required=True, help='Gemini API key')
    parser.add_argument('--src-lang', type=str, default='Chinese', help='Source language')
    parser.add_argument('--tgt-lang', type=str, default='English', help='Target language')
    parser.add_argument('--max-samples', type=int, default=None, help='Maximum samples to annotate')
    parser.add_argument('--resume', action='store_true', help='Resume from existing output')
    args = parser.parse_args()

    # Configure Gemini
    genai.configure(api_key=args.api_key)
    model = genai.GenerativeModel('gemini-1.5-flash')

    # Load data
    translations = load_translations(args.input)
    print(f"Loaded {len(translations)} translations")

    # Resume if requested
    annotated = []
    start_idx = 0
    if args.resume and os.path.exists(args.output):
        annotated = load_translations(args.output)
        start_idx = len(annotated)
        print(f"Resuming from index {start_idx}")

    # Limit samples
    if args.max_samples:
        translations = translations[:args.max_samples]

    # Annotate
    print(f"\nAnnotating {len(translations) - start_idx} translations...")

    for i, item in enumerate(tqdm(translations[start_idx:], desc="Annotating")):
        source = item.get('source', '')
        translation = item.get('translation', '')
        mt_tokens = item.get('mt_tokens', translation.split())

        if not source or not translation:
            continue

        # Get annotations
        tags = annotate_translation(
            source, translation, model,
            src_lang=args.src_lang,
            tgt_lang=args.tgt_lang
        )

        if tags:
            annotated_item = {
                'source': source,
                'translation': translation,
                'mt_tokens': mt_tokens,
                'token_tags': tags
            }
            annotated.append(annotated_item)

            # Save periodically
            if len(annotated) % 100 == 0:
                save_annotations(annotated, args.output)
                print(f"  Saved {len(annotated)} annotations")

        # Rate limiting
        time.sleep(0.1)

    # Final save
    save_annotations(annotated, args.output)

    # Statistics
    ok_count = sum(1 for item in annotated for tag in item['token_tags'] if tag == 'OK')
    bad_count = sum(1 for item in annotated for tag in item['token_tags'] if tag == 'BAD')

    print(f"\nAnnotation complete!")
    print(f"Total samples: {len(annotated)}")
    print(f"OK tokens: {ok_count:,} ({ok_count/(ok_count+bad_count)*100:.1f}%)")
    print(f"BAD tokens: {bad_count:,} ({bad_count/(ok_count+bad_count)*100:.1f}%)")
    print(f"Saved to: {args.output}")


if __name__ == '__main__':
    main()
