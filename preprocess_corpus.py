#!/usr/bin/env python3
"""
Preprocess corpus.jsonl to clean text formatting issues.
Removes extra whitespace, tabs, and normalizes newlines.
"""

import json
import re
import argparse
from pathlib import Path

def clean_text(text):
    """
    Clean the text by:
    - Removing extra whitespace and tabs
    - Normalizing multiple newlines to single
    - Stripping leading/trailing whitespace
    """
    if not text:
        return text

    # Replace tabs with spaces
    text = text.replace('\t', ' ')

    # Replace multiple spaces with single space
    text = re.sub(r' +', ' ', text)

    # Replace multiple newlines with single newline
    text = re.sub(r'\n+', '\n', text)

    # Strip leading/trailing whitespace
    text = text.strip()

    return text

def preprocess_corpus(input_file, output_file=None, overwrite=False):
    """
    Preprocess the corpus file.

    Args:
        input_file: Path to input corpus.jsonl
        output_file: Path to output file (if None, overwrite input)
        overwrite: Whether to overwrite the input file
    """
    if output_file is None and not overwrite:
        raise ValueError("Must specify output_file or set overwrite=True")

    if output_file is None:
        output_file = input_file

    print(f"Processing {input_file} -> {output_file}")

    processed_count = 0
    with open(input_file, 'r', encoding='utf-8') as f_in:
        with open(output_file, 'w', encoding='utf-8') as f_out:
            for line_num, line in enumerate(f_in, 1):
                try:
                    # Parse JSON
                    item = json.loads(line.strip())

                    # Clean the text
                    original_text = item['text']
                    cleaned_text = clean_text(original_text)

                    # Update the item
                    item['text'] = cleaned_text

                    # Write back as JSON line
                    f_out.write(json.dumps(item, ensure_ascii=False) + '\n')

                    processed_count += 1

                    # Progress indicator
                    if processed_count % 10000 == 0:
                        print(f"Processed {processed_count} documents...")

                except json.JSONDecodeError as e:
                    print(f"Error parsing line {line_num}: {e}")
                    continue
                except KeyError as e:
                    print(f"Missing key in line {line_num}: {e}")
                    continue

    print(f"Successfully processed {processed_count} documents")

    # Show some examples of the cleaning
    print("\n=== Cleaning Examples ===")
    with open(output_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 3:  # Show first 3 examples
                break
            item = json.loads(line.strip())
            print(f"Document {item['id']}:")
            print(f"Text length: {len(item['text'])}")
            print(f"Preview: {item['text'][:200]}...")
            print("---")

def main():
    parser = argparse.ArgumentParser(description='Preprocess corpus.jsonl text')
    parser.add_argument('input_file', help='Path to input corpus.jsonl')
    parser.add_argument('--output', '-o', help='Path to output file (default: overwrite input)')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite input file')

    args = parser.parse_args()

    if args.output and args.overwrite:
        parser.error("Cannot specify both --output and --overwrite")

    if not args.output and not args.overwrite:
        parser.error("Must specify either --output or --overwrite")

    preprocess_corpus(args.input_file, args.output, args.overwrite)

if __name__ == '__main__':
    main()