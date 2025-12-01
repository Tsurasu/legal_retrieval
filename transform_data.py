"""
Data Transformation Script for Legal Retrieval Fine-tuning

This script transforms the unified legal retrieval dataset into the format
required for fine-tuning embedding models (following FlagEmbedding format).

Input:
    - data/unified_dedup/train.json: Questions with relevant article IDs
    - data/unified_dedup/legal_corpus.json: Legal documents with articles

Output:
    - ft_data/training.json: Training data with query, pos, neg, prompt
    - ft_data/test_queries.jsonl: Test queries for evaluation
    - ft_data/corpus.jsonl: Full corpus for evaluation
    - ft_data/test_qrels.jsonl: Query-document relevance judgments

Format:
    {
        "query": str,           # Question text
        "pos": List[str],       # List of relevant article contents
        "neg": List[str],       # List of negative (sampled) article contents
        "prompt": str,          # Instruction for retrieval
        "id": str               # Question ID
    }
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
from tqdm import tqdm

# Configuration
INPUT_DIR = Path("data/unified_dedup")
OUTPUT_DIR = Path("ft_data")
TRAIN_FILE = INPUT_DIR / "train.json"
CORPUS_FILE = INPUT_DIR / "legal_corpus.json"

# Hyperparameters
NEG_NUM = 10  # Number of negative samples per query
TEST_SIZE = 0.1  # 10% for testing
RANDOM_SEED = 520

# Prompt for Vietnamese legal document retrieval
INSTRUCTION = "Tìm kiếm các điều khoản pháp luật có liên quan đến câu hỏi: "

def load_json(file_path: Path) -> Any:
    """Load JSON file"""
    print(f"Loading {file_path}...")
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_jsonl(data: List[Dict], file_path: Path):
    """Save data as JSONL (one JSON object per line)"""
    print(f"Saving {len(data)} records to {file_path}...")
    with open(file_path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

def save_json(data: List[Dict], file_path: Path):
    """Save data as JSON"""
    print(f"Saving {len(data)} records to {file_path}...")
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def build_aid_to_content_map(corpus: List[Dict]) -> Dict[int, str]:
    """
    Build a mapping from article ID (aid) to article content

    Args:
        corpus: List of legal documents

    Returns:
        Dictionary mapping aid -> content_Article
    """
    print("Building AID -> content mapping...")
    aid_map = {}
    for doc in tqdm(corpus, desc="Processing corpus"):
        for article in doc['content']:
            aid = article['aid']
            content = article['content_Article']
            aid_map[aid] = content

    print(f"Total articles in corpus: {len(aid_map)}")
    return aid_map

def prepare_training_data(
    questions: List[Dict],
    aid_map: Dict[int, str],
    neg_num: int = 10,
    seed: int = 520
) -> List[Dict]:
    """
    Prepare training data in the format required for fine-tuning

    Args:
        questions: List of questions with relevant article IDs
        aid_map: Mapping from aid to article content
        neg_num: Number of negative samples per query
        seed: Random seed for reproducibility

    Returns:
        List of training examples with query, pos, neg, prompt, id
    """
    print("Preparing training data...")
    np.random.seed(seed)

    # Get all available AIDs for negative sampling
    all_aids = list(aid_map.keys())

    training_data = []
    skipped = 0

    for q in tqdm(questions, desc="Processing questions"):
        qid = str(q['qid'])
        query = q['question']
        relevant_aids = q['relevant_laws']

        # Get positive examples (relevant articles)
        pos_contents = []
        for aid in relevant_aids:
            if aid in aid_map:
                pos_contents.append(aid_map[aid])
            else:
                print(f"Warning: AID {aid} not found in corpus for question {qid}")

        # Skip if no valid positive examples
        if not pos_contents:
            skipped += 1
            continue

        # Sample negative examples (articles NOT in relevant_aids)
        neg_contents = []
        attempts = 0
        max_attempts = neg_num * 10  # Prevent infinite loop

        while len(neg_contents) < neg_num and attempts < max_attempts:
            sampled_aid = np.random.choice(all_aids)
            if sampled_aid not in relevant_aids:
                neg_contents.append(aid_map[sampled_aid])
            attempts += 1

        if len(neg_contents) < neg_num:
            print(f"Warning: Only found {len(neg_contents)} negatives for question {qid}")

        # Create training example
        training_data.append({
            'id': qid,
            'query': query,
            'pos': pos_contents,
            'neg': neg_contents,
            'prompt': INSTRUCTION
        })

    print(f"Processed {len(training_data)} questions ({skipped} skipped due to missing articles)")
    return training_data

def split_train_test(
    data: List[Dict],
    test_size: float = 0.1,
    seed: int = 520
) -> tuple[List[Dict], List[Dict]]:
    """
    Split data into training and testing sets

    Args:
        data: Full dataset
        test_size: Proportion of data to use for testing
        seed: Random seed for reproducibility

    Returns:
        (train_data, test_data)
    """
    print(f"Splitting data into train/test (test_size={test_size})...")
    np.random.seed(seed)

    # Shuffle indices
    indices = np.arange(len(data))
    np.random.shuffle(indices)

    # Split
    split_idx = int(len(data) * (1 - test_size))
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]

    train_data = [data[i] for i in train_indices]
    test_data = [data[i] for i in test_indices]

    print(f"Train: {len(train_data)}, Test: {len(test_data)}")
    return train_data, test_data

def prepare_evaluation_data(
    test_data: List[Dict],
    aid_map: Dict[int, str]
) -> tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Prepare evaluation data: queries, corpus, and qrels

    Args:
        test_data: Test split with query, pos, neg, etc.
        aid_map: Mapping from aid to article content

    Returns:
        (queries, corpus, qrels)
        - queries: [{id, text}] - test queries
        - corpus: [{id, text}] - all articles as flat list
        - qrels: [{qid, docid, relevance}] - relevance judgments
    """
    print("Preparing evaluation data...")

    # 1. Queries: extract from test data
    queries = [
        {
            'id': item['id'],
            'text': item['query']
        }
        for item in test_data
    ]

    # 2. Corpus: all articles (aid -> content)
    corpus = [
        {
            'id': str(aid),
            'text': content
        }
        for aid, content in aid_map.items()
    ]

    # 3. Qrels: query-document relevance
    # We need to recover the original relevant_aids from training data
    # Since test_data only has 'pos' (contents), we need to create qrels
    # by matching content back to AIDs

    # Build reverse map: content -> aid
    content_to_aid = {content: aid for aid, content in aid_map.items()}

    qrels = []
    for item in test_data:
        qid = item['id']
        pos_contents = item['pos']

        # Find AIDs for positive contents
        for pos_content in pos_contents:
            if pos_content in content_to_aid:
                docid = str(content_to_aid[pos_content])
                qrels.append({
                    'qid': qid,
                    'docid': docid,
                    'relevance': 1
                })

    print(f"Queries: {len(queries)}, Corpus: {len(corpus)}, Qrels: {len(qrels)}")
    return queries, corpus, qrels

def main():
    """Main execution function"""
    print("=" * 60)
    print("Legal Retrieval Dataset Transformation")
    print("=" * 60)

    # Create output directory
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

    # Load data
    questions = load_json(TRAIN_FILE)
    corpus = load_json(CORPUS_FILE)

    # Build AID mapping
    aid_map = build_aid_to_content_map(corpus)

    # Prepare training data with query, pos, neg, prompt
    full_data = prepare_training_data(
        questions=questions,
        aid_map=aid_map,
        neg_num=NEG_NUM,
        seed=RANDOM_SEED
    )

    # Split into train/test
    train_data, test_data = split_train_test(
        data=full_data,
        test_size=TEST_SIZE,
        seed=RANDOM_SEED
    )

    # Save training data
    save_json(train_data, OUTPUT_DIR / "training.json")

    # Prepare evaluation data
    queries, eval_corpus, qrels = prepare_evaluation_data(
        test_data=test_data,
        aid_map=aid_map
    )

    # Save evaluation data
    save_jsonl(queries, OUTPUT_DIR / "test_queries.jsonl")
    save_jsonl(eval_corpus, OUTPUT_DIR / "corpus.jsonl")
    save_jsonl(qrels, OUTPUT_DIR / "test_qrels.jsonl")

    # Summary statistics
    print("\n" + "=" * 60)
    print("Transformation Complete!")
    print("=" * 60)
    print(f"Training samples: {len(train_data)}")
    print(f"Test samples: {len(test_data)}")
    print(f"Test queries: {len(queries)}")
    print(f"Corpus size: {len(eval_corpus)}")
    print(f"Qrels entries: {len(qrels)}")
    print(f"\nOutput directory: {OUTPUT_DIR.absolute()}")
    print("\nGenerated files:")
    for file in OUTPUT_DIR.glob("*"):
        size_mb = file.stat().st_size / (1024 * 1024)
        print(f"  - {file.name} ({size_mb:.2f} MB)")

    # Sample output
    print("\n" + "=" * 60)
    print("Sample Training Example:")
    print("=" * 60)
    sample = train_data[0]
    print(f"ID: {sample['id']}")
    print(f"Query: {sample['query'][:100]}...")
    print(f"Positive examples: {len(sample['pos'])}")
    print(f"Negative examples: {len(sample['neg'])}")
    print(f"Prompt: {sample['prompt']}")
    print(f"\nFirst positive: {sample['pos'][0][:150]}...")
    print(f"\nFirst negative: {sample['neg'][0][:150]}...")

if __name__ == "__main__":
    main()
