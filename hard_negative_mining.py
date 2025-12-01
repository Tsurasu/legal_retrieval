#!/usr/bin/env python3
"""
Hard Negative Mining for FlagEmbedding Models
Optimized version with proper error handling and performance goals

Usage:
    # Basic usage with training.json
    python hard_negative_mining.py \
        --input_file ft-data/training.json \
        --output_file ft-data/training_with_hn_v2.json \
        --model_path Vietnamese_Embedding_v2_finetune_v1_whn/checkpoint-1078 \
        --candidate_pool ft-data/corpus.jsonl \
        --negative_number 15 \
        --range_for_sampling 5-210

    # Or with JSONL format
    python hardnegative_mine.py \
        --input_file train_data.jsonl \
        --output_file train_data_with_hn_v2.jsonl \
        --model_path Vietnamese_Embedding_v2_finetune_v1_whn/checkpoint-1078 \
        --negative_number 15 \
        --range_for_sampling 5-210

Requirements:
    pip install faiss-cpu numpy tqdm transformers FlagEmbedding
"""

import json
import random
import argparse
import logging
import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

import numpy as np
import faiss
from tqdm import tqdm
from FlagEmbedding import FlagModel

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('hardnegative_mine.log')
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class MiningConfig:
    """Configuration for hard negative mining"""
    input_file: str
    output_file: str
    model_path: str
    candidate_pool: Optional[str] = None
    range_for_sampling: str = "10-210"
    negative_number: int = 15
    use_gpu: bool = False
    batch_size: int = 32
    query_instruction: str = "Tìm kiếm các điều khoản pháp luật có liên quan đến câu hỏi: "
    use_fp16: bool = True
    search_top_k: int = 210
    seed: int = 42
    
    def __post_init__(self):
        """Validate configuration"""
        if not Path(self.input_file).exists():
            raise FileNotFoundError(f"Input file not found: {self.input_file}")
        
        if self.candidate_pool and not Path(self.candidate_pool).exists():
            raise FileNotFoundError(f"Candidate pool not found: {self.candidate_pool}")
        
        # Parse sampling range
        try:
            self.sample_start, self.sample_end = map(int, self.range_for_sampling.split('-'))
            if self.sample_start >= self.sample_end:
                raise ValueError("Start range must be less than end range")
            if self.sample_start < 0:
                raise ValueError("Range values must be non-negative")
        except ValueError as e:
            raise ValueError(f"Invalid range_for_sampling format: {self.range_for_sampling}. Expected format: 'start-end' (e.g., '10-210')") from e
        
        # Validate negative_number
        if self.negative_number <= 0:
            raise ValueError(f"negative_number must be positive, got {self.negative_number}")
        
        # Set random seed for reproducibility
        random.seed(self.seed)
        np.random.seed(self.seed)
        
        logger.info(f"Mining configuration validated: {self}")


class HardNegativeMiner:
    """Hard negative miner for retrieval training data"""
    
    def __init__(self, config: MiningConfig):
        self.config = config
        self.model = None
        self.corpus = []
        self.train_data = []
        
    def load_model(self) -> FlagModel:
        """Load the embedding model"""
        logger.info(f"Loading model from: {self.config.model_path}")
        
        try:
            model = FlagModel(
                self.config.model_path,
                query_max_len=128,
                passage_max_len=1024,
                query_instruction_for_retrieval=self.config.query_instruction,
                use_fp16=self.config.use_fp16
            )
            logger.info("Model loaded successfully")
            return model
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise RuntimeError(f"Model loading failed: {e}") from e
    
    def load_training_data(self) -> Tuple[List[Dict], List[str], List[str]]:
        """
        Load training data from input file
        Supports both .json (single JSON array) and .jsonl (line-delimited JSON)
        
        Expected format:
        - JSON: [{"id": "...", "query": "...", "pos": [...], "neg": [...], "prompt": "..."}]
        - JSONL: {"id": "...", "query": "...", "pos": [...], "neg": [...], "prompt": "..."} per line
        
        Returns:
            train_data: List of training examples
            queries: List of query texts
            corpus: List of all unique passages (pos + neg)
        """
        logger.info(f"Loading training data from: {self.config.input_file}")
        
        train_data = []
        queries = []
        corpus_set = set()
        
        try:
            with open(self.config.input_file, 'r', encoding='utf-8') as f:
                file_content = f.read().strip()
            
            # Try to detect format
            if file_content.startswith('['):
                # Single JSON array format (training.json)
                logger.info("Detected JSON array format (training.json)")
                data_list = json.loads(file_content)
                
                if not isinstance(data_list, list):
                    raise ValueError("JSON file must contain an array of training examples")
                
                for idx, data in enumerate(data_list, 1):
                    if not isinstance(data, dict):
                        logger.warning(f"Entry {idx}: Not a dictionary, skipping")
                        continue
                    
                    # Validate required fields
                    if 'query' not in data:
                        logger.warning(f"Entry {idx}: Missing 'query' field, skipping")
                        continue
                    
                    if 'pos' not in data:
                        logger.warning(f"Entry {idx}: Missing 'pos' field, skipping")
                        continue
                    
                    # Keep original structure including id and prompt
                    train_data.append(data)
                    queries.append(data['query'])
                    
                    # Add positive passages to corpus
                    if isinstance(data['pos'], list):
                        corpus_set.update(data['pos'])
                    else:
                        logger.warning(f"Entry {idx}: 'pos' is not a list, skipping")
                    
                    # Add existing negatives to corpus if present
                    if 'neg' in data:
                        if isinstance(data['neg'], list):
                            corpus_set.update(data['neg'])
                        else:
                            logger.warning(f"Entry {idx}: 'neg' is not a list")
            
            else:
                # JSONL format (line-delimited JSON)
                logger.info("Detected JSONL format (line-delimited)")
                lines = file_content.split('\n')
                
                for line_num, line in enumerate(lines, 1):
                    if not line.strip():
                        continue
                    
                    try:
                        data = json.loads(line.strip())
                        
                        # Validate required fields
                        if 'query' not in data:
                            logger.warning(f"Line {line_num}: Missing 'query' field, skipping")
                            continue
                        
                        if 'pos' not in data:
                            logger.warning(f"Line {line_num}: Missing 'pos' field, skipping")
                            continue
                        
                        # Keep original structure
                        train_data.append(data)
                        queries.append(data['query'])
                        
                        # Add positive passages to corpus
                        if isinstance(data['pos'], list):
                            corpus_set.update(data['pos'])
                        else:
                            logger.warning(f"Line {line_num}: 'pos' is not a list, skipping")
                        
                        # Add existing negatives to corpus if present
                        if 'neg' in data:
                            if isinstance(data['neg'], list):
                                corpus_set.update(data['neg'])
                            else:
                                logger.warning(f"Line {line_num}: 'neg' is not a list")
                        
                    except json.JSONDecodeError as e:
                        logger.warning(f"Line {line_num}: Invalid JSON, skipping - {e}")
                        continue
            
            logger.info(f"Loaded {len(train_data)} training examples with {len(queries)} queries")
            
            if not train_data:
                raise ValueError("No valid training data found in input file")
            
            return train_data, queries, list(corpus_set)
            
        except Exception as e:
            logger.error(f"Failed to load training data: {e}")
            raise
    
    def load_candidate_pool(self) -> List[str]:
        """Load candidate pool from file if provided"""
        if not self.config.candidate_pool:
            logger.info("No candidate pool provided, using passages from training data")
            return []
        
        logger.info(f"Loading candidate pool from: {self.config.candidate_pool}")
        
        corpus = []
        try:
            with open(self.config.candidate_pool, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    try:
                        data = json.loads(line.strip())
                        if 'text' in data:
                            corpus.append(data['text'])
                        else:
                            logger.warning(f"Line {line_num}: Missing 'text' field in candidate pool")
                    except json.JSONDecodeError as e:
                        logger.warning(f"Line {line_num}: Invalid JSON in candidate pool - {e}")
                        continue
            
            logger.info(f"Loaded {len(corpus)} candidates from pool")
            return corpus
            
        except Exception as e:
            logger.error(f"Failed to load candidate pool: {e}")
            raise
    
    def create_faiss_index(self, embeddings: np.ndarray) -> faiss.Index:
        """
        Create FAISS index for similarity search
        
        Args:
            embeddings: Numpy array of embeddings (N x D)
            
        Returns:
            FAISS index
        """
        logger.info(f"Creating FAISS index for {len(embeddings)} embeddings (dim={embeddings.shape[1]})")
        
        # Use inner product for cosine similarity (embeddings should be normalized)
        index = faiss.IndexFlatIP(embeddings.shape[1])
        embeddings = embeddings.astype(np.float32)
        
        if self.config.use_gpu:
            try:
                logger.info("Attempting to use GPU for FAISS")
                co = faiss.GpuMultipleClonerOptions()
                co.shard = True
                co.useFloat16 = True
                index = faiss.index_cpu_to_all_gpus(index, co=co)
                logger.info("GPU acceleration enabled for FAISS")
            except Exception as e:
                logger.warning(f"GPU acceleration failed, falling back to CPU: {e}")
        
        index.add(embeddings)
        logger.info("FAISS index created successfully")
        
        return index
    
    def batch_search(
        self,
        index: faiss.Index,
        query_embeddings: np.ndarray,
        top_k: int
    ) -> Tuple[List[List[float]], List[List[int]]]:
        """
        Perform batch search on FAISS index
        
        Args:
            index: FAISS index
            query_embeddings: Query embeddings (N x D)
            top_k: Number of top results to retrieve
            
        Returns:
            all_scores: List of score lists
            all_indices: List of index lists
        """
        logger.info(f"Searching top-{top_k} results for {len(query_embeddings)} queries")
        
        all_scores = []
        all_indices = []
        
        batch_size = self.config.batch_size
        
        for start_idx in tqdm(
            range(0, len(query_embeddings), batch_size),
            desc="Searching batches",
            disable=len(query_embeddings) < 100
        ):
            end_idx = min(start_idx + batch_size, len(query_embeddings))
            batch_query = query_embeddings[start_idx:end_idx]
            
            try:
                batch_scores, batch_indices = index.search(
                    batch_query.astype(np.float32),
                    k=top_k
                )
                all_scores.extend(batch_scores.tolist())
                all_indices.extend(batch_indices.tolist())
                
            except Exception as e:
                logger.error(f"Search failed for batch {start_idx}-{end_idx}: {e}")
                raise
        
        logger.info("Search completed successfully")
        return all_scores, all_indices
    
    def mine_hard_negatives(self) -> None:
        """Main mining pipeline"""
        logger.info("=" * 60)
        logger.info("Starting Hard Negative Mining Pipeline")
        logger.info("=" * 60)
        
        # Step 1: Load model
        self.model = self.load_model()
        
        # Step 2: Load training data
        self.train_data, queries, corpus_from_data = self.load_training_data()
        
        # Step 3: Load candidate pool
        candidate_pool = self.load_candidate_pool()
        
        # Step 4: Build final corpus
        if candidate_pool:
            self.corpus = list(set(candidate_pool))
            logger.info(f"Using candidate pool with {len(self.corpus)} unique passages")
        else:
            self.corpus = list(set(corpus_from_data))
            logger.info(f"Using {len(self.corpus)} unique passages from training data")
        
        if not self.corpus:
            raise ValueError("Corpus is empty, cannot proceed with mining")
        
        # Step 5: Encode corpus and queries
        logger.info("Encoding corpus...")
        try:
            corpus_embeddings = self.model.encode(self.corpus)
            logger.info(f"Corpus embeddings shape: {corpus_embeddings.shape}")
        except Exception as e:
            logger.error(f"Failed to encode corpus: {e}")
            raise
        
        logger.info("Encoding queries...")
        try:
            query_embeddings = self.model.encode_queries(queries)
            logger.info(f"Query embeddings shape: {query_embeddings.shape}")
        except Exception as e:
            logger.error(f"Failed to encode queries: {e}")
            raise
        
        # Step 6: Create FAISS index and search
        index = self.create_faiss_index(corpus_embeddings)
        
        _, all_indices = self.batch_search(
            index,
            query_embeddings,
            top_k=self.config.search_top_k
        )
        
        if len(all_indices) != len(self.train_data):
            raise RuntimeError(
                f"Mismatch: {len(all_indices)} search results vs {len(self.train_data)} training examples"
            )
        
        # Step 7: Filter and assign hard negatives
        logger.info("Filtering and assigning hard negatives...")
        self._assign_hard_negatives(all_indices)
        
        # Step 8: Save results
        self._save_results()
        
        logger.info("=" * 60)
        logger.info("Hard Negative Mining Completed Successfully")
        logger.info("=" * 60)
    
    def _assign_hard_negatives(self, all_indices: List[List[int]]) -> None:
        """
        Assign hard negatives to training data
        
        Args:
            all_indices: Search results for each query
        """
        sample_start = self.config.sample_start
        sample_end = self.config.sample_end
        negative_number = self.config.negative_number
        
        stats = {
            'total': len(self.train_data),
            'with_enough_hn': 0,
            'with_insufficient_hn': 0,
            'avg_hn_found': 0
        }
        
        total_hn_found = 0
        
        for i, data in enumerate(tqdm(self.train_data, desc="Assigning negatives")):
            query = data['query']
            pos_set = set(data['pos'])
            
            # Get indices in the sampling range
            indices = all_indices[i][sample_start:sample_end]
            
            # Filter out positives, query itself, and invalid indices
            filtered_indices = []
            for idx in indices:
                if idx == -1:  # Invalid index from FAISS
                    break
                
                candidate = self.corpus[idx]
                
                # Exclude positives and query itself
                if candidate not in pos_set and candidate != query:
                    filtered_indices.append(idx)
            
            # Sample if we have more than needed
            if len(filtered_indices) > negative_number:
                filtered_indices = random.sample(filtered_indices, negative_number)
            
            # Assign hard negatives
            data['neg'] = [self.corpus[idx] for idx in filtered_indices]
            
            total_hn_found += len(filtered_indices)
            
            # Fill with random samples if insufficient
            if len(data['neg']) < negative_number:
                stats['with_insufficient_hn'] += 1
                shortage = negative_number - len(data['neg'])
                
                # Sample from corpus, excluding positives
                available_samples = [
                    text for text in self.corpus
                    if text not in pos_set and text not in data['neg']
                ]
                
                if available_samples:
                    num_to_sample = min(shortage, len(available_samples))
                    random_negs = random.sample(available_samples, num_to_sample)
                    data['neg'].extend(random_negs)
                else:
                    logger.warning(f"Query {i}: No available samples to fill negative shortage")
            else:
                stats['with_enough_hn'] += 1
        
        stats['avg_hn_found'] = total_hn_found / len(self.train_data) if self.train_data else 0
        
        logger.info(f"Hard negative assignment statistics:")
        logger.info(f"  Total examples: {stats['total']}")
        logger.info(f"  With enough HN: {stats['with_enough_hn']}")
        logger.info(f"  With insufficient HN: {stats['with_insufficient_hn']}")
        logger.info(f"  Avg HN found per query: {stats['avg_hn_found']:.2f}")
    
    def _save_results(self) -> None:
        """Save results to output file, preserving original format"""
        logger.info(f"Saving results to: {self.config.output_file}")
        
        try:
            output_path = Path(self.config.output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Detect input format and use same for output
            if self.config.input_file.endswith('.json'):
                # Save as JSON array (same as training.json)
                logger.info("Saving as JSON array format")
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(self.train_data, f, ensure_ascii=False, indent=2)
            else:
                # Save as JSONL
                logger.info("Saving as JSONL format")
                with open(output_path, 'w', encoding='utf-8') as f:
                    for data in self.train_data:
                        f.write(json.dumps(data, ensure_ascii=False) + '\n')
            
            logger.info(f"Successfully saved {len(self.train_data)} examples")
            
            # Verify output file
            output_size = output_path.stat().st_size
            logger.info(f"Output file size: {output_size / 1024 / 1024:.2f} MB")
            
        except Exception as e:
            logger.error(f"Failed to save results: {e}")
            raise


def main():
    parser = argparse.ArgumentParser(
        description="Hard Negative Mining for FlagEmbedding Models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with training.json (JSON array format)
  python hardnegative_mine.py \\
      --input_file training.json \\
      --output_file training_with_hn.json \\
      --model_path /path/to/model

  # With corpus.jsonl as candidate pool
  python hardnegative_mine.py \\
      --input_file training.json \\
      --output_file training_with_hn.json \\
      --model_path /path/to/model \\
      --candidate_pool corpus.jsonl \\
      --negative_number 20 \\
      --range_for_sampling 20-300
        """
    )
    
    # Required arguments
    parser.add_argument(
        '--input_file',
        type=str,
        required=True,
        help='Input file with training data (supports .json and .jsonl formats). JSON format: array of {query, pos, neg}. JSONL format: one JSON object per line.'
    )
    
    parser.add_argument(
        '--output_file',
        type=str,
        required=True,
        help='Output JSONL file with hard negatives added'
    )
    
    parser.add_argument(
        '--model_path',
        type=str,
        required=True,
        help='Path to the embedding model'
    )
    
    # Optional arguments
    parser.add_argument(
        '--candidate_pool',
        type=str,
        default=None,
        help='JSONL file with candidate passages (each line: {"text": "..."})'
    )
    
    parser.add_argument(
        '--range_for_sampling',
        type=str,
        default='10-210',
        help='Range to sample negatives from (format: start-end, e.g., 10-210)'
    )
    
    parser.add_argument(
        '--negative_number',
        type=int,
        default=15,
        help='Number of negatives to mine per query'
    )
    
    parser.add_argument(
        '--use_gpu',
        action='store_true',
        help='Use GPU for FAISS index (requires faiss-gpu)'
    )
    
    parser.add_argument(
        '--batch_size',
        type=int,
        default=32,
        help='Batch size for encoding and searching'
    )
    
    parser.add_argument(
        '--query_instruction',
        type=str,
        default='Tìm kiếm các điều khoản pháp luật có liên quan đến câu hỏi: ',
        help='Instruction prefix for queries'
    )
    
    parser.add_argument(
        '--use_fp16',
        action='store_true',
        default=False,
        help='Use FP16 for model inference'
    )
    
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility'
    )
    
    args = parser.parse_args()
    
    try:
        # Create configuration
        config = MiningConfig(
            input_file=args.input_file,
            output_file=args.output_file,
            model_path=args.model_path,
            candidate_pool=args.candidate_pool,
            range_for_sampling=args.range_for_sampling,
            negative_number=args.negative_number,
            use_gpu=args.use_gpu,
            batch_size=args.batch_size,
            query_instruction=args.query_instruction,
            use_fp16=args.use_fp16,
            seed=args.seed
        )
        
        # Run mining pipeline
        miner = HardNegativeMiner(config)
        miner.mine_hard_negatives()
        
        logger.info("Process completed successfully!")
        return 0
        
    except Exception as e:
        logger.error(f"Mining failed: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())