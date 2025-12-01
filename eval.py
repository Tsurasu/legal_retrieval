#!/usr/bin/env python3
"""
pip install datasets pytrec_eval faiss-cpu
Evaluation script for FlagEmbedding finetuned models
Based on BGE tutorial: https://bge-model.com/tutorial/7_Finetuning/7.1.2.html

Usage: python evaluate_flagembedding.py [--data_dir flagdata] [--model_path './finetuned_bge-m3_full']
"""

import argparse
import json
import faiss
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from FlagEmbedding.abc.evaluation.utils import evaluate_metrics, evaluate_mrr
from FlagEmbedding import FlagModel

def load_evaluation_data(data_dir="flagdata"):
    """Load queries, corpus, and qrels from evaluation files"""
    
    print("Loading evaluation data...")
    
    # Load datasets
    queries = load_dataset("json", data_files=f"{data_dir}/test_queries.jsonl")["train"]
    corpus = load_dataset("json", data_files=f"{data_dir}/corpus.jsonl")["train"]
    qrels = load_dataset("json", data_files=f"{data_dir}/test_qrels.jsonl")["train"]
    
    # Extract text data
    queries_text = queries["text"]
    corpus_text = corpus["text"]
    
    # Build qrels dictionary for evaluation
    qrels_dict = {}
    for line in qrels:
        qid = str(line['qid'])  # Ensure string type
        docid = str(line['docid'])  # Ensure string type
        if qid not in qrels_dict:
            qrels_dict[qid] = {}
        qrels_dict[qid][docid] = line['relevance']
    
    print(f"Loaded {len(queries_text)} queries, {len(corpus_text)} documents, {len(qrels)} relevance judgments")
    
    return queries, corpus, queries_text, corpus_text, qrels_dict

def search(model, queries, corpus, queries_text, corpus_text, top_k=100):
    """Search function using FAISS index"""
    
    print("Encoding queries and corpus...")
    
    # Encode queries and corpus
    queries_embeddings = model.encode_queries(queries_text)
    corpus_embeddings = model.encode_corpus(corpus_text)
    
    print(f"Query embeddings shape: {queries_embeddings.shape}")
    print(f"Corpus embeddings shape: {corpus_embeddings.shape}")
    
    # Create and store the embeddings in a Faiss index
    dim = corpus_embeddings.shape[-1]
    index = faiss.index_factory(dim, 'Flat', faiss.METRIC_INNER_PRODUCT)
    corpus_embeddings = corpus_embeddings.astype(np.float32)
    index.train(corpus_embeddings)
    index.add(corpus_embeddings)
    
    query_size = len(queries_embeddings)
    all_scores = []
    all_indices = []
    
    # Search top-k answers for all queries (batch processing)
    batch_size = 32
    print(f"Searching top-{top_k} results...")
    
    for i in tqdm(range(0, query_size, batch_size), desc="Searching"):
        j = min(i + batch_size, query_size)
        query_embedding = queries_embeddings[i:j]
        score, indice = index.search(query_embedding.astype(np.float32), k=top_k)
        all_scores.append(score)
        all_indices.append(indice)
    
    all_scores = np.concatenate(all_scores, axis=0)
    all_indices = np.concatenate(all_indices, axis=0)
    
    # Store the results into the format for evaluation
    results = {}
    for idx, (scores, indices) in enumerate(zip(all_scores, all_indices)):
        query_id = str(queries["id"][idx])  # Convert to string
        results[query_id] = {}
        for score, index in zip(scores, indices):
            if index != -1:  # Valid index
                doc_id = str(corpus["id"][int(index)])  # Convert numpy.int64 to int, then to string
                results[query_id][doc_id] = float(score)
    
    return results

def evaluate_model(model, model_name, queries, corpus, queries_text, corpus_text, qrels_dict, k_values=[10, 100]):
    """Evaluate a single model and return metrics"""
    
    print(f"\n=== Evaluating {model_name} ===")
    
    # Perform search
    results = search(model, queries, corpus, queries_text, corpus_text, top_k=max(k_values))
    
    # Calculate metrics
    eval_res = evaluate_metrics(qrels_dict, results, k_values)
    mrr = evaluate_mrr(qrels_dict, results, k_values)
    
    # Print results
    print(f"\nResults for {model_name}:")
    for res in eval_res:
        print(res)
    print(mrr)
    
    return eval_res, mrr

def main():
    parser = argparse.ArgumentParser(description="Evaluate FlagEmbedding finetuned model")
    parser.add_argument("--data_dir", default="ft-data", 
                        help="Directory containing evaluation data")
    parser.add_argument("--finetuned_model_path", default="Vietnamese_Embedding_v2_finetune_v1_whn/checkpoint-1078",
                        help="Path to finetuned model")
    parser.add_argument("--base_model", default="/home/pndtuan/finetune_retrieval/Vietnamese_Embedding_v2",
                        help="Base model name for comparison")
    parser.add_argument("--sample", action="store_true",
                        help="Use sample dataset for evaluation")
    parser.add_argument("--k_values", nargs="+", type=int, default=[5, 8,10, 15,20],
                        help="K values for evaluation metrics")
    
    args = parser.parse_args()
    
    # Adjust data directory for sample
    if args.sample:
        data_dir = f"{args.data_dir}/sample"
        print("Using sample dataset for evaluation")
    else:
        data_dir = args.data_dir
    
    print("FlagEmbedding Model Evaluation")
    print("=" * 50)
    
    # Load evaluation data
    queries, corpus, queries_text, corpus_text, qrels_dict = load_evaluation_data(data_dir)
    
    # Set evaluation parameters
    k_values = args.k_values
    instruction = "Tìm kiếm các điều khoản pháp luật có liên quan đến câu hỏi: "
    finetune_instruction = "Tìm kiếm các điều khoản pháp luật có liên quan đến câu hỏi: "
    
    # Evaluate base model
    print(f"\nLoading base model: {args.base_model}")
    try:
        base_model = FlagModel(
            args.base_model,
            query_instruction_for_retrieval=instruction,
            use_fp16=True
        )
        
        base_eval_res, base_mrr = evaluate_model(
            base_model, f"Base {args.base_model}", 
            queries, corpus, queries_text, corpus_text, qrels_dict, k_values
        )
        
    except Exception as e:
        print(f"Error loading base model: {e}")
        base_eval_res, base_mrr = None, None
    
    # Evaluate finetuned model
    print(f"\nLoading finetuned model: {args.finetuned_model_path}")
    try:
        finetuned_model = FlagModel(
            args.finetuned_model_path,
            query_instruction_for_retrieval=finetune_instruction,
            use_fp16=False,
            query_max_length=128,
            passage_max_length=768
        )
        
        ft_eval_res, ft_mrr = evaluate_model(
            finetuned_model, f"Finetuned {args.finetuned_model_path}",
            queries, corpus, queries_text, corpus_text, qrels_dict, k_values
        )
        
    except Exception as e:
        print(f"Error loading finetuned model: {e}")
        ft_eval_res, ft_mrr = None, None
    
    # Compare results
    if base_eval_res and ft_eval_res:
        print(f"\n" + "=" * 60)
        print("COMPARISON SUMMARY")
        print("=" * 60)
        
        # Extract key metrics for comparison
        base_ndcg_10 = base_eval_res[0][f'NDCG@{k_values[0]}']
        ft_ndcg_10 = ft_eval_res[0][f'NDCG@{k_values[0]}']
        recall_10 = base_eval_res[2][f'Recall@{k_values[0]}']
        precision_10 = base_eval_res[3][f'P@{k_values[0]}']
        
        base_mrr_10 = base_mrr[f'MRR@{k_values[0]}']
        ft_mrr_10 = ft_mrr[f'MRR@{k_values[0]}']
        ft_recall_10 = ft_eval_res[2][f'Recall@{k_values[0]}']
        ft_precision_10 = ft_eval_res[3][f'P@{k_values[0]}']
        
        print(f"NDCG@{k_values[0]}:")
        print(f"  Base model:      {base_ndcg_10:.5f}")
        print(f"  Finetuned model: {ft_ndcg_10:.5f}")
        print(f"  Improvement:     {((ft_ndcg_10 - base_ndcg_10) / base_ndcg_10 * 100):+.2f}%")
        
        print(f"\nMRR@{k_values[0]}:")
        print(f"  Base model:      {base_mrr_10:.5f}")
        print(f"  Finetuned model: {ft_mrr_10:.5f}")
        print(f"  Improvement:     {((ft_mrr_10 - base_mrr_10) / base_mrr_10 * 100):+.2f}%")
        
        print(f"\nRecall@{k_values[0]}:")
        print(f"  Base model:      {recall_10:.5f}" if isinstance(recall_10, float) else f"  Base model:      {recall_10[0]:.5f}")
        print(f"  Finetuned model: {ft_recall_10:.5f}" if isinstance(ft_recall_10, float) else f"  Finetuned model: {ft_recall_10[0]:.5f}")
        print(f"  Improvement:     {(( (ft_recall_10 if isinstance(ft_recall_10, float) else ft_recall_10[0]) - (recall_10 if isinstance(recall_10, float) else recall_10[0]) ) / (recall_10 if isinstance(recall_10, float) else recall_10[0]) * 100):+.2f}%")

        print(f"\nPrecision@{k_values[0]}:")
        print(f"  Base model:      {precision_10:.5f}" if isinstance(precision_10, float) else f"  Base model:      {precision_10[0]:.5f}")
        print(f"  Finetuned model: {ft_precision_10:.5f}" if isinstance(ft_precision_10, float) else f"  Finetuned model: {ft_precision_10[0]:.5f}")
        print(f"  Improvement:     {(( (ft_precision_10 if isinstance(ft_precision_10, float) else ft_precision_10[0]) - (precision_10 if isinstance(precision_10, float) else precision_10[0]) ) / (precision_10 if isinstance(precision_10, float) else precision_10[0]) * 100):+.2f}%")

        # Save results
        results_summary = {
            "evaluation_config": {
                "data_dir": data_dir,
                "k_values": k_values,
                "num_queries": len(queries_text),
                "num_documents": len(corpus_text),
                "instruction": instruction
            },
            "base_model": {
                "name": args.base_model,
                "metrics": {str(res): res for res in base_eval_res},
                "mrr": dict(base_mrr)
            },
            "finetuned_model": {
                "name": args.finetuned_model_path,
                "metrics": {str(res): res for res in ft_eval_res},
                "mrr": dict(ft_mrr)
            },
            "improvements": {
                f"ndcg@{k_values[0]}_improvement_pct": ((ft_ndcg_10 - base_ndcg_10) / base_ndcg_10 * 100),
                f"mrr@{k_values[0]}_improvement_pct": ((ft_mrr_10 - base_mrr_10) / base_mrr_10 * 100)
            }
        }
        
        results_file = "evaluation_results_v3.json"
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(results_summary, f, indent=2, ensure_ascii=False)
        
        print(f"\nDetailed results saved to: {results_file}")
        
    print(f"\nEvaluation completed!")

if __name__ == "__main__":
    main()