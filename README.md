# Vietnamese Legal Retrieval Dataset

This dataset is designed for fine-tuning retrieval models on Vietnamese legal documents. It consists of legal texts (corpus), queries, relevance judgments, and training triplets.

## Dataset Overview

- **Language**: Vietnamese
- **Domain**: Legal documents and queries
- **Total Documents**: 101,503
- **Training Examples**: 4,847
- **Test Queries**: 539
- **Test Relevance Judgments**: 614

## File Formats

### corpus.jsonl
JSON Lines format containing the document collection.
- Each line: `{"id": "string", "text": "document content"}`
- `id`: Unique document identifier (string)
- `text`: Full text of the legal document

### test_queries.jsonl
JSON Lines format containing test queries.
- Each line: `{"id": "string", "text": "query text"}`
- `id`: Unique query identifier (string)
- `text`: Vietnamese query/question

### test_qrels.jsonl
JSON Lines format containing relevance judgments for evaluation.
- Each line: `{"qid": "string", "docid": "string", "relevance": 1}`
- `qid`: Query ID (matches test_queries.jsonl)
- `docid`: Document ID (matches corpus.jsonl)
- `relevance`: Binary relevance (1 = relevant, 0 = not relevant)

### training.json
JSON array for training retrieval models with contrastive learning.
- Each item: `{"id": "string", "query": "string", "pos": ["positive_doc_text"], "neg": ["neg_doc_text1", "neg_doc_text2", ...], "prompt": "string"}`
- `id`: Query ID
- `query`: Vietnamese query
- `pos`: Array of positive (relevant) document texts (typically 1 per query)
- `neg`: Array of negative (irrelevant) document texts (typically 10 per query)
- `prompt`: Instruction prompt (e.g., "Tìm kiếm các điều khoản pháp luật có liên quan đến câu hỏi: ")

## Usage for Training

This dataset can be used to fine-tune dense retrieval models like multilingual-e5 or sentence transformers for Vietnamese legal document retrieval. The training data provides positive and negative examples for contrastive learning.

## Evaluation

Use test_queries.jsonl and test_qrels.jsonl for evaluation. Metrics include Mean Average Precision (MAP), Normalized Discounted Cumulative Gain (NDCG), etc.



### Original Data Path:
`/home/pndtuan/finetune_retrieval/data_original.zip` or 
- Using `etl_data.py` scripts to create unify dataset
- Using `transform_data.py` for create `ft-data` format for finetune BGE-M3 with FlagEmbedding.


### Data Processed Path:
`/home/pndtuan/finetune_retrieval/ft-data`

### Current Best Dual Encoder Model Path:
`/home/pndtuan/finetune_retrieval/Vietnamese_Embedding_v2_finetune_v1_whn/checkpoint-1078`
- Using `train.sh` for finetune
- Using `eval.py` for Eval base versus finetune model
- Using `hard_negative_mining.py` for Mining new hard negative.
