"""
ETL Script with DEDUPLICATION: Unify VLSP 2025 and Zalo 2021 Datasets

This improved version:
1. Detects duplicate articles across datasets
2. Merges duplicates intelligently
3. Updates all references correctly
4. Produces deduplicated unified dataset

Author: ETL Pipeline v2 (with deduplication)
Date: 2025-10-16
"""

import json
import os
import hashlib
import re
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple, Set
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('etl_unify_datasets_dedup.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class DatasetETLWithDedup:
    """ETL pipeline with deduplication for unifying legal retrieval datasets"""

    def __init__(self, output_dir: str = "data/unified_dedup"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Mapping structures
        self.content_hash_to_aid = {}
        self.aid_to_content_hash = {}
        self.duplicate_groups = []

        # Zalo to unified mapping
        self.zalo_to_unified_mapping = {}
        self.unified_to_zalo_mapping = {}

        # Statistics
        self.stats = {
            'vlsp': {},
            'zalo': {},
            'deduplication': {},
            'unified': {}
        }

        logger.info(f"Initialized ETL pipeline with deduplication. Output: {self.output_dir}")

    # ==================== EXTRACT ====================

    def load_vlsp_dataset(self, base_dir: str = "data/vlsp2025") -> Tuple[List, List]:
        """Load VLSP 2025 dataset"""
        self._log_section_header("LOADING VLSP 2025 DATASET")

        base_path = Path(base_dir)

        with open(base_path / "legal_corpus.json", 'r', encoding='utf-8') as f:
            vlsp_corpus = json.load(f)
        logger.info(f"Loaded {len(vlsp_corpus):,} documents")

        with open(base_path / "train.json", 'r', encoding='utf-8') as f:
            vlsp_train = json.load(f)
        logger.info(f"Loaded {len(vlsp_train):,} training questions")

        total_articles = sum(len(doc['content']) for doc in vlsp_corpus)
        self.stats['vlsp'] = {
            'num_documents': len(vlsp_corpus),
            'num_articles': total_articles,
            'num_questions': len(vlsp_train)
        }
        logger.info(f"VLSP: {total_articles:,} articles, {len(vlsp_train):,} questions")

        return vlsp_corpus, vlsp_train

    def load_zalo_dataset(self, base_dir: str = "data/zalo2021") -> Tuple[List, List]:
        """Load Zalo 2021 dataset"""
        self._log_section_header("LOADING ZALO 2021 DATASET")

        base_path = Path(base_dir)

        with open(base_path / "legal_corpus.json", 'r', encoding='utf-8') as f:
            zalo_corpus = json.load(f)
        logger.info(f"Loaded {len(zalo_corpus):,} laws")

        with open(base_path / "train_question_answer.json", 'r', encoding='utf-8') as f:
            zalo_train_data = json.load(f)
        zalo_train = zalo_train_data['items']
        logger.info(f"Loaded {len(zalo_train):,} training questions")

        total_articles = sum(len(law['articles']) for law in zalo_corpus)
        self.stats['zalo'] = {
            'num_laws': len(zalo_corpus),
            'num_articles': total_articles,
            'num_questions': len(zalo_train)
        }
        logger.info(f"Zalo: {total_articles:,} articles, {len(zalo_train):,} questions")

        return zalo_corpus, zalo_train

    # ==================== DEDUPLICATION ====================

    def content_hash(self, text: str) -> str:
        """Create normalized hash of content"""
        normalized = text.lower().strip()
        normalized = re.sub(r'\s+', ' ', normalized)
        return hashlib.md5(normalized.encode('utf-8')).hexdigest()

    def _index_vlsp_articles(self, vlsp_corpus: List) -> Tuple[int, int]:
        """Index VLSP articles for deduplication. Returns (indexed_count, duplicate_count)"""
        logger.info("\nPhase 1: Indexing VLSP articles...")
        vlsp_indexed = 0
        vlsp_internal_dupes = 0

        for doc in vlsp_corpus:
            for article in doc['content']:
                aid = article['aid']
                content = article['content_Article']
                content_h = self.content_hash(content)

                if content_h in self.content_hash_to_aid:
                    vlsp_internal_dupes += 1
                else:
                    self.content_hash_to_aid[content_h] = aid
                    self.aid_to_content_hash[aid] = content_h
                    vlsp_indexed += 1

        logger.info(f"Indexed {vlsp_indexed:,} unique VLSP articles")
        logger.info(f"Found {vlsp_internal_dupes:,} duplicates within VLSP")

        return vlsp_indexed, vlsp_internal_dupes

    def _check_zalo_duplicates(self, zalo_corpus: List) -> Tuple[int, int, Dict]:
        """Check Zalo articles for duplicates. Returns (unique_count, duplicate_count, duplicate_map)"""
        logger.info("\nPhase 2: Checking Zalo articles for duplicates...")
        zalo_unique = 0
        zalo_duplicates = 0
        duplicate_map = defaultdict(list)

        for law in zalo_corpus:
            law_id = law['law_id']
            for article in law['articles']:
                article_id = article['article_id']
                title = article.get('title', '')
                text = article.get('text', '')

                text_hash = self.content_hash(text)
                combined_hash = self.content_hash(f"{title}\\n\\n{text}")

                if text_hash in self.content_hash_to_aid:
                    canonical_aid = self.content_hash_to_aid[text_hash]
                    duplicate_map[canonical_aid].append((law_id, article_id, 'text_only'))
                    zalo_duplicates += 1
                elif combined_hash in self.content_hash_to_aid:
                    canonical_aid = self.content_hash_to_aid[combined_hash]
                    duplicate_map[canonical_aid].append((law_id, article_id, 'combined'))
                    zalo_duplicates += 1
                else:
                    zalo_unique += 1

        logger.info(f"Found {zalo_unique:,} unique Zalo articles")
        logger.info(f"Found {zalo_duplicates:,} duplicate Zalo articles")

        return zalo_unique, zalo_duplicates, duplicate_map

    def build_dedup_index(self, vlsp_corpus: List, zalo_corpus: List):
        """Build deduplication index from both datasets"""
        self._log_section_header("BUILDING DEDUPLICATION INDEX")

        vlsp_indexed, vlsp_internal_dupes = self._index_vlsp_articles(vlsp_corpus)
        zalo_unique, zalo_duplicates, duplicate_map = self._check_zalo_duplicates(zalo_corpus)

        for canonical_aid, zalo_refs in duplicate_map.items():
            self.duplicate_groups.append({
                'canonical_aid': canonical_aid,
                'canonical_source': 'VLSP',
                'duplicates': zalo_refs
            })

        self.stats['deduplication'] = {
            'vlsp_indexed': vlsp_indexed,
            'vlsp_internal_duplicates': vlsp_internal_dupes,
            'zalo_unique': zalo_unique,
            'zalo_duplicates': zalo_duplicates,
            'total_duplicate_groups': len(self.duplicate_groups)
        }

        total_unique = vlsp_indexed + zalo_unique
        total_duplicates = vlsp_internal_dupes + zalo_duplicates
        total_articles = total_unique + total_duplicates
        dedup_rate = (total_duplicates / total_articles * 100) if total_articles > 0 else 0

        logger.info(f"\nDeduplication Summary:")
        logger.info(f"  Total unique content: {total_unique:,}")
        logger.info(f"  Total duplicates removed: {total_duplicates:,}")
        logger.info(f"  Deduplication rate: {dedup_rate:.2f}%")

    # ==================== TRANSFORM ====================

    def _build_duplicate_reference_set(self) -> Set[Tuple[str, str]]:
        """Build set of duplicate (law_id, article_id) pairs"""
        duplicate_zalo_refs = set()
        for group in self.duplicate_groups:
            for law_id, article_id, _ in group['duplicates']:
                duplicate_zalo_refs.add((law_id, article_id))
        return duplicate_zalo_refs

    def _find_canonical_aid(self, key: Tuple[str, str]) -> int:
        """Find canonical article ID for a given Zalo article reference"""
        for group in self.duplicate_groups:
            for dup_law_id, dup_article_id, _ in group['duplicates']:
                if (dup_law_id, dup_article_id) == key:
                    return group['canonical_aid']
        return None

    def _create_article_content(self, title: str, text: str) -> str:
        """Create article content from title and text"""
        if title and title.strip():
            return f"{title.strip()}\\n\\n{text.strip()}"
        return text.strip()

    def convert_zalo_to_vlsp_deduplicated(self, zalo_corpus: List, start_aid: int) -> List:
        """
        Convert Zalo to VLSP format, skipping duplicates

        Args:
            zalo_corpus: Zalo legal corpus
            start_aid: Starting article ID for unique Zalo articles

        Returns:
            VLSP format corpus (only unique articles)
        """
        self._log_section_header("CONVERTING ZALO TO VLSP FORMAT (WITH DEDUPLICATION)")
        logger.info(f"Starting aid for unique Zalo articles: {start_aid}")

        duplicate_zalo_refs = self._build_duplicate_reference_set()
        logger.info(f"Will skip {len(duplicate_zalo_refs):,} duplicate Zalo articles")

        vlsp_format_corpus = []
        current_aid = start_aid
        converted_count = 0
        skipped_count = 0

        for law in zalo_corpus:
            law_id = law['law_id']
            articles_vlsp = []

            for article in law['articles']:
                article_id = article['article_id']
                key = (law_id, article_id)

                if key in duplicate_zalo_refs:
                    canonical_aid = self._find_canonical_aid(key)
                    self.zalo_to_unified_mapping[key] = canonical_aid
                    skipped_count += 1
                    continue

                content_article = self._create_article_content(
                    article.get('title', ''),
                    article.get('text', '')
                )

                articles_vlsp.append({
                    'aid': current_aid,
                    'content_Article': content_article
                })

                self.zalo_to_unified_mapping[key] = current_aid
                self.unified_to_zalo_mapping[current_aid] = key

                current_aid += 1
                converted_count += 1

            if articles_vlsp:
                vlsp_format_corpus.append({
                    'id': len(vlsp_format_corpus),
                    'law_id': law_id,
                    'content': articles_vlsp
                })

        logger.info(f"Converted {converted_count:,} unique Zalo articles")
        logger.info(f"Skipped {skipped_count:,} duplicate articles (mapped to VLSP)")
        logger.info(f"Created {len(vlsp_format_corpus):,} Zalo documents")
        logger.info(f"Article ID range: [{start_aid}, {current_aid-1}]")

        self.stats['conversion'] = {
            'unique_articles_converted': converted_count,
            'duplicate_articles_skipped': skipped_count,
            'documents_created': len(vlsp_format_corpus),
            'aid_range': [start_aid, current_aid - 1]
        }

        return vlsp_format_corpus

    def _convert_vlsp_questions(self, vlsp_train: List) -> List:
        """Convert VLSP questions to unified format"""
        unified_train = []
        for q in vlsp_train:
            unified_train.append({
                'qid': q['qid'],
                'question': q['question'],
                'relevant_laws': q['relevant_laws'],
                'source': 'VLSP'
            })
        return unified_train

    def _convert_zalo_questions(self, zalo_train: List) -> Tuple[List, List]:
        """Convert Zalo questions to unified format. Returns (questions, missing_refs)"""
        unified_train = []
        missing_refs = []

        for q in zalo_train:
            relevant_laws = []
            for rel_article in q['relevant_articles']:
                law_id = rel_article['law_id']
                article_id = rel_article['article_id']
                key = (law_id, article_id)

                if key in self.zalo_to_unified_mapping:
                    unified_aid = self.zalo_to_unified_mapping[key]
                    relevant_laws.append(unified_aid)
                else:
                    missing_refs.append({
                        'question_id': q['question_id'],
                        'law_id': law_id,
                        'article_id': article_id
                    })

            unified_train.append({
                'qid': q['question_id'],
                'question': q['question'],
                'relevant_laws': relevant_laws,
                'source': 'Zalo'
            })

        return unified_train, missing_refs

    def convert_questions_deduplicated(self, vlsp_train: List, zalo_train: List) -> List:
        """Convert and merge questions, updating references to deduplicated articles"""
        self._log_section_header("CONVERTING QUESTIONS (WITH DEDUP REFERENCES)")

        unified_train = self._convert_vlsp_questions(vlsp_train)
        logger.info(f"Added {len(vlsp_train):,} VLSP questions")

        zalo_questions, missing_refs = self._convert_zalo_questions(zalo_train)
        unified_train.extend(zalo_questions)
        logger.info(f"Added {len(zalo_train):,} Zalo questions")

        if missing_refs:
            logger.warning(f"WARNING: {len(missing_refs)} references to missing articles!")
            logger.warning(f"First 5 examples:")
            for miss in missing_refs[:5]:
                logger.warning(f"  - Question {miss['question_id']}: {miss['law_id']}/{miss['article_id']}")
        else:
            logger.info("All article references resolved successfully")

        logger.info(f"\nTotal unified questions: {len(unified_train):,}")

        return unified_train

    def merge_datasets(self, vlsp_corpus: List, zalo_corpus_vlsp: List,
                      unified_train: List) -> Tuple[List, List]:
        """Merge VLSP and deduplicated Zalo datasets"""
        self._log_section_header("MERGING DEDUPLICATED DATASETS")

        merged_corpus = []
        doc_id = 0

        for doc in vlsp_corpus:
            new_doc = doc.copy()
            new_doc['id'] = doc_id
            merged_corpus.append(new_doc)
            doc_id += 1

        for doc in zalo_corpus_vlsp:
            new_doc = doc.copy()
            new_doc['id'] = doc_id
            merged_corpus.append(new_doc)
            doc_id += 1

        vlsp_articles = sum(len(d['content']) for d in vlsp_corpus)
        zalo_articles = sum(len(d['content']) for d in zalo_corpus_vlsp)
        total_articles = vlsp_articles + zalo_articles

        logger.info(f"Merged corpus: {len(merged_corpus):,} documents")
        logger.info(f"  - VLSP: {len(vlsp_corpus):,} docs, {vlsp_articles:,} articles")
        logger.info(f"  - Zalo: {len(zalo_corpus_vlsp):,} docs, {zalo_articles:,} articles (unique only)")
        logger.info(f"  - Total: {total_articles:,} unique articles")

        vlsp_q = sum(1 for q in unified_train if q.get('source') == 'VLSP')
        zalo_q = sum(1 for q in unified_train if q.get('source') == 'Zalo')

        logger.info(f"\nMerged training: {len(unified_train):,} questions")
        logger.info(f"  - VLSP: {vlsp_q:,} questions")
        logger.info(f"  - Zalo: {zalo_q:,} questions")

        for q in unified_train:
            q.pop('source', None)

        self.stats['unified'] = {
            'total_documents': len(merged_corpus),
            'total_articles': total_articles,
            'total_questions': len(unified_train),
            'vlsp_documents': len(vlsp_corpus),
            'vlsp_articles': vlsp_articles,
            'vlsp_questions': vlsp_q,
            'zalo_documents': len(zalo_corpus_vlsp),
            'zalo_articles': zalo_articles,
            'zalo_questions': zalo_q
        }

        return merged_corpus, unified_train

    # ==================== VALIDATE ====================

    def validate_merged_data(self, merged_corpus: List, merged_train: List):
        """Validate merged dataset integrity"""
        self._log_section_header("VALIDATING MERGED DATA")

        corpus_aids = set()
        doc_ids = set()

        for doc in merged_corpus:
            doc_id = doc['id']
            assert doc_id not in doc_ids, f"Duplicate document ID: {doc_id}"
            doc_ids.add(doc_id)

            for article in doc['content']:
                aid = article['aid']
                assert aid not in corpus_aids, f"Duplicate article ID: {aid}"
                corpus_aids.add(aid)

        logger.info(f"{len(doc_ids):,} unique document IDs")
        logger.info(f"{len(corpus_aids):,} unique article IDs")

        missing_refs = []
        qids = set()

        for question in merged_train:
            qid = question['qid']
            assert qid not in qids, f"Duplicate question ID: {qid}"
            qids.add(qid)

            for aid in question['relevant_laws']:
                if aid not in corpus_aids:
                    missing_refs.append((qid, aid))

        logger.info(f"{len(qids):,} unique question IDs")

        if missing_refs:
            logger.error(f"VALIDATION FAILED!")
            logger.error(f"{len(missing_refs)} references to non-existent articles")
            for qid, aid in missing_refs[:5]:
                logger.error(f"  Question {qid} -> article {aid}")
            raise ValueError("Data integrity check failed")

        logger.info("All article references are valid")
        self._log_section_header("VALIDATION PASSED - DATA INTEGRITY CONFIRMED")

    # ==================== SAVE ====================

    def save_unified_dataset(self, merged_corpus: List, merged_train: List):
        """Save deduplicated unified dataset"""
        self._log_section_header("SAVING DEDUPLICATED UNIFIED DATASET")

        corpus_path = self.output_dir / "legal_corpus.json"
        with open(corpus_path, 'w', encoding='utf-8') as f:
            json.dump(merged_corpus, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved corpus: {len(merged_corpus):,} documents")

        train_path = self.output_dir / "train.json"
        with open(train_path, 'w', encoding='utf-8') as f:
            json.dump(merged_train, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved training: {len(merged_train):,} questions")

        mapping_path = self.output_dir / "zalo_to_unified_mapping.json"
        mapping_str = {f"{k[0]}|{k[1]}": v for k, v in self.zalo_to_unified_mapping.items()}
        with open(mapping_path, 'w', encoding='utf-8') as f:
            json.dump(mapping_str, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved Zalo->Unified mapping: {len(mapping_str):,} entries")

        dedup_path = self.output_dir / "deduplication_info.json"
        dedup_info = {
            'duplicate_groups': self.duplicate_groups,
            'statistics': self.stats['deduplication']
        }
        with open(dedup_path, 'w', encoding='utf-8') as f:
            json.dump(dedup_info, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved deduplication info: {len(self.duplicate_groups):,} groups")

        metadata = {
            'created_at': datetime.now().isoformat(),
            'format': 'VLSP',
            'source_datasets': ['VLSP 2025', 'Zalo 2021'],
            'deduplication': 'enabled',
            'statistics': self.stats
        }

        metadata_path = self.output_dir / "dataset_metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved metadata")

        logger.info("\nAll files saved successfully!")

    # ==================== UTILITIES ====================

    def _log_section_header(self, title: str):
        """Log a formatted section header"""
        logger.info("\n" + "="*80)
        logger.info(title)
        logger.info("="*80)

    def _calculate_max_vlsp_aid(self, vlsp_corpus: List) -> int:
        """Calculate maximum article ID in VLSP corpus"""
        return max(
            article['aid']
            for doc in vlsp_corpus
            for article in doc['content']
        )

    def _log_final_statistics(self, duration: float):
        """Log final statistics after pipeline completion"""
        self._log_section_header("FINAL STATISTICS (DEDUPLICATED)")

        logger.info(f"Total Documents: {self.stats['unified']['total_documents']:,}")
        logger.info(f"Total Articles (unique): {self.stats['unified']['total_articles']:,}")
        logger.info(f"Total Questions: {self.stats['unified']['total_questions']:,}")

        total_removed = (self.stats['deduplication']['zalo_duplicates'] +
                        self.stats['deduplication']['vlsp_internal_duplicates'])
        total_articles = self.stats['unified']['total_articles']
        total_with_dupes = total_articles + total_removed
        dedup_rate = (total_removed / total_with_dupes * 100) if total_with_dupes > 0 else 0

        logger.info(f"\nDeduplication:")
        logger.info(f"  Articles removed: {total_removed:,}")
        logger.info(f"  Deduplication rate: {dedup_rate:.2f}%")

    # ==================== MAIN ====================

    def run_pipeline(self):
        """Run complete ETL pipeline with deduplication"""
        start_time = datetime.now()

        self._log_section_header("STARTING ETL PIPELINE (WITH DEDUPLICATION)")
        logger.info(f"Start time: {start_time.isoformat()}")

        try:
            vlsp_corpus, vlsp_train = self.load_vlsp_dataset()
            zalo_corpus, zalo_train = self.load_zalo_dataset()

            self.build_dedup_index(vlsp_corpus, zalo_corpus)

            max_vlsp_aid = self._calculate_max_vlsp_aid(vlsp_corpus)
            start_aid = max_vlsp_aid + 1

            logger.info(f"\nVLSP article IDs: [?, {max_vlsp_aid}]")
            logger.info(f"Zalo unique articles will start at: {start_aid}")

            zalo_corpus_vlsp = self.convert_zalo_to_vlsp_deduplicated(zalo_corpus, start_aid)
            unified_train = self.convert_questions_deduplicated(vlsp_train, zalo_train)

            merged_corpus, merged_train = self.merge_datasets(
                vlsp_corpus, zalo_corpus_vlsp, unified_train
            )

            self.validate_merged_data(merged_corpus, merged_train)

            self.save_unified_dataset(merged_corpus, merged_train)

            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()

            self._log_section_header("ETL PIPELINE COMPLETED SUCCESSFULLY!")
            logger.info(f"Duration: {duration:.2f} seconds")
            logger.info(f"Output: {self.output_dir.absolute()}")

            self._log_final_statistics(duration)

            return True

        except Exception as e:
            self._log_section_header("ETL PIPELINE FAILED!")
            logger.error(f"Error: {str(e)}")
            logger.exception("Full traceback:")
            return False


def main():
    """Main execution"""
    print("\n" + "="*80)
    print("ETL PIPELINE WITH DEDUPLICATION")
    print("="*80)
    print("This will create a clean, deduplicated unified dataset.")
    print("Output: data/unified_dedup/")
    print("="*80 + "\n")

    etl = DatasetETLWithDedup(output_dir="data/unified_dedup")
    success = etl.run_pipeline()

    if success:
        print("\nSUCCESS! Deduplicated dataset ready.")
        return 0
    else:
        print("\nFAILED! Check logs.")
        return 1


if __name__ == "__main__":
    exit(main())
