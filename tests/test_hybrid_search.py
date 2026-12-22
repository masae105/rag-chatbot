import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from app.retrieval.search_chunks import (
    _bm25_rank,
    _reciprocal_rank_fusion,
    search_chunks_hybrid,
)
from tests.eval_retrieval import evaluate_dataset


class HybridSearchTests(unittest.TestCase):
    def test_rrf_combines_ranks_without_replacing_vector_similarity(self):
        vector_results = [
            {
                "document_id": "DOC-A",
                "page_number": 1,
                "chunk_number": 1,
                "similarity": 0.7,
            },
            {
                "document_id": "DOC-B",
                "page_number": 1,
                "chunk_number": 1,
                "similarity": 0.8,
            },
            {
                "document_id": "DOC-C",
                "page_number": 1,
                "chunk_number": 1,
                "similarity": 0.6,
            },
        ]
        keyword_results = [vector_results[1], vector_results[2], vector_results[0]]

        fused = _reciprocal_rank_fusion(vector_results, keyword_results)

        self.assertEqual(
            [result["document_id"] for result in fused],
            ["DOC-B", "DOC-A", "DOC-C"],
        )
        self.assertAlmostEqual(
            fused[0]["rrf_score"],
            1 / 61 + 1 / 62,
        )
        self.assertEqual(fused[0]["similarity"], 0.8)
        self.assertNotIn("rrf_score", vector_results[1])

    def test_bm25_matches_japanese_character_bigrams(self):
        chunks = [
            {
                "document_id": "DOC-001",
                "page_number": 1,
                "chunk_number": 1,
                "content": "従業員100人以下の中小企業におけるDX推進",
            },
            {
                "document_id": "DOC-001",
                "page_number": 2,
                "chunk_number": 1,
                "content": "地球から月までの平均距離",
            },
        ]

        ranked = _bm25_rank("従業員100人以下 中小企業のDX推進", chunks, limit=2)

        self.assertEqual(ranked[0]["page_number"], 1)

    def test_hybrid_search_returns_bm25_hit_below_similarity_threshold(self):
        vector_rows = [
            ("DOC-001", 2, 2, "DX成果の状況に関する説明", 0.461318),
            (
                "DOC-001",
                1,
                2,
                "本稿では日本の中小企業（とくに従業員100人以下）を分析した",
                0.480139,
            ),
        ]
        keyword_rows = [
            ("DOC-001", 2, 2, "DX成果の状況に関する説明", 0.461318),
            (
                "DOC-001",
                1,
                2,
                "本稿では日本の中小企業（とくに従業員100人以下）を分析した",
                0.480139,
            ),
        ]
        cursor = MagicMock()
        cursor.fetchall.side_effect = [vector_rows, keyword_rows]
        connection = MagicMock()
        connection.__enter__.return_value = connection
        connection.cursor.return_value.__enter__.return_value = cursor

        psycopg = types.ModuleType("psycopg")
        psycopg.connect = MagicMock(return_value=connection)
        psycopg.Error = type("PsycopgError", (Exception,), {})
        pgvector = types.ModuleType("pgvector")
        pgvector.__path__ = []
        pgvector.Vector = lambda values: ("vector", tuple(values))
        pgvector_psycopg = types.ModuleType("pgvector.psycopg")
        pgvector_psycopg.register_vector = MagicMock()
        pgvector.psycopg = pgvector_psycopg

        with (
            patch.dict(
                sys.modules,
                {
                    "psycopg": psycopg,
                    "pgvector": pgvector,
                    "pgvector.psycopg": pgvector_psycopg,
                },
            ),
            patch.dict(
                os.environ,
                {
                    "DATABASE_URL": "postgresql://test",
                    "SIMILARITY_THRESHOLD": "0.55",
                },
                clear=True,
            ),
            patch(
                "app.retrieval.search_chunks.get_embeddings",
                return_value=[[0.25, 0.75]],
            ),
        ):
            results = search_chunks_hybrid(
                "本稿で主な分析対象としている中小企業は、従業員何人以下の企業ですか？",
                limit=2,
            )

        self.assertEqual(
            (results[0]["document_id"], results[0]["page_number"], results[0]["chunk_number"]),
            ("DOC-001", 1, 2),
        )
        self.assertAlmostEqual(results[0]["similarity"], 0.519861, places=6)
        self.assertLess(results[0]["similarity"], 0.55)
        self.assertIn("rrf_score", results[0])
        self.assertIn("embedding <=> %s AS distance", cursor.execute.call_args.args[0])

    def test_evaluation_mode_selects_search_function_and_is_reported(self):
        entry = {
            "id": "T-001",
            "question": "query",
            "category": "numeric",
            "expected_doc_id": "DOC-A",
            "expected_pages": [1],
            "should_abstain": False,
        }
        vector_result = {
            "document_id": "DOC-A",
            "page_number": 1,
            "similarity": 0.8,
        }
        with (
            patch(
                "tests.eval_retrieval.search_chunks",
                return_value=[vector_result],
            ) as vector_search,
            patch(
                "tests.eval_retrieval.search_chunks_hybrid",
                return_value=[],
            ) as hybrid_search,
        ):
            vector_report = evaluate_dataset([entry], 5, 0.55, mode="vector")
            hybrid_report = evaluate_dataset([entry], 5, 0.55, mode="hybrid")

        vector_search.assert_called_once_with("query", limit=5)
        hybrid_search.assert_called_once_with("query", limit=5)
        self.assertEqual(vector_report["summary"]["mode"], "vector")
        self.assertEqual(hybrid_report["summary"]["mode"], "hybrid")
        self.assertEqual(vector_report["summary"]["recall_at_5"], 1.0)
        self.assertEqual(hybrid_report["summary"]["recall_at_5"], 0.0)


if __name__ == "__main__":
    unittest.main()
