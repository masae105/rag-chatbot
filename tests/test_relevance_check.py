import unittest
from unittest.mock import patch

from app.retrieval.relevance_check import (
    assess_retrieval_relevance,
    extract_key_terms,
    is_retrieval_relevant,
)
from tests.eval_retrieval import evaluate_dataset


class RetrievalRelevanceTests(unittest.TestCase):
    def test_key_terms_exclude_question_boilerplate_and_document_ids(self):
        terms = extract_key_terms(
            "本稿のDOC-001で、2023年の中小企業DX推進指標は何点ですか？"
        )

        self.assertIn("2023", terms)
        self.assertIn("中小企業", terms)
        self.assertIn("dx", terms)
        self.assertIn("推進指標", terms)
        self.assertNotIn("本稿", terms)
        self.assertNotIn("doc", terms)
        self.assertNotIn("何", terms)

    def test_key_terms_exclude_generic_presence_question_expression(self):
        terms = extract_key_terms("専門部署の有無を説明してください。")

        self.assertNotIn("有無", terms)
        self.assertIn("専門部署", terms)

    def test_relevant_paraphrase_passes_with_supporting_content(self):
        question = "本稿で主な分析対象としている中小企業は、従業員何人以下の企業ですか？"
        chunks = [
            {
                "content": (
                    "本稿では日本の中小企業（とくに従業員100人以下）における"
                    "DXの取組を分析した。分析対象のサンプル数は小さい。"
                )
            }
        ]

        assessment = assess_retrieval_relevance(question, chunks)

        self.assertTrue(assessment["relevant"])
        self.assertEqual(assessment["missing_terms"], [])

    def test_question_without_extractable_terms_is_not_assumed_relevant(self):
        assessment = assess_retrieval_relevance(
            "何ですか？",
            [{"content": "DX推進についての資料"}],
        )

        self.assertFalse(assessment["relevant"])
        self.assertEqual(assessment["reason"], "no_key_terms")

    def test_shared_topic_does_not_cover_missing_answer_specific_terms(self):
        cases = [
            (
                "従業員100人以下の中小企業でDX推進補助金を受給した割合は？",
                "従業員100人以下の中小企業では、DXの取組割合を分析した。",
            ),
            (
                "2023年度のDX推進指標について、中小企業の平均スコアは何点ですか？",
                "従業員100人以下の中小企業について、2023年度のDX推進指標を紹介する。",
            ),
            (
                "中小企業のDX取組率を都道府県別に比較すると、どこが最も高いですか？",
                "中小企業のDX取組率は従業員規模ごとに分析した。",
            ),
        ]

        for question, content in cases:
            with self.subTest(question=question):
                self.assertFalse(
                    is_retrieval_relevant(question, [{"content": content}])
                )

    def test_evaluation_compares_threshold_and_crag_abstention(self):
        answerable_question = (
            "本稿で主な分析対象としている中小企業は、従業員何人以下の企業ですか？"
        )
        answerable_entry = {
            "id": "answerable-example",
            "question": answerable_question,
            "category": "definition",
            "expected_doc_id": "DOC-001",
            "expected_pages": [1],
            "should_abstain": False,
        }
        answerable_chunk = {
            "document_id": "DOC-001",
            "page_number": 1,
            "chunk_number": 2,
            "content": (
                "日本の中小企業（とくに従業員100人以下）を分析した。"
                "分析対象のサンプル数は小さい。"
            ),
            "similarity": 0.519861,
        }
        out_of_scope_entry = {
            "id": "out-of-scope-example",
            "question": "従業員100人以下の中小企業でDX推進補助金を受給した割合は？",
            "category": "out_of_scope",
            "expected_doc_id": None,
            "expected_pages": [],
            "should_abstain": True,
        }
        out_of_scope_chunk = {
            "document_id": "DOC-001",
            "page_number": 1,
            "chunk_number": 3,
            "content": "従業員100人以下の中小企業では、DXの取組割合を分析した。",
            "similarity": 0.7,
        }

        with patch(
            "tests.eval_retrieval.search_chunks_hybrid",
            side_effect=[
                [answerable_chunk],
                [answerable_chunk],
                [out_of_scope_chunk],
            ],
        ):
            threshold_report = evaluate_dataset(
                [answerable_entry],
                5,
                0.55,
                mode="hybrid",
                abstention_mode="threshold",
            )
            crag_report = evaluate_dataset(
                [answerable_entry, out_of_scope_entry],
                5,
                0.55,
                mode="hybrid",
                abstention_mode="crag",
            )

        self.assertEqual(
            threshold_report["summary"]["false_abstention_rate"],
            1.0,
        )
        self.assertEqual(
            crag_report["summary"]["false_abstention_rate"],
            0.0,
        )
        self.assertEqual(crag_report["summary"]["abstention_accuracy"], 1.0)
        self.assertEqual(crag_report["summary"]["abstention_mode"], "crag")


if __name__ == "__main__":
    unittest.main()
