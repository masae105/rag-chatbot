import unittest
from unittest.mock import patch

from app.generation.answer_service import (
    NO_RELEVANT_CONTEXT_ANSWER,
    generate_answer_with_relevance,
)


class AnswerServiceTests(unittest.TestCase):
    def test_empty_retrieval_abstains_without_generating_answer(self):
        with patch(
            "app.generation.answer_service.generate_answer"
        ) as generate_answer:
            result = generate_answer_with_relevance("質問", [])

        generate_answer.assert_not_called()
        self.assertTrue(result["abstained"])
        self.assertEqual(result["answer"], NO_RELEVANT_CONTEXT_ANSWER)
        self.assertEqual(result["relevance"]["reason"], "no_chunks")

    def test_irrelevant_retrieval_abstains_without_generating_answer(self):
        question = "DX推進補助金の申請期限はいつですか？"
        chunks = [{"content": "中小企業のDX取組状況を分析した。"}]

        with patch(
            "app.generation.answer_service.generate_answer"
        ) as generate_answer:
            result = generate_answer_with_relevance(question, chunks)

        generate_answer.assert_not_called()
        self.assertTrue(result["abstained"])
        self.assertEqual(result["answer"], NO_RELEVANT_CONTEXT_ANSWER)
        self.assertTrue(
            any("補助金" in term for term in result["relevance"]["missing_terms"])
        )

    def test_relevant_retrieval_generates_answer(self):
        question = "DX推進の状況は？"
        chunks = [{"content": "資料ではDX推進の状況を説明している。"}]
        generated = {"answer": "回答", "sources": []}

        with patch(
            "app.generation.answer_service.generate_answer",
            return_value=generated,
        ) as generate_answer:
            result = generate_answer_with_relevance(question, chunks)

        generate_answer.assert_called_once_with(question, chunks)
        self.assertFalse(result["abstained"])
        self.assertEqual(result["answer"], "回答")
        self.assertTrue(result["relevance"]["relevant"])


if __name__ == "__main__":
    unittest.main()
