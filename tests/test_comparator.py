import json
import unittest
from unittest.mock import patch

from app.generation.comparator import compare_documents


CHUNKS = [
    {
        "document_id": "DOC-A",
        "page_number": 2,
        "chunk_number": 1,
        "content": "DX導入の傾向。導入割合の記載。人材課題の記載。",
    },
    {
        "document_id": "DOC-B",
        "page_number": 5,
        "chunk_number": 3,
        "content": "DX導入の傾向。導入割合の記載。資金課題の記載。",
    },
]


def extract_facts_for_document(question, context_parts, source_by_reference):
    source = next(iter(source_by_reference.values()))
    common = {
        "topic": "DX導入傾向",
        "quote": "DX導入の傾向。",
        "reference": "資料1",
        "fact": "DX導入企業が増加している。",
    }
    if source["document_id"] == "DOC-A":
        return [
            common,
            {
                "topic": "導入割合",
                "quote": "導入割合の記載。",
                "reference": "資料1",
                "fact": "導入割合は60%である。",
            },
            {
                "topic": "人材課題",
                "quote": "人材課題の記載。",
                "reference": "資料1",
                "fact": "人材不足が課題である。",
            },
        ]
    return [
        common,
        {
            "topic": "導入割合",
            "quote": "導入割合の記載。",
            "reference": "資料1",
            "fact": "導入割合は40%である。",
        },
        {
            "topic": "資金課題",
            "quote": "資金課題の記載。",
            "reference": "資料1",
            "fact": "資金不足が課題である。",
        },
    ]


class CompareDocumentsTests(unittest.TestCase):
    def test_compares_verified_facts_with_document_sources(self):
        with patch(
            "app.generation.comparator._extract_verified_facts",
            side_effect=extract_facts_for_document,
        ) as extract:
            result = compare_documents("DXの状況は？", CHUNKS)

        self.assertEqual(extract.call_count, 2)
        self.assertEqual(list(result["documents"]), ["DOC-A", "DOC-B"])
        self.assertEqual(len(result["common_points"]), 1)
        self.assertEqual(
            result["common_points"][0]["point"], "DX導入企業が増加している。"
        )
        self.assertEqual(
            [source["document_id"] for source in result["common_points"][0]["sources"]],
            ["DOC-A", "DOC-B"],
        )

        self.assertEqual(len(result["differences"]), 1)
        observations = result["differences"][0]["observations"]
        self.assertEqual(
            [observation["fact"] for observation in observations],
            ["導入割合は60%である。", "導入割合は40%である。"],
        )
        self.assertEqual(
            [observation["sources"][0]["page_number"] for observation in observations],
            [2, 5],
        )
        self.assertEqual(
            [point["document_id"] for point in result["unique_points"]],
            ["DOC-A", "DOC-B"],
        )
        self.assertIn("## 共通点", result["summary_markdown"])
        self.assertIn("## 相違点", result["summary_markdown"])
        self.assertIn("60%", result["summary_markdown"])
        json.dumps(result, ensure_ascii=False)

    def test_document_ids_limit_extraction_to_selected_documents(self):
        with patch(
            "app.generation.comparator._extract_verified_facts",
            return_value=[],
        ) as extract:
            result = compare_documents(
                "DXの状況は？",
                CHUNKS,
                document_ids=["DOC-B", "MISSING"],
            )

        self.assertEqual(list(result["documents"]), ["DOC-B", "MISSING"])
        self.assertEqual(extract.call_count, 1)
        self.assertEqual(result["documents"]["MISSING"]["facts"], [])


if __name__ == "__main__":
    unittest.main()
