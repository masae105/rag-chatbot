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

    def test_ignores_minor_punctuation_differences_when_classifying_common_points(self):
        statements = {
            "DOC-A": (
                "従業員100人以下の中小企業では、「DXに取組む予定はない」が3割強であり、"
                "従業員101人以上の企業と比較して著しく高い。"
            ),
            "DOC-B": (
                "従業員100人以下の中小企業では「DXに取組む予定はない」が3割強であり、"
                "従業員101人以上の企業と比較して著しく高い。"
            ),
        }

        def extract_with_punctuation_variants(
            question, context_parts, source_by_reference
        ):
            document_id = next(iter(source_by_reference.values()))["document_id"]
            statement = statements[document_id]
            return [
                {
                    "topic": "DX取組予定",
                    "quote": statement,
                    "reference": "資料1",
                    "fact": statement,
                }
            ]

        with patch(
            "app.generation.comparator._extract_verified_facts",
            side_effect=extract_with_punctuation_variants,
        ):
            result = compare_documents("DXの取組予定は？", CHUNKS)

        self.assertEqual(len(result["common_points"]), 1)
        self.assertEqual(result["differences"], [])

    def test_common_points_are_not_repeated_in_differences(self):
        shared_a = (
            "2 図表-1で「今後取り組む予定がある」「DXに取り組む予定がない」"
            "および「DXに取り組むかわからない」と回答した企業。"
        )
        shared_b = (
            "2 図表- 1 で「今後取り組む予定がある」 「DX に取り組む予定がない」"
            " および「DX に取り組むかわからない」 と回答した企業。"
        )

        def extract_with_shared_and_distinct_facts(
            question, context_parts, source_by_reference
        ):
            document_id = next(iter(source_by_reference.values()))["document_id"]
            shared = shared_a if document_id == "DOC-A" else shared_b
            distinct = (
                "DOC-A固有の記載。"
                if document_id == "DOC-A"
                else "DOC-B固有の記載。"
            )
            return [
                {
                    "topic": "DX取組予定",
                    "quote": shared,
                    "reference": "資料1",
                    "fact": shared,
                },
                {
                    "topic": "DX取組予定",
                    "quote": distinct,
                    "reference": "資料1",
                    "fact": distinct,
                },
            ]

        with patch(
            "app.generation.comparator._extract_verified_facts",
            side_effect=extract_with_shared_and_distinct_facts,
        ):
            result = compare_documents("DXの取組予定は？", CHUNKS)

        self.assertEqual(len(result["common_points"]), 1)
        observations = result["differences"][0]["observations"]
        self.assertEqual(
            [observation["fact"] for observation in observations],
            ["DOC-A固有の記載。", "DOC-B固有の記載。"],
        )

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
