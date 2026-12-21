import json
import unittest
from unittest.mock import Mock, patch

from app.generation.report_builder import (
    build_management_report,
    decompose_business_issue,
)


class ReportBuilderTests(unittest.TestCase):
    def test_generic_and_template_issue_decomposition_returns_five_queries(self):
        generic = decompose_business_issue("省力化投資の効果を知りたい")
        templated = decompose_business_issue(
            "", template_key="subsidies_support"
        )

        self.assertEqual(len(generic), 5)
        self.assertEqual(
            generic[0],
            "省力化投資の効果の現状・導入状況と最近の推移",
        )
        self.assertTrue(all("知りたい" not in query for query in generic))
        organized = decompose_business_issue("生成AIの活用を整理したい。")
        self.assertEqual(
            organized[0],
            "生成AIの活用の現状・導入状況と最近の推移",
        )
        self.assertEqual(len(templated), 5)
        self.assertTrue(all("補助金・支援策" in query for query in templated))

    def test_report_continues_after_query_timeout_and_transient_error(self):
        chunks = [{"document_id": "DOC-001", "content": "根拠文。"}]
        comparison = {
            "documents": {},
            "common_points": [],
            "differences": [],
            "unique_points": [],
        }

        timeout_error = RuntimeError("Ollama request failed")
        timeout_error.__cause__ = TimeoutError("timed out")
        search_fn = Mock(return_value=chunks)
        comparator_fn = Mock(
            side_effect=[timeout_error, RuntimeError("temporary error"), comparison]
        )

        report = build_management_report(
            "課題",
            ["論点1", "論点2", "論点3"],
            search_fn,
            comparator_fn=comparator_fn,
        )

        self.assertEqual(
            [section["status"] for section in report["sections"]],
            ["timeout", "error", "found"],
        )
        self.assertEqual(comparator_fn.call_count, 3)
        self.assertIn("取得失敗（タイムアウト）", report["report_markdown"])
        self.assertIn("取得失敗（一時エラー）", report["report_markdown"])

    def test_report_compares_found_queries_and_marks_missing_evidence(self):
        source = {
            "document_id": "DOC-001",
            "reference": "資料1",
            "page_number": 4,
            "chunk_number": 2,
        }
        comparison = {
            "documents": {
                "DOC-001": {
                    "summary": "DX導入企業が増加している。",
                    "facts": [
                        {
                            "topic": "DX導入",
                            "fact": "DX導入企業が増加している。",
                            "quote": "DX導入企業が増加している。",
                            "sources": [source],
                        }
                    ],
                }
            },
            "common_points": [],
            "differences": [],
            "unique_points": [
                {
                    "document_id": "DOC-001",
                    "topic": "DX導入",
                    "point": "DX導入企業が増加している。",
                    "sources": [source],
                }
            ],
            "summary_markdown": "比較結果",
        }
        chunks = [{"document_id": "DOC-001", "content": "根拠文。"}]
        search_fn = Mock(side_effect=[chunks, []])
        comparator_fn = Mock(return_value=comparison)

        report = build_management_report(
            "DX推進",
            ["DXの導入状況", "省力化の状況"],
            search_fn,
            document_ids=["DOC-001"],
            comparator_fn=comparator_fn,
        )

        self.assertEqual(report["issue"], "DX推進")
        self.assertEqual(
            [section["status"] for section in report["sections"]],
            ["found", "not_found"],
        )
        self.assertEqual(report["sections"][1]["message"], "資料に記載なし（要別途調査）")
        search_fn.assert_any_call("DXの導入状況", document_ids=["DOC-001"])
        search_fn.assert_any_call("省力化の状況", document_ids=["DOC-001"])
        comparator_fn.assert_called_once_with(
            "DXの導入状況",
            chunks,
            document_ids=["DOC-001"],
        )
        markdown = report["report_markdown"]
        for heading in (
            "エグゼクティブサマリー",
            "論点別の整理と比較表",
            "根拠不足・要確認事項",
            "出典一覧",
        ):
            self.assertIn(heading, markdown)
        self.assertIn("資料に記載なし（要別途調査）", markdown)
        self.assertIn("DOC-001（資料1, p.4, chunk 2）", markdown)
        json.dumps(report, ensure_ascii=False)

    def test_default_comparator_is_used_when_no_function_is_passed(self):
        chunks = [{"document_id": "DOC-001", "content": "根拠文。"}]
        comparison = {
            "documents": {},
            "common_points": [],
            "differences": [],
            "unique_points": [],
        }
        with (
            patch(
                "app.generation.report_builder.compare_documents",
                return_value=comparison,
            ) as comparator,
            patch(
                "app.generation.report_builder._collect_comparison_sources",
                return_value=[],
            ),
        ):
            build_management_report("DX推進", ["DX導入状況"], lambda *_args, **_kwargs: chunks)

        comparator.assert_called_once_with(
            "DX導入状況",
            chunks,
            document_ids=None,
        )


if __name__ == "__main__":
    unittest.main()
