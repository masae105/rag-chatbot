import re

from .citation_matcher import _normalize_for_evidence_match
from .fact_extractor import _extract_verified_facts


def _normalize_comparison_text(text):
    """比較判定用に空白・軽微な句読点の揺れを吸収する。"""
    normalized = _normalize_for_evidence_match(text)
    return re.sub(r"[、。,.]", "", normalized)


def _fact_statement(fact_record):
    fact = fact_record.get("fact")
    if isinstance(fact, str) and fact.strip():
        return fact.strip()
    return fact_record["quote"].strip()


def _format_source(source):
    location = [source["reference"]]
    if source.get("page_number") is not None:
        location.append(f"p.{source['page_number']}")
    if source.get("chunk_number") is not None:
        location.append(f"chunk {source['chunk_number']}")
    return f"{source['document_id']} ({', '.join(location)})"


def _format_sources(sources):
    return "、".join(_format_source(source) for source in sources)


def _build_summary_markdown(question, documents, common_points, differences, unique_points):
    lines = [f"# 資料比較: {question.strip()}", "", "## 資料別要約"]
    for document_id, document in documents.items():
        lines.extend([f"### {document_id}", f"- 要約: {document['summary']}"])
        for fact in document["facts"]:
            lines.append(
                f"  - {fact['topic']}: {_fact_statement(fact)}"
                f"（引用: 「{fact['quote']}」; 出典: {_format_sources(fact['sources'])}）"
            )

    lines.extend(["", "## 共通点"])
    if common_points:
        for point in common_points:
            lines.append(
                f"- **{point['topic']}**: {point['point']}"
                f"（出典: {_format_sources(point['sources'])}）"
            )
    else:
        lines.append("- 共通点は確認できませんでした。")

    lines.extend(["", "## 相違点"])
    if differences:
        for difference in differences:
            lines.append(f"- **{difference['topic']}**")
            for observation in difference["observations"]:
                lines.append(
                    f"  - {observation['document_id']}: "
                    f"{_fact_statement(observation)}"
                    f"（出典: {_format_sources(observation['sources'])}）"
                )
    else:
        lines.append("- 相違点は確認できませんでした。")

    lines.extend(["", "## 資料固有の記載"])
    if unique_points:
        for point in unique_points:
            lines.append(
                f"- **{point['document_id']} / {point['topic']}**: {point['point']}"
                f"（出典: {_format_sources(point['sources'])}）"
            )
    else:
        lines.append("- 資料固有の記載は確認できませんでした。")
    return "\n".join(lines)


def compare_documents(
    question: str, chunks: list[dict], document_ids: list[str] | None = None
) -> dict:
    """資料ごとにFactを検証し、共通点・相違点・固有点をまとめる。"""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("質問文には空でない文字列を指定してください。")
    if not isinstance(chunks, list):
        raise ValueError("chunksには資料辞書のリストを指定してください。")
    if document_ids is not None and (
        not isinstance(document_ids, list)
        or not all(isinstance(document_id, str) and document_id for document_id in document_ids)
    ):
        raise ValueError("document_idsには空でない文字列のリストを指定してください。")

    selected_ids = list(dict.fromkeys(document_ids)) if document_ids is not None else None
    grouped_chunks = {document_id: [] for document_id in selected_ids or []}
    for index, chunk in enumerate(chunks, start=1):
        if not isinstance(chunk, dict):
            raise ValueError(f"{index}件目のchunkは辞書ではありません。")
        document_id = chunk.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError(f"{index}件目のchunkに有効なdocument_idがありません。")
        content = chunk.get("content")
        if not isinstance(content, str):
            raise ValueError(f"{index}件目のchunkに文字列のcontentがありません。")
        if not content.strip():
            continue
        if selected_ids is not None and document_id not in selected_ids:
            continue
        grouped_chunks.setdefault(document_id, []).append(chunk)

    documents = {}
    topic_records = {}
    for document_id, document_chunks in grouped_chunks.items():
        source_by_reference = {}
        context_parts = []
        for index, chunk in enumerate(document_chunks, start=1):
            reference = f"資料{index}"
            source_by_reference[reference] = {
                "reference": reference,
                "document_id": document_id,
                "page_number": chunk.get("page_number"),
                "chunk_number": chunk.get("chunk_number"),
                "content": chunk["content"],
            }
            context_parts.append(f"[{reference}]\n{chunk['content'].strip()}")

        extracted_facts = (
            _extract_verified_facts(question, context_parts, source_by_reference)
            if document_chunks
            else []
        )
        if not isinstance(extracted_facts, list):
            raise RuntimeError(
                f"{document_id}のFact抽出結果がリストではありません。"
            )

        facts = []
        fact_indices = {}
        for extracted_fact in extracted_facts:
            if not isinstance(extracted_fact, dict):
                raise RuntimeError(f"{document_id}のFactが辞書ではありません。")
            topic = extracted_fact.get("topic")
            quote = extracted_fact.get("quote")
            reference = extracted_fact.get("reference")
            fact = extracted_fact.get("fact")
            if (
                not isinstance(topic, str)
                or not topic.strip()
                or not isinstance(quote, str)
                or not quote.strip()
                or not isinstance(reference, str)
                or reference not in source_by_reference
                or (fact is not None and not isinstance(fact, str))
            ):
                raise RuntimeError(f"{document_id}のFactに必要な根拠情報がありません。")

            record = {
                "topic": topic.strip(),
                "fact": fact.strip() if isinstance(fact, str) else None,
                "quote": quote.strip(),
                "sources": [
                    {
                        key: value
                        for key, value in source_by_reference[reference].items()
                        if key != "content"
                    }
                ],
            }
            topic_key = _normalize_comparison_text(record["topic"])
            statement_key = _normalize_comparison_text(_fact_statement(record))
            record_key = (topic_key, statement_key)
            if record_key in fact_indices:
                existing = facts[fact_indices[record_key]]
                for source in record["sources"]:
                    if source not in existing["sources"]:
                        existing["sources"].append(source)
                continue
            fact_indices[record_key] = len(facts)
            facts.append(record)
            topic_records.setdefault(topic_key, []).append(
                {"document_id": document_id, "record": record}
            )

        summary = "；".join(_fact_statement(fact) for fact in facts)
        documents[document_id] = {
            "summary": summary or "検証済みFactは抽出されませんでした。",
            "facts": facts,
        }

    common_points = []
    differences = []
    unique_points = []
    for entries in topic_records.values():
        topic = entries[0]["record"]["topic"]
        document_ids_for_topic = list(
            dict.fromkeys(entry["document_id"] for entry in entries)
        )
        statements = {}
        for entry in entries:
            statement = _fact_statement(entry["record"])
            statement_key = _normalize_comparison_text(statement)
            statements.setdefault(statement_key, []).append(entry)

        if len(document_ids_for_topic) == 1:
            for statement_entries in statements.values():
                entry = statement_entries[0]
                unique_points.append(
                    {
                        "document_id": entry["document_id"],
                        "topic": topic,
                        "point": _fact_statement(entry["record"]),
                        "sources": entry["record"]["sources"],
                    }
                )
            continue

        common_statement_keys = set()
        for statement_key, statement_entries in statements.items():
            source_document_ids = list(
                dict.fromkeys(entry["document_id"] for entry in statement_entries)
            )
            if len(source_document_ids) > 1:
                common_statement_keys.add(statement_key)
                sources = []
                for entry in statement_entries:
                    for source in entry["record"]["sources"]:
                        if source not in sources:
                            sources.append(source)
                common_points.append(
                    {
                        "topic": topic,
                        "point": _fact_statement(statement_entries[0]["record"]),
                        "sources": sources,
                    }
                )

        if len(statements) > 1:
            difference_entries = [
                entry
                for entry in entries
                if _normalize_comparison_text(_fact_statement(entry["record"]))
                not in common_statement_keys
            ]
            if not difference_entries:
                continue
            differences.append(
                {
                    "topic": topic,
                    "observations": [
                        {
                            "document_id": entry["document_id"],
                            "fact": entry["record"]["fact"],
                            "quote": entry["record"]["quote"],
                            "sources": entry["record"]["sources"],
                        }
                        for entry in difference_entries
                    ],
                }
            )

    summary_markdown = _build_summary_markdown(
        question, documents, common_points, differences, unique_points
    )
    return {
        "documents": documents,
        "common_points": common_points,
        "differences": differences,
        "unique_points": unique_points,
        "summary_markdown": summary_markdown,
    }
