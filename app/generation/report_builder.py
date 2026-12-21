from .comparator import compare_documents


_TEMPLATES = {
    "dx_current_state": {
        "title": "DX推進",
        "topics": [
            "導入状況・活用分野・最近の推移",
            "推進上の課題・導入を妨げる要因",
            "業務効率・生産性などの成果と指標",
            "企業規模・業種による取組状況や成果の違い",
            "活用できる公的支援策・相談窓口",
        ],
        "aliases": ("DX推進の現状把握", "dx"),
    },
    "human_resources_efficiency": {
        "title": "人材確保・省力化",
        "topics": [
            "採用・定着の状況と人材不足の傾向",
            "必要な技能・人材育成や能力開発の取組",
            "省力化・自動化設備やデジタル技術の導入状況",
            "省力化による生産性・労働時間などの効果",
            "人材確保や省力化に活用できる支援策",
        ],
        "aliases": ("人材確保・省力化", "human_resources"),
    },
    "subsidies_support": {
        "title": "補助金・支援策",
        "topics": [
            "製造業や中小企業が利用できる国・自治体の制度",
            "対象者・対象事業・対象経費などの主な要件",
            "補助上限額・補助率・申請時期などの条件",
            "申請手続・必要書類・審査で確認すべき事項",
            "採択事例・相談窓口・併用可能な支援策",
        ],
        "aliases": ("補助金・支援策", "subsidies"),
    },
}
_TEMPLATE_KEYS = {
    alias: key
    for key, template in _TEMPLATES.items()
    for alias in (key, *template["aliases"])
}
REPORT_TEMPLATES = {
    template["title"]: key for key, template in _TEMPLATES.items()
}
_GENERIC_TOPICS = (
    "現状・導入状況と最近の推移",
    "主な課題・実施を妨げる要因",
    "取組による成果・効果とその指標",
    "企業規模・業種・地域などの条件による違い",
    "活用できる公的支援策・具体的な事例",
)
_ISSUE_ENDINGS = (
    "を整理したい",
    "について知りたい",
    "について調べたい",
    "を知りたい",
    "を調査したい",
    "を把握したい",
    "を確認したい",
    "を調べたい",
    "を分析したい",
)
_NOT_FOUND_MESSAGE = "資料に記載なし（要別途調査）"
_TIMEOUT_MESSAGE = "取得失敗（タイムアウト）"
_ERROR_MESSAGE = "取得失敗（一時エラー）"


def _is_timeout_error(error):
    current_error = error
    while current_error is not None:
        if isinstance(current_error, TimeoutError):
            return True
        current_error = current_error.__cause__ or current_error.__context__
    return False


def _failed_section(query, error):
    is_timeout = _is_timeout_error(error)
    return {
        "sub_query": query,
        "status": "timeout" if is_timeout else "error",
        "message": _TIMEOUT_MESSAGE if is_timeout else _ERROR_MESSAGE,
        "comparison": None,
        "sources": [],
    }


def decompose_business_issue(
    issue: str, template_key: str | None = None
) -> list[str]:
    """経営課題を、検索に使える3〜5個の具体的な調査論点に分解する。"""
    if not isinstance(issue, str):
        raise ValueError("issueには文字列を指定してください。")
    normalized_issue = issue.strip()
    issue_without_punctuation = normalized_issue.rstrip(" 。？！?！")
    for ending in _ISSUE_ENDINGS:
        if issue_without_punctuation.endswith(ending):
            normalized_issue = issue_without_punctuation[: -len(ending)].rstrip(
                " 。？！?！"
            )
            break
    if template_key is not None and not isinstance(template_key, str):
        raise ValueError("template_keyには文字列またはNoneを指定してください。")

    resolved_key = template_key
    if resolved_key is None and normalized_issue in _TEMPLATE_KEYS:
        resolved_key = normalized_issue
    if resolved_key is not None:
        resolved_key = _TEMPLATE_KEYS.get(resolved_key)
        if resolved_key is None:
            raise ValueError(f"未対応のtemplate_keyです: {template_key}")
        template = _TEMPLATES[resolved_key]
        context = normalized_issue
        if not context or context in _TEMPLATE_KEYS:
            context = template["title"]
        return [f"{context}：{topic}" for topic in template["topics"]]

    if not normalized_issue:
        raise ValueError("issueには空でない文字列を指定してください。")
    return [f"{normalized_issue}の{topic}" for topic in _GENERIC_TOPICS]


def _source_key(source):
    return (
        source.get("document_id"),
        source.get("reference"),
        source.get("page_number"),
        source.get("chunk_number"),
    )


def _append_sources(sources, seen_sources, candidates):
    for source in candidates:
        if not isinstance(source, dict):
            continue
        source_key = _source_key(source)
        if source_key in seen_sources:
            continue
        seen_sources.add(source_key)
        sources.append(source)


def _collect_comparison_sources(comparison):
    sources = []
    seen_sources = set()
    documents = comparison.get("documents", {})
    if isinstance(documents, dict):
        for document in documents.values():
            if not isinstance(document, dict):
                continue
            for fact in document.get("facts", []):
                if not isinstance(fact, dict):
                    continue
                _append_sources(sources, seen_sources, fact.get("sources", []))
    for point in comparison.get("common_points", []):
        if isinstance(point, dict):
            _append_sources(sources, seen_sources, point.get("sources", []))
    for difference in comparison.get("differences", []):
        if not isinstance(difference, dict):
            continue
        for observation in difference.get("observations", []):
            if isinstance(observation, dict):
                _append_sources(
                    sources,
                    seen_sources,
                    observation.get("sources", []),
                )
    for point in comparison.get("unique_points", []):
        if isinstance(point, dict):
            _append_sources(sources, seen_sources, point.get("sources", []))
    return sources


def _format_source(source):
    details = [str(source.get("reference", "出典"))]
    if source.get("page_number") is not None:
        details.append(f"p.{source['page_number']}")
    if source.get("chunk_number") is not None:
        details.append(f"chunk {source['chunk_number']}")
    return f"{source.get('document_id', '資料')}（{', '.join(details)}）"


def _markdown_cell(value):
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\r\n", "<br>").replace("\n", "<br>")


def _append_comparison(lines, comparison):
    documents = comparison.get("documents", {})
    table_rows = []
    if isinstance(documents, dict):
        for document_id, document in documents.items():
            if not isinstance(document, dict):
                continue
            for fact in document.get("facts", []):
                if not isinstance(fact, dict):
                    continue
                statement = fact.get("fact") or fact.get("quote", "")
                sources = fact.get("sources", [])
                table_rows.append(
                    (
                        document_id,
                        fact.get("topic", ""),
                        statement,
                        fact.get("quote", ""),
                        _format_source_list(sources),
                    )
                )

    if table_rows:
        lines.extend(
            [
                "| 資料ID | 論点 | Fact | 引用 | 出典 |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for row in table_rows:
            lines.append("| " + " | ".join(_markdown_cell(value) for value in row) + " |")
    else:
        lines.append("検証済みFactは抽出されませんでした。")

    common_points = comparison.get("common_points", [])
    lines.append("**共通点**")
    if common_points:
        for point in common_points:
            lines.append(
                f"- {_markdown_cell(point.get('topic', ''))}: "
                f"{_markdown_cell(point.get('point', ''))}"
                f"（出典: {_format_source_list(point.get('sources', []))}）"
            )
    else:
        lines.append("- 確認できませんでした。")

    differences = comparison.get("differences", [])
    lines.append("**相違点**")
    if differences:
        for difference in differences:
            lines.append(f"- {_markdown_cell(difference.get('topic', ''))}")
            for observation in difference.get("observations", []):
                statement = observation.get("fact") or observation.get("quote", "")
                lines.append(
                    f"  - {_markdown_cell(observation.get('document_id', ''))}: "
                    f"{_markdown_cell(statement)}"
                    f"（出典: {_format_source_list(observation.get('sources', []))}）"
                )
    else:
        lines.append("- 確認できませんでした。")

    unique_points = comparison.get("unique_points", [])
    lines.append("**固有点**")
    if unique_points:
        for point in unique_points:
            lines.append(
                f"- {_markdown_cell(point.get('document_id', ''))} / "
                f"{_markdown_cell(point.get('topic', ''))}: "
                f"{_markdown_cell(point.get('point', ''))}"
                f"（出典: {_format_source_list(point.get('sources', []))}）"
            )
    else:
        lines.append("- 確認できませんでした。")


def _format_source_list(sources):
    return "、".join(
        _format_source(source) for source in sources if isinstance(source, dict)
    )


def _build_report_markdown(issue, sections):
    found_sections = [section for section in sections if section["status"] == "found"]
    missing_sections = [
        section for section in sections if section["status"] == "not_found"
    ]
    failed_sections = [
        section for section in sections if section["status"] in {"timeout", "error"}
    ]
    common_count = sum(
        len(section["comparison"].get("common_points", []))
        for section in found_sections
    )
    difference_count = sum(
        len(section["comparison"].get("differences", []))
        for section in found_sections
    )
    unique_count = sum(
        len(section["comparison"].get("unique_points", []))
        for section in found_sections
    )
    lines = [
        "# 経営課題レポート",
        "",
        "## エグゼクティブサマリー",
        f"- 経営課題: {_markdown_cell(issue.strip())}",
        f"- 調査論点: {len(sections)}件中、根拠チャンクあり {len(found_sections)}件、"
        f"なし {len(missing_sections)}件、取得失敗 {len(failed_sections)}件",
        f"- 抽出した比較結果: 共通点 {common_count}件、相違点 {difference_count}件、"
        f"固有点 {unique_count}件",
        "",
        "## 論点別の整理と比較表",
    ]

    for index, section in enumerate(sections, start=1):
        lines.extend(
            [
                "",
                f"### {index}. {_markdown_cell(section['sub_query'])}",
                f"- ステータス: `{section['status']}`",
            ]
        )
        if section["status"] == "not_found":
            lines.append(f"- {_NOT_FOUND_MESSAGE}")
        elif section["status"] in {"timeout", "error"}:
            lines.append(f"- {section['message']}")
        else:
            _append_comparison(lines, section["comparison"])

    lines.extend(["", "## 根拠不足・要確認事項"])
    unresolved_sections = missing_sections + failed_sections
    if unresolved_sections:
        for section in unresolved_sections:
            message = section.get("message", _NOT_FOUND_MESSAGE)
            lines.append(f"- {_markdown_cell(section['sub_query'])}: {message}")
    else:
        lines.append("- 検索対象の論点で、根拠チャンクが見つからない項目はありません。")

    sources = []
    seen_sources = set()
    for section in found_sections:
        for source in section["sources"]:
            key = _source_key(source)
            if key not in seen_sources:
                seen_sources.add(key)
                sources.append(source)
    lines.extend(["", "## 出典一覧"])
    if sources:
        for source in sources:
            lines.append(f"- {_format_source(source)}")
    else:
        lines.append("- 検証済みFactに紐づく出典はありません。")
    return "\n".join(lines)


def build_management_report(
    issue: str,
    sub_queries: list[str],
    search_fn,
    document_ids: list[str] | None = None,
    comparator_fn=None,
) -> dict:
    """各調査論点を検索・比較し、出典付きの経営課題レポートを構築する。"""
    if not isinstance(issue, str) or not issue.strip():
        raise ValueError("issueには空でない文字列を指定してください。")
    if not isinstance(sub_queries, list) or not all(
        isinstance(query, str) and query.strip() for query in sub_queries
    ):
        raise ValueError("sub_queriesには空でない文字列のリストを指定してください。")
    if not callable(search_fn):
        raise ValueError("search_fnには呼び出し可能な関数を指定してください。")
    if comparator_fn is None:
        comparator_fn = compare_documents
    if not callable(comparator_fn):
        raise ValueError("comparator_fnには呼び出し可能な関数を指定してください。")

    sections = []
    for query in sub_queries:
        try:
            chunks = search_fn(query, document_ids=document_ids)
        except (OSError, RuntimeError) as error:
            sections.append(_failed_section(query, error))
            continue
        if not isinstance(chunks, list):
            raise RuntimeError(f"検索結果がリストではありません: {query}")
        if not chunks:
            sections.append(
                {
                    "sub_query": query,
                    "status": "not_found",
                    "message": _NOT_FOUND_MESSAGE,
                    "comparison": None,
                    "sources": [],
                }
            )
            continue

        try:
            comparison = comparator_fn(
                query,
                chunks,
                document_ids=document_ids,
            )
        except (OSError, RuntimeError) as error:
            sections.append(_failed_section(query, error))
            continue
        if not isinstance(comparison, dict):
            raise RuntimeError(f"資料比較の結果が辞書ではありません: {query}")
        sections.append(
            {
                "sub_query": query,
                "status": "found",
                "comparison": comparison,
                "sources": _collect_comparison_sources(comparison),
            }
        )

    return {
        "issue": issue,
        "sub_queries": list(sub_queries),
        "sections": sections,
        "report_markdown": _build_report_markdown(issue, sections),
    }
