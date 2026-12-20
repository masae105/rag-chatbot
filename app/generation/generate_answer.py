import json
import logging
from urllib.request import Request, urlopen

from .citation_matcher import (
    _candidate_sentences_from_chunk,
    _extract_content_terms,
    _is_valid_citation,
    _normalize_for_evidence_match,
    _resolve_verbatim_quote,
)
from .verifier import (
    CAUSALITY_MARKERS,
    CAUSALITY_VARIANTS,
    DEMONSTRATIVE_SUBJECT_PATTERN,
    HEADING_LINE_PATTERN,
    META_REFUSAL_PHRASES,
    MIDDLE_COMPARISON_PATTERN,
    MIDDLE_INNER_SUBJECT_PATTERN,
    MODALITY_MARKERS,
    MODALITY_VARIANTS,
    MULTIPLIER_CLAUSE_PATTERN,
    NEGATION_DEGREE_MARKERS,
    NEGATION_DEGREE_VARIANTS,
    NOISE_NUMBER_SPAN_PATTERN,
    NO_SOURCE_ANSWER,
    NUMBER_TOKEN_PATTERN,
    PREDICATE_ENDING_PATTERN,
    SUBJECT_CORE_PREFIX_PATTERN,
    SUBJECT_CORE_SUFFIX_PATTERN,
    SUBJECT_VALUE_CLAUSE_PATTERN,
    VALUE_EXPRESSION_PATTERN,
    _are_condition_number_sets_verified,
    _build_fallback_from_chunks,
    _build_skeleton_claim,
    _clean_quote_for_baseline,
    _comparisons_match,
    _extract_fact_markers,
    _extract_subject_core,
    _format_claim,
    _group_complementary_facts,
    _has_three_dx_categories,
    _has_unsupported_numbers,
    _is_heading_only_quote,
    _is_meta_refusal_text,
    _is_only_figure_or_analysis_intro,
    _is_question_and_evidence_composite_term,
    _is_scale_dx_initiative_trend_quote,
    _is_three_category_scope_quote,
    _is_verified_llm_claim,
    _subjects_match,
)
from .fact_extractor import (
    API_URL,
    FACTS_RESPONSE_SCHEMA,
    MODEL,
    _call_ollama,
    _extract_verified_facts,
)

logger = logging.getLogger(__name__)

ANSWER_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "text": {"type": "string"},
    },
    "required": ["text"],
    "additionalProperties": False,
}


def _generate_answer_from_facts(question, verified_facts, source_by_reference):
    """第2段階：検証済みFactを回答文に整え、出典はPython側で付与する。"""
    usable_facts = [
        item
        for item in verified_facts
        if isinstance(item, dict)
        and isinstance(item.get("fact"), str)
        and item["fact"].strip()
        and not _is_heading_only_quote(item.get("quote"))
    ]
    if not usable_facts:
        return _build_fallback_from_chunks(source_by_reference)

    fact_groups = _group_complementary_facts(usable_facts, question)
    skeletons = []
    for group in fact_groups:
        skel = _build_skeleton_claim(group)
        if skel:
            skeletons.append((skel, group))

    answer_claims = []
    used_references = []
    for skel, group in skeletons:
        evidence_parts = [
            f"原文引用: {item['quote']}\n事実: {item['fact']}" for item in group
        ]
        prompt = (
            "【質問】に対する回答文を、提示された1つの検証済みFactグループだけに基づいて"
            "自然な日本語で1つ作成してください。\n"
            "引用や出典情報は出力せず、JSONのtextだけを返してください。"
            "根拠にない情報・数値を追加せず、対象と数値の対応、否定・程度・推量・因果・"
            "逆接を含む重要な意味や結論を省略・変更しないでください。\n"
            '出力形式: {"text": "回答文"}\n\n'
            "【検証済みFactグループ】\n"
            + "\n\n".join(evidence_parts)
            + f"\n\n【質問】\n{question.strip()}"
        )

        formatted_claim = skel["formatted_claim"]
        try:
            raw_response = _call_ollama(prompt, ANSWER_RESPONSE_SCHEMA)
        except RuntimeError:
            logger.warning("第2段階の応答を取得できないためPython基準回答を採用します。")
        else:
            try:
                response = json.loads(raw_response)
            except json.JSONDecodeError:
                logger.warning("第2段階の応答がJSONではないためPython基準回答を採用します。")
            else:
                text = response.get("text") if isinstance(response, dict) else None
                if isinstance(text, str) and _is_verified_llm_claim(
                    text, skel["quotes"], question, skel
                ):
                    formatted_claim = _format_claim(text, skel["references"])
                else:
                    logger.info(
                        "LLM整形文が品質基準を満たさないためPython基準回答を採用します"
                    )

        if not formatted_claim:
            continue
        if formatted_claim not in answer_claims:
            answer_claims.append(formatted_claim)
        for reference in skel["references"]:
            if reference not in used_references:
                used_references.append(reference)

    if not answer_claims:
        return {"answer": NO_SOURCE_ANSWER, "sources": []}

    sources = [
        {
            "reference": reference,
            "document_id": source_by_reference[reference]["document_id"],
            "page_number": source_by_reference[reference]["page_number"],
            "chunk_number": source_by_reference[reference].get("chunk_number"),
        }
        for reference in used_references
    ]
    return {"answer": "\n".join(answer_claims), "sources": sources}


def generate_answer(question, chunks):
    """検索チャンクから回答を生成し、原文引用を検証して返す。"""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("質問文には空でない文字列を指定してください。")
    if not isinstance(chunks, list):
        raise ValueError("chunksには資料辞書のリストを指定してください。")

    source_by_reference = {}
    context_parts = []
    for index, chunk in enumerate(chunks, start=1):
        if not isinstance(chunk, dict):
            continue
        content = chunk.get("content")
        if not isinstance(content, str) or not content.strip():
            continue

        reference = f"資料{index}"
        source_by_reference[reference] = {
            "reference": reference,
            "document_id": chunk.get("document_id"),
            "page_number": chunk.get("page_number"),
            "chunk_number": chunk.get("chunk_number"),
            "content": content,
        }
        context_parts.append(f"[{reference}]\n{content.strip()}")

    if not context_parts:
        return {"answer": NO_SOURCE_ANSWER, "sources": []}

    try:
        logger.info("Stage1に渡すcontext_parts件数: %d", len(context_parts))
        for index, (context_part, source) in enumerate(
            zip(context_parts, source_by_reference.values()), start=1
        ):
            logger.info(
                "Stage1 context_part %d: document_id=%s, page_number=%s, "
                "chunk_number=%s, content=%s",
                index,
                source.get("document_id"),
                source.get("page_number"),
                source.get("chunk_number"),
                context_part,
            )
        verified_facts = _extract_verified_facts(
            question, context_parts, source_by_reference
        )
        logger.info("Stage1で検証されたFact件数: %d", len(verified_facts))
        for index, item in enumerate(verified_facts, start=1):
            logger.info(
                "Stage1検証済みFact %d: topic=%s, reference=%s, fact=%s, quote=%s",
                index,
                item.get("topic"),
                item.get("reference"),
                item.get("fact"),
                item.get("quote"),
            )
        if not verified_facts:
            return _build_fallback_from_chunks(source_by_reference)
        return _generate_answer_from_facts(
            question, verified_facts, source_by_reference
        )
    except RuntimeError:
        return {
            "answer": "回答の生成に失敗しました。もう一度お試しください。",
            "sources": [],
        }
