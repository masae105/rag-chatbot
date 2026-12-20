import re
import unicodedata


def _normalize_for_evidence_match(text):
    """NFKC正規化し、空白だけを除いて原文引用を照合する。"""
    normalized = unicodedata.normalize("NFKC", text)
    return "".join(normalized.split())


def _is_valid_citation(reference, quote, source_by_reference):
    """referenceが検索結果に存在し、quoteが原文に一致するか検証する。"""
    if not isinstance(reference, str) or not isinstance(quote, str) or not quote.strip():
        return False
    source = source_by_reference.get(reference)
    if not source:
        return False
    normalized_quote = _normalize_for_evidence_match(quote)
    normalized_content = _normalize_for_evidence_match(source["content"])
    if not normalized_quote or normalized_quote not in normalized_content:
        from .generate_answer import logger

        logger.info("原文に存在しない引用を除外します: %s", reference)
        return False
    return True


def _extract_content_terms(text):
    """テキストから照合用の内容語（漢字2文字以上・カタカナ2文字以上・英数字2文字以上）を抽出する。"""
    if not isinstance(text, str) or not text.strip():
        return []
    cleaned = re.sub(r"\[?資料\d+\]?", " ", text)
    terms = re.findall(r"[一-龥]{2,}|[ァ-ヴー]{2,}|[A-Za-z0-9]{2,}", cleaned)
    stopwords = {"資料", "企業", "場合", "割合", "状況", "結果", "関係", "違い", "について", "それぞれ"}
    seen = []
    for t in terms:
        nt = _normalize_for_evidence_match(t)
        if nt and t not in stopwords and nt not in seen:
            seen.append(nt)
    return seen


def _candidate_sentences_from_chunk(chunk_text):
    """チャンク原文から、図表・節見出しを除いた完全文（および逆接後半の独立節）の候補リストを返す。"""
    from .verifier import PREDICATE_ENDING_PATTERN, _is_heading_only_quote

    if not isinstance(chunk_text, str) or not chunk_text.strip():
        return []
    candidates = []
    text_blocks = []
    current_lines = []
    for raw_line in chunk_text.splitlines():
        line = raw_line.strip()
        if not line or _is_heading_only_quote(line):
            if current_lines:
                text_blocks.append("\n".join(current_lines))
                current_lines = []
            continue
        current_lines.append(line)
    if current_lines:
        text_blocks.append("\n".join(current_lines))

    for text_block in text_blocks:
        for sent in re.split(r"(?<=[。！？!?])", text_block):
            sent = sent.strip()
            if not sent or _is_heading_only_quote(sent):
                continue
            if not (sent.endswith("。") or PREDICATE_ENDING_PATTERN.search(sent)):
                continue
            if sent not in candidates:
                candidates.append(sent)
            if "が、" in sent:
                _, tail = sent.split("が、", 1)
                tail = tail.strip()
                if tail and len(tail) >= 15 and tail not in candidates:
                    candidates.append(tail)
    return candidates


def _resolve_verbatim_quote(
    reference, topic, quote, fact, source_by_reference, question=""
):
    """Stage1の出力から、検証条件を満たす場合のみチャンク内の正確な原文文（(ref, quote)）を特定する。"""
    from .verifier import (
        NEGATION_DEGREE_MARKERS,
        NEGATION_DEGREE_VARIANTS,
        _clean_quote_for_baseline,
        _extract_fact_markers,
        _has_unsupported_numbers,
        _is_scale_dx_initiative_trend_quote,
    )

    raw_refs = re.findall(r"資料\d+", f"{reference or ''} {quote or ''}")
    ref_candidates = []
    for r in raw_refs:
        if r in source_by_reference and r not in ref_candidates:
            ref_candidates.append(r)
    if not ref_candidates:
        return reference, ""

    cleaned_quote = _clean_quote_for_baseline(quote) if isinstance(quote, str) else ""
    norm_quote = _normalize_for_evidence_match(cleaned_quote)
    norm_quote_loose = re.sub(r"(?<=」)[、，](?=「)", "", norm_quote)
    has_fact = isinstance(fact, str) and bool(fact.strip())
    cleaned_fact = _clean_quote_for_baseline(fact) if has_fact else ""
    fact_neg_markers = [
        m for m in NEGATION_DEGREE_MARKERS if m in cleaned_fact
    ]

    question_terms = _extract_content_terms(question)
    topic_terms = _extract_content_terms(topic)
    fact_terms = _extract_content_terms(fact)
    quote_terms = _extract_content_terms(cleaned_quote)

    # 段階A: LLMのquote内にチャンクの原文候補文が正確に含まれている場合（連続する複数文も保持）
    if norm_quote_loose:
        for ref in ref_candidates:
            chunk_text = source_by_reference[ref].get("content", "")
            full_sents = [
                cand
                for cand in _candidate_sentences_from_chunk(chunk_text)
                if _normalize_for_evidence_match(cand) in norm_quote_loose
                or re.sub(r"(?<=」)[、，](?=「)", "", _normalize_for_evidence_match(cand))
                in norm_quote_loose
            ]
            filtered_sents = []
            for s in full_sents:
                ns = _normalize_for_evidence_match(s)
                if any(
                    ns != _normalize_for_evidence_match(other)
                    and ns in _normalize_for_evidence_match(other)
                    for other in full_sents
                ):
                    continue
                qh = sum(1 for t in question_terms if t in ns)
                th = sum(1 for t in topic_terms if t in ns)
                fh = sum(1 for t in fact_terms if t in ns)
                if qh < 1 and (th + fh) < 2:
                    continue
                if (qh + th + fh) < 2:
                    continue
                markers = _extract_fact_markers(s)
                has_substance = bool(
                    markers["condition_number_sets"]
                    or markers["negation_or_degree"]
                    or markers["modality"]
                    or markers["causality"]
                    or _is_scale_dx_initiative_trend_quote(s)
                    or (fact_terms and (fh / len(fact_terms)) >= 0.7)
                )
                if not has_substance:
                    continue
                filtered_sents.append(s)

            if filtered_sents:
                combined = "".join(filtered_sents)
                if _is_valid_citation(ref, combined, source_by_reference):
                    norm_comb = _normalize_for_evidence_match(combined)
                    neg_ok = not any(
                        not any(
                            _normalize_for_evidence_match(v) in norm_comb
                            for v in NEGATION_DEGREE_VARIANTS.get(neg, (neg,))
                        )
                        for neg in fact_neg_markers
                    )
                    if neg_ok:
                        return ref, combined

    # 段階B: LLMがquoteを要約・省略した場合、fact_terms（70%以上かつ2語以上）でチャンク内の単一原文文を特定
    best_match = None
    best_score = None

    for ref in ref_candidates:
        chunk_text = source_by_reference[ref].get("content", "")
        for cand in _candidate_sentences_from_chunk(chunk_text):
            if not _is_valid_citation(ref, cand, source_by_reference):
                continue

            # 1. factに数値がある場合、その数値がすべて候補文に存在することを必須とする
            if has_fact and _has_unsupported_numbers(fact, cand):
                continue

            norm_cand = _normalize_for_evidence_match(cand)

            # 1b. factに否定・程度・結論表現がある場合、候補文にも同義表現が存在することを必須とする
            if any(
                not any(
                    _normalize_for_evidence_match(v) in norm_cand
                    for v in NEGATION_DEGREE_VARIANTS.get(neg, (neg,))
                )
                for neg in fact_neg_markers
            ):
                continue

            # 2. topicとfactの主要な内容語が候補文で裏付けられることを確認する
            topic_hits = sum(1 for t in topic_terms if t in norm_cand)
            fact_hits = sum(1 for t in fact_terms if t in norm_cand)
            quote_hits = sum(1 for t in quote_terms if t in norm_cand)

            # factがある場合はfactの主要語が70%以上、かつ2語以上（1語のみなら1語）一致すること
            if fact_terms:
                min_fact_hits = 1 if len(fact_terms) == 1 else 2
                if fact_hits < min_fact_hits or (fact_hits / len(fact_terms)) < 0.7:
                    continue
            # topicとfact/quoteの合計でも裏付けが不十分な場合は不採用
            if (topic_hits + fact_hits) < 2 and (topic_hits + quote_hits) < 2:
                continue

            # 3. 必須条件を満たした候補の中で一致スコアを算出する（同点時は短い候補を優先）
            score = (fact_hits, topic_hits, -len(norm_cand))

            if best_score is None or score > best_score:
                best_score = score
                best_match = (ref, cand)

    if best_match is not None:
        return best_match
    return reference, ""
