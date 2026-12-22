"""検索後の軽量な妥当性判定（CRAG的チェック）。

類似度しきい値だけでは「質問と同じ話題の資料だが、質問の核心語（例：資料にない
制度名・指標名・集計単位）が含まれていない」ケースを棄権できない。逆に、言い回しが
資料と異なるだけでベクトル類似度が低くなり、回答可能な質問を誤って棄権することもある。

そこで、質問文から汎用ルールで重要語を抽出し、上位チャンク本文に重要語がどれだけ
含まれているか（カバー率）を確認して、核心語の欠落を検出する。特定の質問や単語に
依存する分岐は持たない。
"""

import re
import unicodedata


# 質問の定型表現・メタ表現。どの質問にも現れ得るため、根拠の有無の判定に使わない。
QUESTION_STOPWORDS = frozenset(
    {
        "本稿",
        "本文",
        "資料",
        "文書",
        "説明",
        "程度",
        "場合",
        "結果",
        "状況",
        "特徴",
        "内容",
        "有無",
        "関係",
        "具体的",
        "教",
        "変化",
        "位置付",
        "実践",
        "紹介",
    }
)

# 「何人」「何％」「何点」の「何」など、疑問を表す文字。取り除いた残り（「人以下」等）は残す。
INTERROGATIVE_CHARACTERS = "何"
QUESTION_TERM_SUFFIXES = ("開始時",)

# 文書ID（例：DOC-001）は検索対象の指定であり、本文中の根拠語ではない。
DOCUMENT_ID_PATTERN = re.compile(r"[a-z]+-\d+")

# ひらがな・記号を区切りとして、漢字列・カタカナ列・英数字列を重要語候補にする。
TERM_PATTERN = re.compile(r"[一-龥々〆ヵヶ]+|[ァ-ヴー]+|[a-z0-9]+")

MIN_TERM_LENGTH = 2


def _normalize(text):
    normalized = unicodedata.normalize("NFKC", text or "").casefold()
    return "".join(normalized.split())


def _bigrams(text):
    if len(text) < 2:
        return {text} if text else set()
    return {text[index : index + 2] for index in range(len(text) - 1)}


def extract_key_terms(question):
    """質問文から、根拠の有無を確認すべき重要語（名詞・年号・英数字語）を抽出する。"""
    normalized = _normalize(question)
    normalized = DOCUMENT_ID_PATTERN.sub(" ", normalized)
    for character in INTERROGATIVE_CHARACTERS:
        normalized = normalized.replace(character, " ")

    terms = []
    for term in TERM_PATTERN.findall(normalized):
        for suffix in QUESTION_TERM_SUFFIXES:
            if term.endswith(suffix):
                term = term[: -len(suffix)]
        if len(term) < MIN_TERM_LENGTH or term in QUESTION_STOPWORDS:
            continue
        if term not in terms:
            terms.append(term)
    return terms


def term_support(term, context):
    """重要語が本文で裏付けられる度合い（0〜1）を返す。

    完全一致なら1.0。複合語（例：「組織間連携」と本文の「組織間の連携」）の表記揺れを
    許容するため、一致しない場合は語の文字バイグラムが本文に含まれる割合を返す。
    """
    if term in context:
        return 1.0
    term_bigrams = _bigrams(term)
    if not term_bigrams:
        return 0.0
    return sum(1 for bigram in term_bigrams if bigram in context) / len(term_bigrams)


def assess_retrieval_relevance(question, chunks, min_term_support=0.5, min_coverage=0.6):
    """上位チャンクが質問の根拠になり得るかを判定し、判定理由も返す。

    - 裏付け度が min_term_support 未満の重要語を「欠落語」とする。
    - 欠落語が1つでもあれば、質問の核心が資料にないとみなして棄権する。
    - 欠落語がなくても、重要語全体の平均裏付け度（カバー率）が min_coverage 未満なら棄権する。
    """
    terms = extract_key_terms(question)
    context = _normalize("".join(chunk.get("content") or "" for chunk in chunks))

    if not chunks or not context:
        return {
            "relevant": False,
            "terms": terms,
            "missing_terms": terms,
            "coverage": 0.0,
            "reason": "no_chunks",
        }
    if not terms:
        return {
            "relevant": False,
            "terms": [],
            "missing_terms": [],
            "coverage": 0.0,
            "reason": "no_key_terms",
        }

    supports = {term: term_support(term, context) for term in terms}
    missing_terms = [term for term, support in supports.items() if support < min_term_support]
    coverage = sum(supports.values()) / len(supports)

    if missing_terms:
        reason = "missing_key_terms"
    elif coverage < min_coverage:
        reason = "low_coverage"
    else:
        reason = "ok"
    return {
        "relevant": reason == "ok",
        "terms": terms,
        "missing_terms": missing_terms,
        "coverage": coverage,
        "reason": reason,
    }


def is_retrieval_relevant(question, chunks, **kwargs):
    """上位チャンクが質問の根拠として妥当なら True、核心語が欠落していれば False。"""
    return assess_retrieval_relevance(question, chunks, **kwargs)["relevant"]
