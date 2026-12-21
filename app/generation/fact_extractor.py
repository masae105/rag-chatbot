import json
import logging
import os
from urllib.request import Request, urlopen

from .citation_matcher import _is_valid_citation, _resolve_verbatim_quote
from .verifier import _has_unsupported_numbers


logger = logging.getLogger("app.generation.generate_answer")


API_URL = "http://localhost:11434/api/generate"


MODEL = "qwen2.5:3b-instruct"


FACTS_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "quote": {"type": "string"},
                    "reference": {"type": "string"},
                    "fact": {"type": "string"},
                },
                "required": ["topic", "quote", "reference", "fact"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["facts"],
    "additionalProperties": False,
}


def _call_ollama(prompt, response_format):
    """OllamaにJSON形式の回答を1回要求する。"""
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "format": response_format,
        "options": {"temperature": 0},
    }
    request = Request(
        API_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urlopen(
            request, timeout=float(os.environ.get("OLLAMA_TIMEOUT", "180"))
        ) as response:
            response_data = json.loads(response.read().decode("utf-8"))
    except (OSError, TimeoutError, UnicodeDecodeError, json.JSONDecodeError) as error:
        logger.exception("Ollamaへのリクエストに失敗しました。")
        raise RuntimeError("Ollamaへのリクエストに失敗しました。") from error

    if not isinstance(response_data, dict) or not isinstance(
        response_data.get("response"), str
    ):
        raise RuntimeError("OllamaからJSON形式の回答を取得できませんでした。")
    return response_data["response"]


def _extract_verified_facts(question, context_parts, source_by_reference):
    """第1段階：質問に関係する事実と引用を抽出し、Python側で検証して返す。"""
    prompt = (
        "【質問】に答えるために必要な事実と原文の引用を、提示された【資料本文】から抽出してください。\n"
        "質問文と各資料の内容を照らし合わせ、質問に直接関係する以下の観点を必要に応じて別々の要素として漏れなく抽出してください。\n"
        "1. 対象範囲・分類条件・比較の前提（調査対象の規模や比較区分の説明文など）\n"
        "2. 具体的な数値・割合・比較結果（質問で問われている項目の数値・割合・倍率や比較対象との差など）\n"
        "3. 定性的な結論・傾向（差が大きい・差は小さい・関係は顕著ではない・平均を上回るなどの結論や傾向）\n"
        "質問に複数の観点や比較項目が含まれる場合は、質問を観点ごとに分解し、それぞれについて独立したFactを抽出してください。一つの観点を抽出できても、ほかの観点の抽出を省略してはいけません。\n"
        "資料本文全体を確認し、関連情報が複数のチャンクに分かれている場合は、それぞれのチャンクから必要なFactを抽出してください。\n"
        "各Factのtopic、quote、factは必ず同じ観点の内容にしてください。異なる観点の情報や数値を一つのFactに混在させないでください。\n"
        "数値や割合をfactに記載する場合は、その数値が実際に記載されている原文をquoteとして選択してください。数値の根拠が書かれていないチャンクを引用元にせず、比較条件や対象範囲が別のチャンクにある場合は必要に応じて別々のFactとして抽出してください。\n"
        "「関係は顕著ではなかった」「実施割合が高かった」「明確な差が見られなかった」など、数値がなくても質問に関係する定性的な結論や傾向を抽出してください。\n"
        "quoteには、資料本文に存在する意味の完結した文を文頭から文末まで一字一句そのまま引用してください。文の途中から引用を開始したり、文の途中で終了したりしないでください。\n"
        "複数の文が必要な場合は、質問に必要な各文をそれぞれ原文どおりに含めてください。\n"
        "quoteに含まれる数値、割合、単位、記号、表記は原文のまま維持してください。例えば、原文の「2割」を「20%」に変換してはいけません。factでも原文に記載された数値や単位の表現を維持し、独自の数値変換を行わないでください。\n"
        "質問に答えるために必要な結論、条件、比較対象、数値などがquoteに含まれるようにしてください。長い文章から引用する場合も必要な情報を省略せず、質問と関係のない説明まで無理に引用する必要はありません。\n"
        "図表タイトルや節見出しだけを根拠（quote）として抽出しないでください。\n"
        "数値を問われた場合は具体的な数値が書かれている本文を、定性的な違いや特徴・結論を問われた場合はその内容が書かれている本文をquoteとして抽出してください。\n"
        "各要素では、まず質問に応じた観点（topic）を指定し、次に根拠となる本文（quote）を資料本文から文頭から文末まで一字一句そのまま抜き出し、そのquoteが含まれる資料番号（reference）を必ず「資料1」のように角括弧なしで指定し、最後にquoteに基づく事実（fact）を記述してください。\n"
        "quoteに書かれていない数値や別の観点の数値をfactに含めてはいけません。\n"
        "JSON出力例：\n"
        "{\n"
        '  "facts": [\n'
        "    {\n"
        '      "topic": "質問の観点",\n'
        '      "quote": "資料本文からの原文引用",\n'
        '      "reference": "該当する資料番号",\n'
        '      "fact": "原文に基づく事実"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "質問に関係する根拠が資料本文にまったくない場合のみ、factsを空配列にしてください。\n\n"
        "【資料本文】\n"
        + "\n\n".join(context_parts)
        + f"\n\n【質問】\n{question.strip()}"
    )

    from .generate_answer import FACTS_RESPONSE_SCHEMA, _call_ollama

    raw_response = _call_ollama(prompt, FACTS_RESPONSE_SCHEMA)
    try:
        response = json.loads(raw_response)
    except json.JSONDecodeError:
        logger.warning("第1段階の応答がJSONではないため採用しません。")
        return []

    facts = response.get("facts") if isinstance(response, dict) else None
    if not isinstance(facts, list):
        logger.warning("第1段階の応答にfacts配列がないため採用しません。")
        return []

    logger.info("LLMが返した生のFact件数: %d", len(facts))
    verified_facts = []
    for index, item in enumerate(facts, start=1):
        if not isinstance(item, dict):
            logger.info(
                "生Fact %dをスキップ: 要素が辞書ではありません (value=%r)",
                index,
                item,
            )
            continue
        logger.info(
            "生Fact %d: topic=%r, reference=%r, quote=%r, fact=%r",
            index,
            item.get("topic"),
            item.get("reference"),
            item.get("quote"),
            item.get("fact"),
        )
        logger.info("生Fact %d: 要素形式の検証を通過", index)
        topic = item.get("topic")
        reference = item.get("reference")
        quote = item.get("quote")
        fact = item.get("fact")
        if not isinstance(topic, str) or not topic.strip():
            logger.info("生Fact %dをスキップ: topicが空、または文字列ではありません", index)
            continue
        logger.info("生Fact %d: topicの検証を通過", index)
        reference, quote = _resolve_verbatim_quote(
            reference, topic, quote, fact, source_by_reference, question
        )
        logger.info(
            "生Fact %d: 引用補正後 reference=%r, quote=%r",
            index,
            reference,
            quote,
        )
        if not _is_valid_citation(reference, quote, source_by_reference):
            logger.info(
                "生Fact %dをスキップ: referenceまたはquoteが資料本文の引用として無効です",
                index,
            )
            continue
        logger.info("生Fact %d: reference/quoteの検証を通過", index)

        verified_fact = None
        if isinstance(fact, str) and fact.strip():
            if _has_unsupported_numbers(fact, quote):
                logger.info(
                    "生Fact %d: factに引用にない数値があるためfact=Noneとし、Factレコードは保持します",
                    index,
                )
            else:
                verified_fact = fact.strip()
                logger.info("生Fact %d: factの数値チェックを通過", index)
        elif isinstance(fact, str):
            logger.info("生Fact %d: factが空のためfact=Noneとして保持します", index)
        else:
            logger.info(
                "生Fact %d: factが文字列ではないためfact=Noneとして保持します",
                index,
            )

        verified_facts.append(
            {
                "topic": topic.strip(),
                "reference": reference,
                "quote": quote.strip(),
                "fact": verified_fact,
            }
        )
        logger.info("生Fact %d: 検証済みFactとして追加 (fact=%r)", index, verified_fact)

    logger.info("検証後のFact件数: %d", len(verified_facts))
    return verified_facts
