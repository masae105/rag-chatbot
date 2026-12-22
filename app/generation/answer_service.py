import logging

from app.generation.generate_answer import generate_answer
from app.retrieval.relevance_check import assess_retrieval_relevance


logger = logging.getLogger(__name__)

NO_RELEVANT_CONTEXT_ANSWER = "関連する資料が見つかりませんでした。"


def generate_answer_with_relevance(question, chunks):
    """根拠が十分な場合だけ回答を生成し、判定情報も返す。"""
    relevance = assess_retrieval_relevance(question, chunks)
    logger.info(
        "CRAG判定: relevant=%s reason=%s coverage=%.3f missing_terms=%d",
        relevance["relevant"],
        relevance["reason"],
        relevance["coverage"],
        len(relevance["missing_terms"]),
    )
    if not relevance["relevant"]:
        return {
            "answer": NO_RELEVANT_CONTEXT_ANSWER,
            "sources": [],
            "abstained": True,
            "relevance": relevance,
        }

    result = generate_answer(question, chunks)
    return {
        **result,
        "abstained": False,
        "relevance": relevance,
    }
