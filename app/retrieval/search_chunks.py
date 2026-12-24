import logging
import os
import unicodedata
from collections import Counter
from math import log

from dotenv import load_dotenv

from app.ingest.embed_chunks import get_embeddings


load_dotenv()


logger = logging.getLogger(__name__)


def _chunk_key(chunk):
    return (
        chunk["document_id"],
        chunk["page_number"],
        chunk["chunk_number"],
    )

def _normalize_content(text):
    normalized = unicodedata.normalize("NFKC", text or "")
    return " ".join(normalized.split())


def _deduplicate_by_content(results, limit):
    unique_results = []
    seen_contents = set()
    for result in results:
        key = _normalize_content(result.get("content", ""))
        if key and key in seen_contents:
            continue
        if key:
            seen_contents.add(key)
        unique_results.append(result)
        if len(unique_results) >= limit:
            break
    return unique_results

def _fetch_vector_rows(cursor, query_vector, limit, document_ids):
    if document_ids is None:
        cursor.execute(
            """
            SELECT document_id, page_number, chunk_number, content,
                   embedding <=> %s AS distance
            FROM document_chunks
            ORDER BY embedding <=> %s ASC
            LIMIT %s
            """,
            (query_vector, query_vector, limit),
        )
    elif len(document_ids) == 1:
        cursor.execute(
            """
            SELECT document_id, page_number, chunk_number, content,
                   embedding <=> %s AS distance
            FROM document_chunks
            WHERE document_id = ANY(%s)
            ORDER BY embedding <=> %s ASC
            LIMIT %s
            """,
            (query_vector, document_ids, query_vector, limit),
        )
    else:
        cursor.execute(
            """
            WITH filtered_chunks AS (
                SELECT document_id, page_number, chunk_number, content,
                       embedding <=> %s AS distance
                FROM document_chunks
                WHERE document_id = ANY(%s)
            ),
            ranked_chunks AS (
                SELECT document_id, page_number, chunk_number, content,
                       distance,
                       ROW_NUMBER() OVER (
                           PARTITION BY document_id
                           ORDER BY distance ASC
                       ) AS document_rank
                FROM filtered_chunks
            ),
            balanced_chunks AS (
                SELECT document_id, page_number, chunk_number, content,
                       distance,
                       ROW_NUMBER() OVER (
                           ORDER BY document_rank ASC, distance ASC,
                                    document_id ASC
                       ) AS balanced_rank
                FROM ranked_chunks
            )
            SELECT document_id, page_number, chunk_number, content, distance
            FROM balanced_chunks
            WHERE balanced_rank <= %s
            ORDER BY distance ASC
            """,
            (query_vector, document_ids, limit),
        )
    return cursor.fetchall()


def _vector_result(row):
    document_id, page_number, chunk_number, content, distance = row
    return {
        "document_id": document_id,
        "page_number": page_number,
        "chunk_number": chunk_number,
        "content": content,
        "distance": distance,
        "similarity": 1 - distance,
    }


def _character_ngram_counts(text, n=2):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    characters = "".join(character for character in normalized if character.isalnum())
    if not characters:
        return Counter()
    if len(characters) < n:
        return Counter(characters)
    return Counter(
        characters[index : index + n]
        for index in range(len(characters) - n + 1)
    )


def _bm25_rank(question, chunks, limit, k1=1.5, b=0.75):
    query_terms = _character_ngram_counts(question)
    if not query_terms or not chunks:
        return []

    documents = [
        (chunk, _character_ngram_counts(chunk["content"] or ""))
        for chunk in chunks
    ]
    document_count = len(documents)
    average_length = (
        sum(sum(term_counts.values()) for _, term_counts in documents)
        / document_count
    )
    if average_length == 0:
        return []

    document_frequencies = Counter(
        term
        for term in query_terms
        for _, term_counts in documents
        if term_counts[term] > 0
    )
    scored_chunks = []
    for chunk, term_counts in documents:
        document_length = sum(term_counts.values())
        score = 0.0
        for term in query_terms:
            frequency = term_counts[term]
            if not frequency:
                continue
            frequency_in_documents = document_frequencies[term]
            inverse_document_frequency = log(
                1
                + (document_count - frequency_in_documents + 0.5)
                / (frequency_in_documents + 0.5)
            )
            denominator = frequency + k1 * (
                1 - b + b * document_length / average_length
            )
            score += (
                inverse_document_frequency
                * frequency
                * (k1 + 1)
                / denominator
            )
        if score > 0:
            scored_chunks.append((score, chunk))

    scored_chunks.sort(
        key=lambda item: (
            -item[0],
            str(item[1]["document_id"]),
            item[1]["page_number"],
            item[1]["chunk_number"],
        )
    )
    return [chunk for _, chunk in scored_chunks[:limit]]


def _reciprocal_rank_fusion(vector_results, keyword_results, rrf_k=60):
    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1:
        raise ValueError("rrf_kには1以上の整数を指定してください。")

    fused = {}
    for ranked_results in (vector_results, keyword_results):
        for rank, result in enumerate(ranked_results, start=1):
            key = _chunk_key(result)
            if key not in fused:
                fused[key] = {**result, "rrf_score": 0.0}
            fused[key]["rrf_score"] += 1 / (rrf_k + rank)

    return sorted(
        fused.values(),
        key=lambda result: (
            -result["rrf_score"],
            -result["similarity"],
            str(result["document_id"]),
            result["page_number"],
            result["chunk_number"],
        ),
    )


def list_document_ids():
    """DBに登録された資料IDを返し、DBを利用できない場合は空リストを返す。"""
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        logger.warning("資料ID一覧を取得できません。DATABASE_URLが未設定です。")
        return []

    try:
        import psycopg
    except ImportError as error:
        logger.warning("資料ID一覧を取得できません。psycopgが利用できません: %s", error)
        return []

    try:
        with psycopg.connect(database_url) as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT DISTINCT document_id
                    FROM document_chunks
                    WHERE document_id IS NOT NULL
                    ORDER BY document_id ASC
                    """
                )
                rows = cursor.fetchall()
    except psycopg.Error as error:
        logger.warning(
            "資料ID一覧を取得できませんでした（%s）。",
            type(error).__name__,
        )
        return []

    return [
        row[0]
        for row in rows
        if row and isinstance(row[0], str)
    ]


def search_chunks(question, limit=5, document_ids: list[str] | None = None):
    """質問に近いチャンクを検索し、距離と類似度を含む辞書のリストで返す。"""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("質問文には空でない文字列を指定してください。")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limitには1以上の整数を指定してください。")
    if document_ids is not None and (
        not isinstance(document_ids, list)
        or not all(isinstance(document_id, str) for document_id in document_ids)
    ):
        raise ValueError("document_idsには文字列のリストを指定してください。")
    if document_ids == []:
        return []

    similarity_threshold = float(os.environ.get("SIMILARITY_THRESHOLD", "0.55"))
    if not -1 <= similarity_threshold <= 1:
        raise ValueError("SIMILARITY_THRESHOLDには-1から1の数値を指定してください。")

    # 取り込み時と同じ関数で質問文をベクトルに変換する。
    query_embedding = get_embeddings([question])[0]

    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError(
            "PostgreSQLに接続できません。環境変数DATABASE_URLを設定してください。"
        )

    try:
        import psycopg
        from pgvector import Vector
        from pgvector.psycopg import register_vector
    except ImportError as error:
        raise RuntimeError(
            "PostgreSQL検索に必要なライブラリがありません。"
            "requirements.txtの依存関係を、実行中のPython環境にインストールしてください。"
        ) from error

    # Pythonの数値リストではなく、pgvectorがPostgreSQLのvector型として扱う値にする。
    query_vector = Vector(query_embedding)

    try:
        # 接続コンテキストを抜けると、接続とトランザクションが終了する。
        with psycopg.connect(database_url) as connection:
            register_vector(connection)
            with connection.cursor() as cursor:
                rows = _fetch_vector_rows(
                    cursor, query_vector, limit, document_ids
                )
    except psycopg.Error as error:
        raise RuntimeError(f"PostgreSQLの類似検索に失敗しました: {error}") from error

    # pgvectorのコサイン距離から、値が大きいほど似ている類似度を求める。
    logger.info(
        "類似度しきい値適用前: 候補数=%d, SIMILARITY_THRESHOLD=%.3f",
        len(rows),
        similarity_threshold,
    )
    results = []
    for rank, row in enumerate(rows, start=1):
        result = _vector_result(row)
        similarity = result["similarity"]
        if rank <= 5:
            logger.info(
                "候補%d: document=%s page=%s chunk=%s similarity=%.4f "
                "distance=%.4f 判定=%s",
                rank,
                result["document_id"],
                result["page_number"],
                result["chunk_number"],
                similarity,
                result["distance"],
                "採用" if similarity >= similarity_threshold else "除外",
            )
        if similarity < similarity_threshold:
            continue
        results.append(result)
    return results


def search_chunks_hybrid(
    question,
    limit=5,
    document_ids: list[str] | None = None,
    rrf_k=60,
):
    """しきい値で候補を除外せず、ベクトル検索と文字バイグラムBM25をRRFで統合する。"""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("質問文には空でない文字列を指定してください。")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("limitには1以上の整数を指定してください。")
    if document_ids is not None and (
        not isinstance(document_ids, list)
        or not all(isinstance(document_id, str) for document_id in document_ids)
    ):
        raise ValueError("document_idsには文字列のリストを指定してください。")
    if isinstance(rrf_k, bool) or not isinstance(rrf_k, int) or rrf_k < 1:
        raise ValueError("rrf_kには1以上の整数を指定してください。")
    if document_ids == []:
        return []

    candidate_k = max(limit * 4, 20)
    query_embedding = get_embeddings([question])[0]
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError(
            "PostgreSQLに接続できません。環境変数DATABASE_URLを設定してください。"
        )

    try:
        import psycopg
        from pgvector import Vector
        from pgvector.psycopg import register_vector
    except ImportError as error:
        raise RuntimeError(
            "PostgreSQL検索に必要なライブラリがありません。"
            "requirements.txtの依存関係を、実行中のPython環境にインストールしてください。"
        ) from error

    query_vector = Vector(query_embedding)
    try:
        with psycopg.connect(database_url) as connection:
            register_vector(connection)
            with connection.cursor() as cursor:
                vector_rows = _fetch_vector_rows(
                    cursor, query_vector, candidate_k, document_ids
                )
                if document_ids is None:
                    cursor.execute(
                        """
                        SELECT document_id, page_number, chunk_number, content,
                               embedding <=> %s AS distance
                        FROM document_chunks
                        """,
                        (query_vector,),
                    )
                else:
                    cursor.execute(
                        """
                        SELECT document_id, page_number, chunk_number, content,
                               embedding <=> %s AS distance
                        FROM document_chunks
                        WHERE document_id = ANY(%s)
                        """,
                        (query_vector, document_ids),
                    )
                keyword_rows = cursor.fetchall()
    except psycopg.Error as error:
        raise RuntimeError(
            f"PostgreSQLのハイブリッド検索に失敗しました: {error}"
        ) from error

    vector_results = [_vector_result(row) for row in vector_rows]
    keyword_documents = [_vector_result(row) for row in keyword_rows]
    keyword_results = _bm25_rank(question, keyword_documents, candidate_k)
    fused_results = _reciprocal_rank_fusion(
        vector_results, keyword_results, rrf_k=rrf_k
    )

    return _deduplicate_by_content(fused_results, limit)
