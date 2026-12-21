import logging
import os

from dotenv import load_dotenv

from app.ingest.embed_chunks import get_embeddings


load_dotenv()


logger = logging.getLogger(__name__)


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
                rows = cursor.fetchall()
    except psycopg.Error as error:
        raise RuntimeError(f"PostgreSQLの類似検索に失敗しました: {error}") from error

    # pgvectorのコサイン距離から、値が大きいほど似ている類似度を求める。
    logger.info(
        "類似度しきい値適用前: 候補数=%d, SIMILARITY_THRESHOLD=%.3f",
        len(rows),
        similarity_threshold,
    )
    results = []
    for rank, (document_id, page_number, chunk_number, content, distance) in enumerate(
        rows, start=1
    ):
        similarity = 1 - distance
        if rank <= 5:
            logger.info(
                "候補%d: document=%s page=%s chunk=%s similarity=%.4f "
                "distance=%.4f 判定=%s",
                rank,
                document_id,
                page_number,
                chunk_number,
                similarity,
                distance,
                "採用" if similarity >= similarity_threshold else "除外",
            )
        if similarity < similarity_threshold:
            continue
        results.append(
            {
                "document_id": document_id,
                "page_number": page_number,
                "chunk_number": chunk_number,
                "content": content,
                "distance": distance,
                "similarity": similarity,
            }
        )
    return results
