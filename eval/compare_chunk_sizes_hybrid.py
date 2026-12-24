from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import requests

# リポジトリルートを import パスに追加
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.retrieval.search_chunks import (
    _bm25_rank,
    _deduplicate_by_content,
    _reciprocal_rank_fusion,
)

# 比較するチャンク設定（約20%オーバーラップ）
CONFIGS = [
    {"chunk_size": 300, "overlap": 60},
    {"chunk_size": 500, "overlap": 100},
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_documents(docs_dir: Path) -> list[dict[str, str]]:
    """docs_dir 配下の .txt / .md / .pdf を読み込む。"""
    docs: list[dict[str, str]] = []
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        text = ""
        if suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
        elif suffix == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(str(path))
            pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(pages)
        else:
            continue

        text = text.strip()
        if text:
            docs.append({"doc_id": path.stem, "filename": path.name, "text": text})
    return docs


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    step = chunk_size - overlap
    chunks: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break
        start += step
    return chunks


def embed_texts(
    texts: list[str],
    ollama_url: str,
    model: str,
    batch_size: int = 32,
) -> np.ndarray:
    all_vecs: list[list[float]] = []
    url_embed = f"{ollama_url.rstrip('/')}/api/embed"
    url_legacy = f"{ollama_url.rstrip('/')}/api/embeddings"

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = requests.post(
            url_embed,
            json={"model": model, "input": batch},
            timeout=120,
        )
        if resp.status_code == 404:
            for t in batch:
                r = requests.post(
                    url_legacy,
                    json={"model": model, "prompt": t},
                    timeout=120,
                )
                r.raise_for_status()
                all_vecs.append(r.json()["embedding"])
        else:
            resp.raise_for_status()
            all_vecs.extend(resp.json()["embeddings"])

    return np.array(all_vecs, dtype=np.float32)


def cosine_sim_matrix(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
    d = doc_vecs / (np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-12)
    return d @ q


def is_relevant(chunk: dict[str, Any], question: dict[str, Any]) -> bool:
    doc_id = str(chunk["document_id"]).lower()
    filename = str(chunk["filename"]).lower()
    text = str(chunk["content"]).lower()

    expected_docs: list[str] = []
    for key in ("expected_doc_ids", "expected_docs", "sources"):
        val = question.get(key)
        if isinstance(val, list):
            expected_docs.extend(str(v).lower() for v in val)
    for key in ("expected_doc_id", "doc_id", "source"):
        val = question.get(key)
        if isinstance(val, str) and val.strip():
            expected_docs.append(val.strip().lower())

    if expected_docs:
        if any(e in doc_id or e in filename for e in expected_docs):
            return True

    keywords = question.get("expected_keywords") or question.get("keywords") or []
    if isinstance(keywords, list) and keywords:
        if any(str(kw).lower() in text for kw in keywords if str(kw).strip()):
            return True

    return False


def calc_metrics(
    ranked_lists: list[list[dict[str, Any]]],
    questions: list[dict[str, Any]],
) -> tuple[float, float]:
    hits = 0
    mrr_sum = 0.0
    for results, q in zip(ranked_lists, questions):
        found_rank = None
        for rank, ch in enumerate(results, start=1):
            if is_relevant(ch, q):
                found_rank = rank
                break
        if found_rank is not None:
            hits += 1
            mrr_sum += 1.0 / found_rank
    total = len(questions)
    return (
        round(hits / total, 4) if total else 0.0,
        round(mrr_sum / total, 4) if total else 0.0,
    )


def evaluate_config(
    documents: list[dict[str, str]],
    dev_questions: list[dict[str, Any]],
    chunk_size: int,
    overlap: int,
    ollama_url: str,
    model: str,
    top_k: int = 5,
    rrf_k: int = 60,
) -> dict[str, Any]:
    chunks: list[dict[str, Any]] = []
    for doc in documents:
        for idx, ch in enumerate(
            split_text(doc["text"], chunk_size=chunk_size, overlap=overlap),
            start=1,
        ):
            chunks.append(
                {
                    "document_id": doc["doc_id"],
                    "filename": doc["filename"],
                    "page_number": 1,
                    "chunk_number": idx,
                    "content": ch,
                }
            )

    print(
        f"\n[chunk_size={chunk_size}, overlap={overlap}] "
        f"チャンク数: {len(chunks)} を埋め込み中..."
    )
    doc_vecs = embed_texts(
        [c["content"] for c in chunks], ollama_url=ollama_url, model=model
    )

    target_questions = [
        q
        for q in dev_questions
        if str(q.get("category", "")).lower() != "out_of_scope"
    ]
    q_texts = [str(q.get("question") or q.get("query") or "") for q in target_questions]
    q_vecs = embed_texts(q_texts, ollama_url=ollama_url, model=model)

    candidate_k = max(top_k * 4, 20)
    vector_top_lists: list[list[dict[str, Any]]] = []
    hybrid_top_lists: list[list[dict[str, Any]]] = []

    for q_text, q_vec in zip(q_texts, q_vecs):
        scores = cosine_sim_matrix(q_vec, doc_vecs)
        all_with_sim = [
            {**c, "distance": float(1.0 - s), "similarity": float(s)}
            for c, s in zip(chunks, scores)
        ]

        # ベクトル検索のみ
        sorted_vec = sorted(all_with_sim, key=lambda x: -x["similarity"])
        vector_top_lists.append(_deduplicate_by_content(sorted_vec, top_k))

        # ハイブリッド検索（本番と同じ BM25 + RRF + 重複除去）
        vec_candidates = sorted_vec[:candidate_k]
        kw_candidates = _bm25_rank(q_text, all_with_sim, candidate_k)
        fused = _reciprocal_rank_fusion(vec_candidates, kw_candidates, rrf_k=rrf_k)
        hybrid_top_lists.append(_deduplicate_by_content(fused, top_k))

    vec_recall, vec_mrr = calc_metrics(vector_top_lists, target_questions)
    hyb_recall, hyb_mrr = calc_metrics(hybrid_top_lists, target_questions)

    return {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "num_chunks": len(chunks),
        "num_questions": len(target_questions),
        "vector_recall_at_5": vec_recall,
        "vector_mrr": vec_mrr,
        "hybrid_recall_at_5": hyb_recall,
        "hybrid_mrr": hyb_mrr,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="本番DBを変更せず、vector vs hybrid でチャンクサイズ(300/500)を比較する"
    )
    parser.add_argument("--docs-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--dev-file", type=Path, default=Path("docs/evaluations/dev_questions.jsonl")
    )
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen3-embedding:0.6b")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument(
        "--out", type=Path, default=Path("eval/chunk_size_comparison_hybrid.json")
    )
    args = parser.parse_args()

    documents = load_documents(args.docs_dir)
    dev_questions = load_jsonl(args.dev_file)
    print(f"読み込み資料数: {len(documents)} / dev質問数: {len(dev_questions)}")

    results: list[dict[str, Any]] = []
    for cfg in CONFIGS:
        results.append(
            evaluate_config(
                documents=documents,
                dev_questions=dev_questions,
                chunk_size=cfg["chunk_size"],
                overlap=cfg["overlap"],
                ollama_url=args.ollama_url,
                model=args.model,
                top_k=args.top_k,
                rrf_k=args.rrf_k,
            )
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n=== 比較結果（Markdown表そのままコピー用） ===")
    print(
        "| チャンクサイズ | 重複文字数 | 総チャンク数 | Vector Recall@5 | Vector MRR | Hybrid Recall@5 | Hybrid MRR |"
    )
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for r in results:
        print(
            f"| {r['chunk_size']}文字 | {r['overlap']}文字 | {r['num_chunks']} | "
            f"{r['vector_recall_at_5']:.3f} | {r['vector_mrr']:.3f} | "
            f"{r['hybrid_recall_at_5']:.3f} | {r['hybrid_mrr']:.3f} |"
        )
    print(f"\n結果を保存しました: {args.out}")


if __name__ == "__main__":
    main()