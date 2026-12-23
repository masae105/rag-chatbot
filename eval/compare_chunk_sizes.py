from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import requests


# 比較するチャンク設定（約20%オーバーラップ）
CONFIGS = [
    {"chunk_size": 300, "overlap": 60},
    {"chunk_size": 500, "overlap": 100},
    {"chunk_size": 800, "overlap": 160},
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
    """docs_dir 配下の .txt / .md / .pdf を読み込む"""
    docs: list[dict[str, str]] = []
    for path in sorted(docs_dir.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        text = ""
        if suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
        elif suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                print(f"[WARN] pypdf がないためスキップ: {path}")
                continue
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
    """文字数ベースのシンプルなスライディングウィンドウ分割"""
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
    """Ollama /api/embed でベクトル化（失敗時は /api/embeddings にフォールバック）"""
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
            # 古い Ollama 向けフォールバック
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
            data = resp.json()
            all_vecs.extend(data["embeddings"])

    return np.array(all_vecs, dtype=np.float32)


def cosine_sim_matrix(query_vec: np.ndarray, doc_vecs: np.ndarray) -> np.ndarray:
    q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
    d = doc_vecs / (np.linalg.norm(doc_vecs, axis=1, keepdims=True) + 1e-12)
    return d @ q


def is_relevant(chunk: dict[str, str], question: dict[str, Any]) -> bool:
    """
    dev質問のJSONLスキーマの違いを吸収する簡易正解判定。
    expected_doc_ids / expected_doc_id / source / keywords などが含まれていれば利用。
    """
    doc_id = chunk["doc_id"].lower()
    filename = chunk["filename"].lower()
    text = chunk["text"].lower()

    # 1. doc_id / filename 指定がある場合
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

    # 2. 期待キーワードがある場合（すべて一致ではなくいずれか一致で簡易判定）
    keywords = question.get("expected_keywords") or question.get("keywords") or []
    if isinstance(keywords, list) and keywords:
        if any(str(kw).lower() in text for kw in keywords if str(kw).strip()):
            return True

    return False


def evaluate_config(
    documents: list[dict[str, str]],
    dev_questions: list[dict[str, Any]],
    chunk_size: int,
    overlap: int,
    ollama_url: str,
    model: str,
    top_k: int = 5,
) -> dict[str, Any]:
    chunks: list[dict[str, str]] = []
    for doc in documents:
        for ch in split_text(doc["text"], chunk_size=chunk_size, overlap=overlap):
            chunks.append(
                {
                    "doc_id": doc["doc_id"],
                    "filename": doc["filename"],
                    "text": ch,
                }
            )

    if not chunks:
        raise RuntimeError("チャンクが0件でした。--docs-dir のパスを確認してください。")

    print(f"\n[chunk_size={chunk_size}, overlap={overlap}] チャンク数: {len(chunks)} を埋め込み中...")
    doc_vecs = embed_texts([c["text"] for c in chunks], ollama_url=ollama_url, model=model)

    target_questions = [
        q
        for q in dev_questions
        if str(q.get("category", "")).lower() != "out_of_scope"
    ]
    q_texts = [str(q.get("question") or q.get("query") or "") for q in target_questions]
    q_vecs = embed_texts(q_texts, ollama_url=ollama_url, model=model)

    hits = 0
    mrr_sum = 0.0
    for q, q_vec in zip(target_questions, q_vecs):
        scores = cosine_sim_matrix(q_vec, doc_vecs)
        top_idx = np.argsort(scores)[::-1][:top_k]

        found_rank = None
        for rank, idx in enumerate(top_idx, start=1):
            if is_relevant(chunks[int(idx)], q):
                found_rank = rank
                break

        if found_rank is not None:
            hits += 1
            mrr_sum += 1.0 / found_rank

    total = len(target_questions)
    return {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "num_chunks": len(chunks),
        "num_questions": total,
        "recall_at_5": round(hits / total, 4) if total else 0.0,
        "mrr": round(mrr_sum / total, 4) if total else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="本番DBを変更せずインメモリでチャンクサイズ(300/500/800)を比較するスクリプト"
    )
    parser.add_argument("--docs-dir", type=Path, default=Path("data"), help="対象資料フォルダ")
    parser.add_argument(
        "--dev-file",
        type=Path,
        default=Path("docs/evaluations/dev_questions.jsonl"),
        help="dev質問JSONLファイル",
    )
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--model", default="qwen3-embedding:0.6b")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("eval/chunk_size_comparison.json"),
        help="結果JSONの出力先",
    )
    args = parser.parse_args()

    if not args.docs_dir.exists():
        raise FileNotFoundError(f"資料フォルダが見つかりません: {args.docs_dir}")
    if not args.dev_file.exists():
        raise FileNotFoundError(f"dev質問ファイルが見つかりません: {args.dev_file}")

    documents = load_documents(args.docs_dir)
    if not documents:
        raise RuntimeError(f"対象ファイル(.pdf/.txt/.md)が見つかりません: {args.docs_dir}")

    dev_questions = load_jsonl(args.dev_file)
    print(f"読み込み資料数: {len(documents)} / dev質問数: {len(dev_questions)}")

    results: list[dict[str, Any]] = []
    for cfg in CONFIGS:
        res = evaluate_config(
            documents=documents,
            dev_questions=dev_questions,
            chunk_size=cfg["chunk_size"],
            overlap=cfg["overlap"],
            ollama_url=args.ollama_url,
            model=args.model,
            top_k=args.top_k,
        )
        results.append(res)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 比較結果（Markdown表そのままコピペ用） ===")
    print("| チャンクサイズ | 重複文字数 | 総チャンク数 | Recall@5 (dev) | MRR (dev) |")
    print("| :--- | :--- | :--- | :--- | :--- |")
    for r in results:
        print(
            f"| {r['chunk_size']}文字 | {r['overlap']}文字 | {r['num_chunks']} | "
            f"{r['recall_at_5']:.3f} | {r['mrr']:.3f} |"
        )
    print(f"\n結果を保存しました: {args.out}")


if __name__ == "__main__":
    main()