"""ローカル Ollama で Ragas の Faithfulness と Answer Relevancy を計測する。

本番の検索・回答関数を呼び出すだけで、DBスキーマや回答ロジックは変更しない。
外部APIは使わない。判定用LLMと埋め込みも Ollama（localhost）へ送る。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ragas の利用統計を外部へ送らない。
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

DEFAULT_DATASET = PROJECT_ROOT / "docs" / "evaluations" / "test_questions.jsonl"
DEFAULT_JUDGE = "qwen2.5:3b-instruct"
DEFAULT_EMBEDDING = "qwen3-embedding:0.6b"
DEFAULT_OLLAMA = "http://localhost:11434"


def positive_int(value):
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("1以上の整数を指定してください。") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("1以上の整数を指定してください。")
    return parsed


def load_dataset(dataset_path):
    entries = []
    with dataset_path.open(encoding="utf-8") as dataset_file:
        for line_number, line in enumerate(dataset_file, start=1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{dataset_path}:{line_number}: JSONとして読めません: {error.msg}"
                ) from error
            if not isinstance(entry, dict):
                raise ValueError(f"{dataset_path}:{line_number}: 各行はオブジェクトである必要があります。")
            question = entry.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"{dataset_path}:{line_number}: question が空です。")
            if not isinstance(entry.get("should_abstain"), bool):
                raise ValueError(
                    f"{dataset_path}:{line_number}: should_abstain は真偽値である必要があります。"
                )
            entries.append(entry)
    if not entries:
        raise ValueError(f"{dataset_path}: 質問が1件もありません。")
    return entries


def select_answerable(entries, limit):
    """資料内で回答すべき質問だけを、ファイル順に最大 limit 件返す。"""
    answerable = [entry for entry in entries if entry["should_abstain"] is False]
    if limit is not None:
        answerable = answerable[:limit]
    return answerable


def collect_samples(entries, mode, top_k):
    """既定の検索と回答生成を呼び、Ragas 用の question / answer / contexts を集める。"""
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")

    from app.generation.answer_service import (
        NO_RELEVANT_CONTEXT_ANSWER,
        generate_answer_with_relevance,
    )
    from app.generation.generate_answer import generate_answer
    from app.generation.verifier import NO_SOURCE_ANSWER
    from app.retrieval.search_chunks import search_chunks, search_chunks_hybrid

    search_function = search_chunks_hybrid if mode == "hybrid" else search_chunks
    samples = []
    for index, entry in enumerate(entries, start=1):
        question = entry["question"].strip()
        print(f"[{index}/{len(entries)}] 検索・回答生成: {entry.get('id', '')} {question}")
        chunks = search_function(question, limit=top_k)
        contexts = [
            chunk["content"].strip()
            for chunk in chunks
            if isinstance(chunk, dict) and isinstance(chunk.get("content"), str) and chunk["content"].strip()
        ]
        if mode == "hybrid":
            result = generate_answer_with_relevance(question, chunks)
            abstained = bool(result.get("abstained"))
        else:
            result = generate_answer(question, chunks)
            abstained = result.get("answer") == NO_RELEVANT_CONTEXT_ANSWER
        answer = result.get("answer")
        if not isinstance(answer, str):
            answer = ""
        samples.append(
            {
                "id": entry.get("id"),
                "category": entry.get("category"),
                "question": question,
                "answer": answer,
                "contexts": contexts,
                "system_abstained": abstained or answer in {
                    NO_RELEVANT_CONTEXT_ANSWER,
                    NO_SOURCE_ANSWER,
                },
            }
        )
    return samples


def build_evaluator(judge_model, embedding_model, ollama_base, timeout):
    try:
        from langchain_ollama import ChatOllama, OllamaEmbeddings
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
    except ImportError as error:
        raise RuntimeError(
            "Ragas の実行に必要なパッケージがありません。"
            "READMEのインストールコマンドを実行してください。"
        ) from error

    chat_kwargs = {
        "model": judge_model,
        "base_url": ollama_base,
        "temperature": 0,
        "num_predict": 768,
    }
    try:
        chat = ChatOllama(**chat_kwargs, timeout=timeout)
    except TypeError:
        chat = ChatOllama(**chat_kwargs)
    embeddings = OllamaEmbeddings(model=embedding_model, base_url=ollama_base)
    return LangchainLLMWrapper(chat), LangchainEmbeddingsWrapper(embeddings)


def load_metrics():
    """faithfulness と answer_relevancy を、導入済み ragas の公開名から得る。"""
    try:
        from ragas.metrics import answer_relevancy, faithfulness
    except ImportError:
        faithfulness = None
        answer_relevancy = None
    else:
        return faithfulness, answer_relevancy

    try:
        from ragas.metrics import AnswerRelevancy, Faithfulness
    except ImportError:
        try:
            from ragas.metrics import Faithfulness, ResponseRelevancy
        except ImportError as error:
            raise RuntimeError(
                "ragas から faithfulness / answer_relevancy を読み込めません。"
                "READMEに記載の ragas 0.2 系をインストールしてください。"
            ) from error
        return Faithfulness(), ResponseRelevancy()
    return Faithfulness(), AnswerRelevancy()


def bind_models(metrics, llm, embeddings):
    for metric in metrics:
        if hasattr(metric, "llm"):
            metric.llm = llm
        if hasattr(metric, "embeddings"):
            metric.embeddings = embeddings


def build_dataset(samples):
    rows = [
        {
            "user_input": sample["question"],
            "response": sample["answer"],
            "retrieved_contexts": sample["contexts"],
        }
        for sample in samples
    ]
    try:
        from ragas import EvaluationDataset

        return EvaluationDataset.from_list(rows)
    except (ImportError, TypeError, ValueError):
        from datasets import Dataset

        return Dataset.from_dict(
            {
                "question": [row["user_input"] for row in rows],
                "answer": [row["response"] for row in rows],
                "contexts": [row["retrieved_contexts"] for row in rows],
            }
        )


def as_float(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def extract_score_lists(result, size):
    records = None
    scores = getattr(result, "scores", None)
    if isinstance(scores, list):
        records = scores
    elif hasattr(result, "to_pandas"):
        records = result.to_pandas().to_dict(orient="records")
    if not isinstance(records, list) or len(records) != size:
        raise RuntimeError(
            "Ragas の件別スコアを質問数と対応づけられませんでした。"
            f"期待 {size} 件、取得 {0 if not isinstance(records, list) else len(records)} 件。"
        )
    faithfulness_scores = []
    relevancy_scores = []
    for record in records:
        faithfulness_scores.append(as_float(record.get("faithfulness")))
        relevancy_scores.append(
            as_float(record.get("answer_relevancy", record.get("response_relevancy")))
        )
    return faithfulness_scores, relevancy_scores


def mean(values):
    numbers = [value for value in values if value is not None]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def evaluate_samples(samples, judge_model, embedding_model, ollama_base, timeout):
    from ragas import evaluate

    llm, embeddings = build_evaluator(judge_model, embedding_model, ollama_base, timeout)
    faithfulness_metric, relevancy_metric = load_metrics()
    metrics = [faithfulness_metric, relevancy_metric]
    bind_models(metrics, llm, embeddings)
    dataset = build_dataset(samples)
    kwargs = {
        "dataset": dataset,
        "metrics": metrics,
        "llm": llm,
        "embeddings": embeddings,
    }
    try:
        result = evaluate(**kwargs, raise_exceptions=False)
    except TypeError:
        result = evaluate(**kwargs)
    faithfulness_scores, relevancy_scores = extract_score_lists(result, len(samples))
    for sample, faithfulness_score, relevancy_score in zip(
        samples, faithfulness_scores, relevancy_scores
    ):
        sample["faithfulness"] = faithfulness_score
        sample["answer_relevancy"] = relevancy_score
    return {
        "faithfulness": mean(faithfulness_scores),
        "answer_relevancy": mean(relevancy_scores),
        "scored": sum(
            1
            for faithfulness_score, relevancy_score in zip(faithfulness_scores, relevancy_scores)
            if faithfulness_score is not None or relevancy_score is not None
        ),
    }


def format_score(value):
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def print_report(samples, summary):
    print()
    print("id        category      abstained  faithfulness  answer_relevancy")
    for sample in samples:
        print(
            f"{str(sample.get('id') or ''):<9} "
            f"{str(sample.get('category') or ''):<13} "
            f"{str(sample['system_abstained']):<10} "
            f"{format_score(sample.get('faithfulness')):>12}  "
            f"{format_score(sample.get('answer_relevancy')):>16}"
        )
    print()
    print(
        "平均 faithfulness="
        f"{format_score(summary.get('faithfulness'))}  "
        "answer_relevancy="
        f"{format_score(summary.get('answer_relevancy'))}  "
        f"（スコアを取得できた件数の目安: {summary.get('scored', 0)}/{len(samples)}）"
    )
    print(
        "n/a は、3B判定モデルがJSON形式の判定を返せなかったか、"
        "検索文脈が空で指標を計算できなかった場合です。"
    )


def save_output(path, samples, summary, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "summary": summary,
        "samples": samples,
    }
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    fieldnames = [
        "id",
        "category",
        "question",
        "answer",
        "contexts",
        "system_abstained",
        "faithfulness",
        "answer_relevancy",
    ]
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for sample in samples:
            row = dict(sample)
            row["contexts"] = "\n---\n".join(sample["contexts"])
            writer.writerow({name: row.get(name) for name in fieldnames})


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="回答可能な質問について、ローカル Ollama で Ragas の Faithfulness と Answer Relevancy を計測します。"
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--limit",
        type=positive_int,
        default=None,
        help="回答可能な質問のうち、ファイル先頭から何件を評価するか。省略時は全件。",
    )
    parser.add_argument("--mode", choices=("hybrid", "vector"), default="hybrid")
    parser.add_argument("--top-k", type=positive_int, default=5)
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA)
    parser.add_argument(
        "--timeout",
        type=positive_int,
        default=180,
        help="回答生成（OLLAMA_TIMEOUT）と判定用モデルの待ち時間（秒）。",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="結果の保存先。拡張子 .json はJSON、それ以外はCSV。",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    dataset_path = args.dataset if args.dataset.is_absolute() else PROJECT_ROOT / args.dataset
    os.environ["OLLAMA_TIMEOUT"] = str(args.timeout)

    entries = load_dataset(dataset_path)
    selected = select_answerable(entries, args.limit)
    if not selected:
        raise SystemExit("回答可能な質問がありません。should_abstain が false の行を確認してください。")

    print(
        f"対象: {dataset_path} の回答可能な質問 {len(selected)} 件"
        f"（mode={args.mode}, top_k={args.top_k}, judge={args.judge_model}）"
    )
    samples = collect_samples(selected, args.mode, args.top_k)
    evaluable = []
    for sample in samples:
        if sample["contexts"] and sample["answer"].strip():
            evaluable.append(sample)
            continue
        sample["faithfulness"] = None
        sample["answer_relevancy"] = None
        print(
            f"スキップ: {sample.get('id')} は検索文脈または回答が空のため Ragas に渡しません。"
        )

    summary = {"faithfulness": None, "answer_relevancy": None, "scored": 0}
    if evaluable:
        print(f"Ragas 計測を開始します（{len(evaluable)} 件。3B判定では1件あたり数分かかることがあります）。")
        try:
            summary = evaluate_samples(
                evaluable,
                args.judge_model,
                args.embedding_model,
                args.ollama_url.rstrip("/"),
                args.timeout,
            )
        except Exception as error:
            print(f"Ragas の計測に失敗しました: {error}")
            for sample in evaluable:
                sample.setdefault("faithfulness", None)
                sample.setdefault("answer_relevancy", None)
    print_report(samples, summary)

    if args.output is not None:
        output_path = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
        save_output(
            output_path,
            samples,
            summary,
            {
                "dataset": str(dataset_path),
                "mode": args.mode,
                "top_k": args.top_k,
                "judge_model": args.judge_model,
                "embedding_model": args.embedding_model,
                "limit": args.limit,
            },
        )
        print(f"保存しました: {output_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error
