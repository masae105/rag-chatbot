import argparse
import json
import math
import os
from pathlib import Path

from app.retrieval.relevance_check import assess_retrieval_relevance
from app.retrieval.search_chunks import search_chunks, search_chunks_hybrid


CATEGORIES = {"numeric", "comparison", "definition", "multi_chunk", "out_of_scope"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def positive_int(value):
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def similarity_threshold(value):
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number between -1 and 1") from error
    if not math.isfinite(parsed) or not -1 <= parsed <= 1:
        raise argparse.ArgumentTypeError("must be a number between -1 and 1")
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
                    f"{dataset_path}:{line_number}: invalid JSON: {error.msg}"
                ) from error
            validate_entry(entry, dataset_path, line_number)
            entries.append(entry)

    if not entries:
        raise ValueError(f"{dataset_path}: dataset contains no questions")
    return entries


def validate_entry(entry, dataset_path, line_number):
    location = f"{dataset_path}:{line_number}"
    if not isinstance(entry, dict):
        raise ValueError(f"{location}: each JSONL row must be an object")

    required_fields = {
        "id",
        "split",
        "category",
        "question",
        "expected_doc_id",
        "expected_pages",
        "should_abstain",
    }
    missing_fields = required_fields - entry.keys()
    if missing_fields:
        raise ValueError(f"{location}: missing fields: {', '.join(sorted(missing_fields))}")
    if not isinstance(entry["id"], str) or not entry["id"]:
        raise ValueError(f"{location}: id must be a non-empty string")
    if not isinstance(entry["split"], str) or entry["split"] not in {"dev", "test"}:
        raise ValueError(f"{location}: split must be 'dev' or 'test'")
    if (
        not isinstance(entry["category"], str)
        or entry["category"] not in CATEGORIES
    ):
        raise ValueError(f"{location}: unsupported category: {entry['category']!r}")
    if not isinstance(entry["question"], str) or not entry["question"].strip():
        raise ValueError(f"{location}: question must be a non-empty string")
    if not isinstance(entry["should_abstain"], bool):
        raise ValueError(f"{location}: should_abstain must be a boolean")

    expected_pages = entry["expected_pages"]
    if not isinstance(expected_pages, list) or any(
        isinstance(page, bool) or not isinstance(page, int) or page < 1
        for page in expected_pages
    ):
        raise ValueError(f"{location}: expected_pages must be a list of positive integers")

    expected_doc_id = entry["expected_doc_id"]
    if entry["should_abstain"]:
        if expected_doc_id is not None or expected_pages:
            raise ValueError(
                f"{location}: abstention questions must have null expected_doc_id "
                "and an empty expected_pages list"
            )
        if entry["category"] != "out_of_scope":
            raise ValueError(f"{location}: abstention questions must be out_of_scope")
    elif (
        not isinstance(expected_doc_id, str)
        or not expected_doc_id
        or not expected_pages
    ):
        raise ValueError(
            f"{location}: answerable questions need expected_doc_id and expected_pages"
        )
    elif entry["category"] == "out_of_scope":
        raise ValueError(f"{location}: out_of_scope questions must abstain")


def evaluate_dataset(
    entries,
    top_k,
    threshold,
    mode="vector",
    abstention_mode="threshold",
):
    if mode not in {"vector", "hybrid"}:
        raise ValueError("mode must be 'vector' or 'hybrid'")
    if abstention_mode not in {"threshold", "crag"}:
        raise ValueError("abstention_mode must be 'threshold' or 'crag'")

    in_scope_count = 0
    hit_count = 0
    reciprocal_ranks = []
    abstention_count = 0
    correct_abstention_count = 0
    answerable_count = 0
    false_abstention_count = 0
    errors = []

    original_threshold = os.environ.get("SIMILARITY_THRESHOLD")
    os.environ["SIMILARITY_THRESHOLD"] = str(threshold)
    search_function = search_chunks if mode == "vector" else search_chunks_hybrid
    try:
        for entry in entries:
            results = search_function(entry["question"], limit=top_k)
            relevance = None
            if abstention_mode == "crag":
                relevance = assess_retrieval_relevance(entry["question"], results)
                actual_abstention = not relevance["relevant"]
            else:
                actual_abstention = not any(
                    result["similarity"] >= threshold for result in results
                )
            matching_ranks = [
                rank
                for rank, result in enumerate(results, start=1)
                if result["document_id"] == entry["expected_doc_id"]
                and result["page_number"] in entry["expected_pages"]
            ]

            if entry["category"] != "out_of_scope":
                in_scope_count += 1
                if matching_ranks:
                    hit_count += 1
                    reciprocal_ranks.append(1 / matching_ranks[0])
                else:
                    reciprocal_ranks.append(0.0)
                    errors.append(
                        {
                            "type": "miss",
                            "id": entry["id"],
                            "question": entry["question"],
                            "expected_doc_id": entry["expected_doc_id"],
                            "expected_pages": entry["expected_pages"],
                            "retrieved": [
                                {
                                    "document_id": result["document_id"],
                                    "page_number": result["page_number"],
                                    "similarity": result["similarity"],
                                }
                                for result in results
                            ],
                        }
                    )

            if entry["should_abstain"]:
                abstention_count += 1
                if actual_abstention:
                    correct_abstention_count += 1
                else:
                    error = {
                        "type": "false_answer",
                        "id": entry["id"],
                        "question": entry["question"],
                        "top_similarity": max(
                            (result["similarity"] for result in results),
                            default=None,
                        ),
                        "threshold": threshold,
                    }
                    if relevance is not None:
                        error["missing_terms"] = relevance["missing_terms"]
                        error["coverage"] = relevance["coverage"]
                    errors.append(error)
            else:
                answerable_count += 1
                if actual_abstention:
                    false_abstention_count += 1
                    error = {
                        "type": "誤棄権",
                        "id": entry["id"],
                        "question": entry["question"],
                        "threshold": threshold,
                    }
                    if relevance is not None:
                        error["missing_terms"] = relevance["missing_terms"]
                        error["coverage"] = relevance["coverage"]
                    errors.append(error)
    finally:
        if original_threshold is None:
            os.environ.pop("SIMILARITY_THRESHOLD", None)
        else:
            os.environ["SIMILARITY_THRESHOLD"] = original_threshold

    return {
        "summary": {
            "questions": len(entries),
            "mode": mode,
            "abstention_mode": abstention_mode,
            "top_k": top_k,
            "threshold": threshold,
            f"recall_at_{top_k}": hit_count / in_scope_count if in_scope_count else 0.0,
            "mrr": (
                sum(reciprocal_ranks) / in_scope_count if in_scope_count else 0.0
            ),
            "abstention_accuracy": (
                correct_abstention_count / abstention_count if abstention_count else 0.0
            ),
            "false_abstention_rate": (
                false_abstention_count / answerable_count if answerable_count else 0.0
            ),
            "counts": {
                "in_scope": in_scope_count,
                "retrieval_hits": hit_count,
                "should_abstain": abstention_count,
                "correct_abstentions": correct_abstention_count,
                "should_answer": answerable_count,
                "false_abstentions": false_abstention_count,
            },
        },
        "errors": errors,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate retrieval and abstention metrics.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("docs/evaluations/dev_questions.jsonl"),
        help="Path to a JSONL evaluation dataset",
    )
    parser.add_argument("--top-k", type=positive_int, default=5)
    parser.add_argument("--threshold", type=similarity_threshold, default=0.55)
    parser.add_argument(
        "--mode",
        choices=("vector", "hybrid"),
        default="vector",
        help="Retrieval mode to evaluate",
    )
    parser.add_argument(
        "--abstention-mode",
        choices=("threshold", "crag"),
        default="threshold",
        help="Abstention decision to evaluate",
    )
    args = parser.parse_args(argv)

    dataset_path = args.dataset
    if not dataset_path.is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path

    try:
        entries = load_dataset(dataset_path)
        report = evaluate_dataset(
            entries,
            args.top_k,
            args.threshold,
            mode=args.mode,
            abstention_mode=args.abstention_mode,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    print("Summary:")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print("Errors:")
    print(json.dumps(report["errors"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
