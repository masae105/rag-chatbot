"""評価用JSONLをカテゴリ層化で dev（調整用）/ test（最終測定用）に分割する。

使い方（プロジェクトルートで実行）:
    python eval/split_dataset.py
    python eval/split_dataset.py --source docs/evaluations/test_questions.jsonl --dev-size 10 --seed 42

- 各カテゴリの dev 件数は「全体に占める dev の比率 × カテゴリ件数」を最大剰余法で丸めて決める。
  これにより、どのカテゴリも dev / test にほぼ同じ比率で配分される。
- カテゴリ内でどの問題を dev にするかは、固定シードの乱数で決める（再実行しても同じ結果）。
- 出力する各行の split は "dev" / "test" に書き換える。
- ground_truth（正解回答）フィールドが無い行には "ground_truth": null を追加し、後から追記できるようにする。
"""

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "docs" / "evaluations" / "test_questions.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "eval"
CATEGORY_ORDER = ("numeric", "comparison", "definition", "multi_chunk", "out_of_scope")


def load_jsonl(path):
    entries = []
    with path.open(encoding="utf-8") as source_file:
        for line_number, line in enumerate(source_file, start=1):
            if not line.strip():
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error.msg}") from error
    if not entries:
        raise ValueError(f"{path}: no entries")
    return entries


def allocate_dev_counts(category_counts, dev_size):
    """最大剰余法で、カテゴリごとの dev 件数を合計 dev_size になるよう配分する。"""
    total = sum(category_counts.values())
    if not 0 < dev_size < total:
        raise ValueError(f"dev_size must be between 1 and {total - 1}")

    quotas = {
        category: count * dev_size / total for category, count in category_counts.items()
    }
    allocation = {category: math.floor(quota) for category, quota in quotas.items()}
    remaining = dev_size - sum(allocation.values())

    def order_key(category):
        known = category in CATEGORY_ORDER
        return (
            -(quotas[category] - allocation[category]),
            0 if known else 1,
            CATEGORY_ORDER.index(category) if known else 0,
            category,
        )

    for category in sorted(quotas, key=order_key)[:remaining]:
        allocation[category] += 1
    return allocation


def stratified_split(entries, dev_size, seed):
    by_category = defaultdict(list)
    for entry in entries:
        by_category[entry["category"]].append(entry)

    allocation = allocate_dev_counts(
        {category: len(items) for category, items in by_category.items()}, dev_size
    )
    rng = random.Random(seed)
    dev_ids = set()
    for category in sorted(by_category):
        ids = sorted(entry["id"] for entry in by_category[category])
        dev_ids.update(rng.sample(ids, allocation[category]))

    dev, test = [], []
    for entry in entries:  # 元の並び順を維持する
        split = "dev" if entry["id"] in dev_ids else "test"
        row = {**entry, "split": split}
        row.setdefault("ground_truth", None)
        (dev if split == "dev" else test).append(row)
    return dev, test


def write_jsonl(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        for entry in entries:
            output_file.write(json.dumps(entry, ensure_ascii=False) + "\n")


def print_breakdown(dev, test):
    categories = sorted(
        {entry["category"] for entry in dev + test},
        key=lambda c: (CATEGORY_ORDER.index(c) if c in CATEGORY_ORDER else len(CATEGORY_ORDER), c),
    )
    dev_counts = Counter(entry["category"] for entry in dev)
    test_counts = Counter(entry["category"] for entry in test)
    print(f"{'category':<14}{'dev':>5}{'test':>6}{'total':>7}")
    for category in categories:
        d, t = dev_counts[category], test_counts[category]
        print(f"{category:<14}{d:>5}{t:>6}{d + t:>7}")
    print(f"{'TOTAL':<14}{len(dev):>5}{len(test):>6}{len(dev) + len(test):>7}")
    print(f"dev ids : {', '.join(entry['id'] for entry in dev)}")
    print(f"test ids: {', '.join(entry['id'] for entry in test)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Stratified dev/test split by category.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--dev-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    source = args.source if args.source.is_absolute() else PROJECT_ROOT / args.source
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir

    entries = load_jsonl(source)
    missing_ground_truth = sum(1 for entry in entries if "ground_truth" not in entry)
    if missing_ground_truth:
        print(
            f"[注意] {missing_ground_truth}/{len(entries)} 件に ground_truth フィールドがありません。"
            ' 出力では "ground_truth": null を追加しました（後から正解回答を追記してください）。'
        )

    dev, test = stratified_split(entries, args.dev_size, args.seed)
    write_jsonl(output_dir / "dev_questions.jsonl", dev)
    write_jsonl(output_dir / "test_questions.jsonl", test)
    print(f"source: {source}")
    print(f"output: {output_dir / 'dev_questions.jsonl'} ({len(dev)}問)")
    print(f"output: {output_dir / 'test_questions.jsonl'} ({len(test)}問)")
    print_breakdown(dev, test)


if __name__ == "__main__":
    main()
