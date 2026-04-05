"""Convert pipeline output (questions + clusters) into Cortex eval cases."""

import json
import sys
from pathlib import Path

DATA_DIR = Path.home() / ".cortex" / "eval_gen"
QUESTIONS_PATH = DATA_DIR / "all_questions.jsonl"
CLUSTERS_PATH = DATA_DIR / "all_clusters.jsonl"
OUTPUT_PATH = Path.home() / ".cortex" / "eval_cases.json"


def load_jsonl(path):
    items = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except (json.JSONDecodeError, ValueError):
            pass
    return items


def build_cases():
    cases = []

    # Pass 1: per-distillation questions
    questions = load_jsonl(QUESTIONS_PATH)
    for q in questions:
        did = q.get("distillation_id")
        question = q.get("question", "")
        hard_neg = q.get("hard_negative", "")
        variants = q.get("variants", [])
        if not did or not question:
            continue

        cases.append({
            "query": question,
            "expected_distillation_ids": [did],
            "description": f"D{did}: {question[:60]}",
            "query_variants": variants,
            "case_type": "single",
        })

        # Hard negative as separate case — should NOT return this distillation
        if hard_neg:
            cases.append({
                "query": hard_neg,
                "anti_distillation_ids": [did],
                "description": f"D{did} hard_neg: {hard_neg[:60]}",
                "case_type": "hard_negative",
            })

    # Pass 2: cluster questions
    clusters = load_jsonl(CLUSTERS_PATH)
    for c in clusters:
        cluster_ids = c.get("cluster_ids", [])
        question = c.get("question", "")
        variants = c.get("variants", [])
        if len(cluster_ids) < 2 or not question:
            continue

        cases.append({
            "query": question,
            "expected_distillation_ids": cluster_ids,
            "description": f"Cluster {cluster_ids}: {question[:60]}",
            "query_variants": variants,
            "case_type": "cluster",
        })

    return cases


def main():
    cases = build_cases()

    single = sum(1 for c in cases if c["case_type"] == "single")
    hard_neg = sum(1 for c in cases if c["case_type"] == "hard_negative")
    cluster = sum(1 for c in cases if c["case_type"] == "cluster")

    print(f"Built {len(cases)} eval cases:")
    print(f"  Single-distillation: {single}")
    print(f"  Hard negatives:      {hard_neg}")
    print(f"  Cluster:             {cluster}")

    # Backup existing
    if OUTPUT_PATH.exists():
        backup = OUTPUT_PATH.with_suffix(".json.bak")
        OUTPUT_PATH.rename(backup)
        print(f"\nBacked up existing eval cases to {backup}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(cases, f, indent=2, ensure_ascii=False)
    print(f"Written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
