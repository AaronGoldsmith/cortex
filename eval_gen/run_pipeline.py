"""Eval generation pipeline using Goose with Gemini + Codex models — batch distillations through Pass 1 + Pass 2."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

BATCH_SIZE = 50
SCRIPT_DIR = Path(__file__).parent  # source: prompts live here
OUTPUT_DIR = Path.home() / ".cortex" / "eval_gen"  # output: generated data lives here
BATCHES_DIR = OUTPUT_DIR / "batches"
PASS1_DIR = OUTPUT_DIR / "pass1"
PASS2_DIR = OUTPUT_DIR / "pass2"
PASS1_SYSTEM = SCRIPT_DIR / "pass1_system.txt"
PASS2_SYSTEM = SCRIPT_DIR / "pass2_system.txt"

# Use cheap models
PROVIDER = "google"
MODEL = "gemini-flash-lite-latest"


def export_batches():
    """Export distillations from DB into batch JSON files."""
    BATCHES_DIR.mkdir(parents=True, exist_ok=True)
    PASS1_DIR.mkdir(parents=True, exist_ok=True)
    PASS2_DIR.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SCRIPT_DIR.parent))
    from cortex.db import get_connection

    conn = get_connection()
    rows = conn.execute(
        "SELECT id, content, pattern_type, confidence FROM distillations ORDER BY id"
    ).fetchall()
    conn.close()

    distillations = [
        {"id": r[0], "content": r[1], "type": r[2], "confidence": r[3]}
        for r in rows
    ]

    n_batches = math.ceil(len(distillations) / BATCH_SIZE)
    for i in range(n_batches):
        batch = distillations[i * BATCH_SIZE : (i + 1) * BATCH_SIZE]
        path = BATCHES_DIR / f"batch_{i:02d}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(batch, f, indent=2, ensure_ascii=False)

    print(f"Exported {len(distillations)} distillations into {n_batches} batches")
    return n_batches


def run_goose(input_path: Path, system_path: Path, output_path: Path):
    """Run a single goose call."""
    with open(input_path, "r", encoding="utf-8") as f:
        input_text = f.read()
    with open(system_path, "r", encoding="utf-8") as f:
        system_text = f.read()

    result = subprocess.run(
        [
            "goose", "run",
            "-t", input_text,
            "--provider", PROVIDER,
            "--model", MODEL,
            "--quiet", "--no-session", "--no-profile",
            "--max-turns", "1",
            "--system", system_text,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=180,
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(result.stdout)

    # Count valid JSONL lines
    valid = 0
    for line in result.stdout.strip().splitlines():
        try:
            json.loads(line.strip())
            valid += 1
        except (json.JSONDecodeError, ValueError):
            pass

    return valid


def run_pass(pass_name, system_path, output_dir, n_batches):
    """Run a pass over all batches sequentially."""
    total_valid = 0
    for i in range(n_batches):
        batch_path = BATCHES_DIR / f"batch_{i:02d}.json"
        output_path = output_dir / f"batch_{i:02d}.jsonl"

        if (
            output_path.exists()
            and output_path.stat().st_size > 0
            and output_path.stat().st_mtime >= batch_path.stat().st_mtime
        ):
            # Count existing valid lines
            existing = sum(
                1 for line in open(output_path, encoding="utf-8")
                if line.strip()
                and not line.strip().startswith("```")
                and _is_json(line.strip())
            )
            if existing > 0:
                print(f"  [{pass_name}] Batch {i:02d}: skipping (already has {existing} lines)")
                total_valid += existing
                continue

        print(f"  [{pass_name}] Batch {i:02d}: running...", end=" ", flush=True)
        try:
            valid = run_goose(batch_path, system_path, output_path)
            print(f"{valid} valid lines")
            total_valid += valid
        except subprocess.TimeoutExpired:
            print("TIMEOUT")
        except Exception as e:
            print(f"ERROR: {e}")

    return total_valid


def _is_json(s):
    try:
        json.loads(s)
        return True
    except (json.JSONDecodeError, ValueError):
        return False


def merge_output(output_dir: Path, merged_path: Path):
    """Merge all JSONL batch files into one, stripping non-JSON lines."""
    total = 0
    with open(merged_path, "w", encoding="utf-8") as out:
        for path in sorted(output_dir.glob("batch_*.jsonl")):
            for line in open(path, encoding="utf-8"):
                line = line.strip()
                if line and _is_json(line):
                    out.write(line + "\n")
                    total += 1
    print(f"Merged {total} lines into {merged_path}")
    return total


def main():
    print("=== Eval Generation Pipeline ===\n")

    # Step 1: Export batches
    print("[1/4] Exporting distillation batches...")
    n_batches = export_batches()

    # Step 2: Pass 1 — per-distillation questions
    print(f"\n[2/4] Pass 1: Generating questions ({n_batches} batches)...")
    p1_count = run_pass("P1", PASS1_SYSTEM, PASS1_DIR, n_batches)
    print(f"  Pass 1 total: {p1_count} questions")

    # Step 3: Pass 2 — cluster questions
    print(f"\n[3/4] Pass 2: Finding clusters ({n_batches} batches)...")
    p2_count = run_pass("P2", PASS2_SYSTEM, PASS2_DIR, n_batches)
    print(f"  Pass 2 total: {p2_count} clusters")

    # Step 4: Merge
    print("\n[4/4] Merging output...")
    merge_output(PASS1_DIR, OUTPUT_DIR / "all_questions.jsonl")
    merge_output(PASS2_DIR, OUTPUT_DIR / "all_clusters.jsonl")

    print("\nDone! Files:")
    print(f"  eval_gen/all_questions.jsonl — per-distillation questions + hard negatives")
    print(f"  eval_gen/all_clusters.jsonl  — cross-linked cluster questions")


if __name__ == "__main__":
    main()
