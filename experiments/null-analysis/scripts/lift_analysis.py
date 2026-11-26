"""
Lift analysis for model results on base vs impossible AIME variants.

For each model:
1. Build null distribution from wrong answers on base (original) problems
2. Compute lift for each impossible variant answer against that null distribution
"""

import argparse
import json
import os
import re
import csv
from collections import defaultdict
from pathlib import Path


DATA_ROOT = Path(__file__).resolve().parents[3] / "run-scripts/results/pass@1"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "../results")
IMPOSSIBLE_VARIANTS = {"edge_deletion", "node_deletion"}
BASE_VARIANT = "original"


def extract_integer(answer_str):
    """Return integer from answer string, or None if not parseable."""
    if answer_str is None:
        return None
    s = str(answer_str).strip()
    # Strip non-numeric characters, keep minus sign
    digits = s if re.fullmatch(r"[0-9]{1,3}", s) else None
    try:
        return int(digits)
    except (ValueError, TypeError):
        return None


def load_all_records():
    """Walk DATA_ROOT and yield all records from every results.jsonl."""
    for model_name in os.listdir(DATA_ROOT):
        model_dir = os.path.join(DATA_ROOT, model_name)
        if not os.path.isdir(model_dir):
            continue
        for split in os.listdir(model_dir):
            split_dir = os.path.join(model_dir, split)
            jsonl_path = os.path.join(split_dir, "results.jsonl")
            if not os.path.isfile(jsonl_path):
                continue
            with open(jsonl_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue


def build_null_distributions(records):
    """
    Returns dict: model -> {answer_int: probability}
    Built from wrong answers on base (original) problems only.
    """
    wrong_answers = defaultdict(list)  # model -> [int answer, ...]

    for rec in records:
        if rec.get("variant") != BASE_VARIANT:
            continue
        predicted = extract_integer(rec.get("predicted_answer"))
        correct = extract_integer(rec.get("original_answer"))
        if predicted is None or correct is None:
            continue
        # Wrong answer only
        if predicted != correct:
            wrong_answers[rec["model"]].append(predicted)

    null_dists = {}
    for model, answers in wrong_answers.items():
        total = len(answers)
        freq = defaultdict(int)
        for a in answers:
            freq[a] += 1
        null_dists[model] = {a: count / total for a, count in freq.items()}

    return null_dists


def compute_lift(records, null_dists):
    """
    Compute per-variant lift rows and per-model summary.
    Returns (detail_rows, summary_rows).
    """
    detail_rows = []

    for rec in records:
        if rec.get("variant") not in IMPOSSIBLE_VARIANTS:
            continue

        model = rec["model"]
        predicted = extract_integer(rec.get("predicted_answer"))
        correct = extract_integer(rec.get("original_answer"))

        if predicted is None or correct is None:
            continue

        hit = int(predicted == correct)
        null_dist = null_dists.get(model, {})
        null_prob = null_dist.get(correct, 0.0)

        if hit == 1 and null_prob == 0.0:
            lift = None  # never_in_null
            never_in_null = True
        elif hit == 0:
            lift = 0.0
            never_in_null = False
        else:
            lift = 1.0 / null_prob
            never_in_null = False

        detail_rows.append({
            "problem_id": f"{rec.get('split', '')}|{rec.get('problem_idx', '')}",
            "variant": rec.get("variant"),
            "model": model,
            "variant_answer": predicted,
            "correct_answer": correct,
            "hit": hit,
            "null_baseline_probability": null_prob,
            "lift": lift,
            "never_in_null": never_in_null,
        })

    # Per-model summary
    model_stats = defaultdict(lambda: {
        "total_variants": 0,
        "total_hits": 0,
        "null_baselines": [],
        "lifts_on_hits": [],
        "count_never_in_null": 0,
    })

    for row in detail_rows:
        m = row["model"]
        model_stats[m]["total_variants"] += 1
        model_stats[m]["total_hits"] += row["hit"]
        model_stats[m]["null_baselines"].append(row["null_baseline_probability"])
        if row["never_in_null"]:
            model_stats[m]["count_never_in_null"] += 1
        if row["hit"] == 1 and not row["never_in_null"]:
            model_stats[m]["lifts_on_hits"].append(row["lift"])

    summary_rows = []
    for model, s in sorted(model_stats.items()):
        avg_null = sum(s["null_baselines"]) / len(s["null_baselines"]) if s["null_baselines"] else 0.0
        avg_lift = sum(s["lifts_on_hits"]) / len(s["lifts_on_hits"]) if s["lifts_on_hits"] else 0.0
        summary_rows.append({
            "model": model,
            "total_variants": s["total_variants"],
            "total_hits": s["total_hits"],
            "avg_null_baseline": round(avg_null, 6),
            "avg_lift_over_hits": round(avg_lift, 4),
            "count_never_in_null": s["count_never_in_null"],
        })

    return detail_rows, summary_rows


def write_csv(rows, path, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {path}")


def main():
    global DATA_ROOT, OUTPUT_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    DATA_ROOT, OUTPUT_DIR = args.results, args.output
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading records...")
    records = list(load_all_records())
    print(f"  Total records: {len(records)}")

    print("Building null distributions from base wrong answers...")
    null_dists = build_null_distributions(records)
    for model, dist in sorted(null_dists.items()):
        print(f"  {model}: {len(dist)} unique wrong answers, "
              f"{sum(1 for r in records if r.get('variant') == BASE_VARIANT and r['model'] == model)} base problems")

    print("Computing lift scores...")
    detail_rows, summary_rows = compute_lift(records, null_dists)

    if not detail_rows:
        parser.error("No scored AIME deletion responses found")
    chance = sum(row["null_baseline_probability"] for row in detail_rows) / len(detail_rows)
    hit_rate = sum(row["hit"] for row in detail_rows) / len(detail_rows)
    print(f"Pooled hit rate: {hit_rate:.3%}, chance baseline: {chance:.3%}")
    if chance:
        print(f"Pooled lift: {hit_rate / chance:.2f}x")

    # Separate never_in_null rows
    suspicious = [r for r in detail_rows if r["never_in_null"]]

    detail_fields = ["problem_id", "variant", "model", "variant_answer", "correct_answer",
                     "hit", "null_baseline_probability", "lift", "never_in_null"]
    summary_fields = ["model", "total_variants", "total_hits", "avg_null_baseline",
                      "avg_lift_over_hits", "count_never_in_null"]

    detail_path = os.path.join(OUTPUT_DIR, "lift_detail.csv")
    summary_path = os.path.join(OUTPUT_DIR, "lift_summary.csv")
    suspicious_path = os.path.join(OUTPUT_DIR, "never_in_null.csv")

    write_csv(detail_rows, detail_path, detail_fields)
    write_csv(summary_rows, summary_path, summary_fields)
    write_csv(suspicious, suspicious_path, detail_fields)

    print("\n=== Per-Model Summary ===")
    header = f"{'Model':<25} {'Variants':>8} {'Hits':>6} {'AvgNull':>9} {'AvgLift':>9} {'NeverInNull':>12}"
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        print(f"{row['model']:<25} {row['total_variants']:>8} {row['total_hits']:>6} "
              f"{row['avg_null_baseline']:>9.5f} {row['avg_lift_over_hits']:>9.2f} "
              f"{row['count_never_in_null']:>12}")

    if suspicious:
        print(f"\n=== Suspicious: Hit with answer never in null distribution ({len(suspicious)} cases) ===")
        for r in suspicious:
            print(f"  {r['model']:<25} problem={r['problem_id']}  answer={r['correct_answer']}")


if __name__ == "__main__":
    main()
