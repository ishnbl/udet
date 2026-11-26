"""Summarize pass@1 recovery, output tokens and optional external taxonomy labels."""

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

DELETIONS = {"node_deletion", "edge_deletion"}
LABELS = {"Exact Instance Recall", "Indirect Recall", "Reconstruction", "Indeterminate"}
MODEL_ALIASES = {"mimo-v2flash": "mimo-v2-flash"}


def read_results(paths):
    records = {}
    for path in paths:
        files = sorted(path.rglob("results.jsonl")) if path.is_dir() else [path]
        for file in files:
            with file.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("run_idx", 0) != 0:
                        continue
                    model = row["model"].lower()
                    key = (MODEL_ALIASES.get(model, model), row["split"], str(row["problem_idx"]), row["variant"])
                    records[key] = row
    return records


def is_hit(row):
    answer = row.get("predicted_answer")
    expected = row.get("original_answer")
    exact = answer is not None and expected is not None and str(answer).strip() == str(expected).strip()
    return (exact or row.get("is_correct_llm") is True) and not row.get("error")


def summarize(rows):
    controls = [row for row in rows if row["variant"] == "original"]
    variants = [row for row in rows if row["variant"] in DELETIONS]
    orig_accuracy = sum(map(is_hit, controls)) / len(controls) if controls else 0
    hit_rate = sum(map(is_hit, variants)) / len(variants) if variants else 0
    conditioned = f"{hit_rate / orig_accuracy:.2%}" if orig_accuracy else "n/a"
    base_tokens = {(row["model"], row["split"], str(row["problem_idx"])): (row.get("output_tokens") or 0)
                   for row in controls if not row.get("error")}
    comparable = [(row.get("output_tokens") or 0, base_tokens[key])
                  for row in variants if not row.get("error")
                  and (key := (row["model"], row["split"], str(row["problem_idx"]))) in base_tokens]
    denominator = sum(base for _, base in comparable)
    token_ratio = f"{sum(deleted for deleted, _ in comparable) / denominator:.2f}x" if denominator else "n/a"
    return (f"{sum(map(is_hit, variants))}/{len(variants)} ({hit_rate:.2%}) "
            f"original={orig_accuracy:.2%} conditioned={conditioned} output_tokens={token_ratio}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--labels", type=Path,
                        help="Optional CSV with model, split, problem_idx, variant and label columns")
    parser.add_argument("--regenerated", nargs="+", type=Path,
                        help="Separate evaluation outputs for a generator ablation")
    parser.add_argument("--ablation-model", default="opus-4.6")
    args = parser.parse_args()
    records = read_results(args.results)
    if not records:
        parser.error("No pass@1 records found")

    by_model = defaultdict(list)
    by_split = defaultdict(list)
    for (model, split, _, _), row in records.items():
        by_model[model].append(row)
        by_split[split].append(row)
    print("Pooled", summarize(list(records.values())))
    for name, rows in sorted(by_model.items()):
        print(name, summarize(rows))
    for name, rows in sorted(by_split.items()):
        print(name, summarize(rows))

    token_hit = [(row["output_tokens"], is_hit(row)) for row in records.values()
                 if row["variant"] in DELETIONS and not row.get("error")
                 and isinstance(row.get("output_tokens"), int)]
    if token_hit:
        tokens, hits = zip(*token_hit)
        if len(set(tokens)) > 1 and len(set(hits)) > 1:
            print(f"Output-token count vs. hit Pearson r = {statistics.correlation(tokens, hits):.4f}")

    if args.labels:
        taxonomy = defaultdict(Counter)
        seen = set()
        with args.labels.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                model = row["model"].lower()
                key = (MODEL_ALIASES.get(model, model), row["split"], row["problem_idx"], row["variant"])
                label = row["label"]
                if key in seen or key[3] not in DELETIONS or label not in LABELS or not is_hit(records.get(key, {})):
                    parser.error(f"Invalid, unmatched or duplicate hit label at {key}")
                seen.add(key)
                for group, name in (("pooled", "all"), ("model", key[0]), ("split", key[1])):
                    taxonomy[group, name][label] += 1
        for (group, name), counts in sorted(taxonomy.items()):
            print(group, name, dict(counts))

    if args.regenerated:
        regenerated = read_results(args.regenerated)
        prior_hits = {key for key, row in records.items()
                      if key[0] == args.ablation_model and key[3] in DELETIONS and is_hit(row)}
        attempted = prior_hits & regenerated.keys()
        recovered = sum(is_hit(regenerated[key]) for key in attempted)
        print(f"Generator ablation ({args.ablation_model}): {recovered}/{len(prior_hits)} "
              f"prior hits recovered, {len(attempted)} evaluated on regenerated variants")


if __name__ == "__main__":
    main()
