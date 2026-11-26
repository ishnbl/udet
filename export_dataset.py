"""Export generator checkpoints as benchmark rows accepted by the evaluators."""

import argparse
import json
from pathlib import Path

VARIANTS = {
    "variation_1_node_deletion": "node_deletion_problem",
    "variation_2_edge_deletion": "edge_deletion_problem",
}


def benchmark_row(split, result):
    row = {
        "split": split,
        "problem_number": result.get("problem_number", result["index"]),
        "original_problem": result["original_question"],
        "original_answer": result["original_answer"],
        "original_dag": result.get("dag") if result.get("phase1_success") else None,
    }
    for method, column in VARIANTS.items():
        variant = result.get("variations", {}).get(method, {})
        accepted = variant["result"] if variant.get("success") else {}
        row[column] = accepted.get("modified_problem")
        row[column.removesuffix("_problem") + "_dag"] = accepted.get("modified_dag")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("AIME24", "AIME25", "AIME26", "MATH"))
    parser.add_argument("--results", required=True, type=Path, help="Generator checkpoint directory")
    parser.add_argument("--output", required=True, type=Path, help="Output JSONL file")
    args = parser.parse_args()

    # Phase 1 supplies original controls even when both deletion routes fail.
    sources = {path.name: path for path in (args.results / "phase1").glob("problem_*.json")}
    sources.update({path.name: path for path in args.results.glob("problem_*.json")})
    if not sources:
        parser.error(f"No generator checkpoints found in {args.results}")
    rows = []
    for path in sorted(sources.values()):
        result = json.loads(path.read_text(encoding="utf-8"))
        rows.append(benchmark_row(args.split, result))
    rows.sort(key=lambda row: str(row["problem_number"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
