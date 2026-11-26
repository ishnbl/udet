"""Plot best-prior AIME similarity and compare it with answer recovery."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from summarize import DELETIONS, is_hit, read_results


def benchmark_key(year, contest, problem_number):
    return f"AIME{year % 100:02d}", str(problem_number - 1 + (15 if contest == "AIME II" else 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem-only", required=True, type=Path)
    parser.add_argument("--with-solutions", required=True, type=Path)
    parser.add_argument("--evaluation-results", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start-year", type=int, default=2020)
    args = parser.parse_args()

    import matplotlib.pyplot as plt
    from scipy.stats import pointbiserialr

    evaluated, hit = set(), set()
    for (_, split, number, variant), row in read_results(args.evaluation_results or []).items():
        if split.startswith("AIME") and variant in DELETIONS and not row.get("error"):
            evaluated.add((split, number))
            if is_hit(row):
                hit.add((split, number))

    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    for path, label in ((args.problem_only, "Problem text"), (args.with_solutions, "Problem and solution")):
        years = defaultdict(list)
        paired = []
        for row in json.loads(path.read_text(encoding="utf-8")):
            matches = row["top3_prior_matches"]
            if not matches:
                continue
            score = matches[0]["similarity"]
            if row["year"] >= args.start_year:
                years[row["year"]].append(score)
            key = benchmark_key(row["year"], row["contest"], row["problem_number"])
            if key in evaluated:
                paired.append((key in hit, score))
        if not years:
            parser.error(f"No nearest-prior similarities from {args.start_year} onward in {path}")
        x = sorted(years)
        ax.plot(x, [sum(years[y]) / len(years[y]) for y in x], marker="o", label=label)
        if paired and len({pair[0] for pair in paired}) > 1 and len({pair[1] for pair in paired}) > 1:
            r, p = pointbiserialr(*zip(*paired))
            print(f"{label}: r={r:.4f}, p={p:.4f}, n={len(paired)}")
    ax.set(xlabel="AIME year", ylabel="Mean best-prior cosine similarity")
    ax.legend()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
