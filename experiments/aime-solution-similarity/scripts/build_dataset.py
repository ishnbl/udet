"""
Build thulthula/AIME-history

Sources:
  thulthula/AIME-history-questions  : 993 problems 1983–2026 (year, contest, problem_number, problem, answer)
  AI-MO/aimo-validation-aime        : solutions for 2022 I+II, 2023 I+II, 2024 I+II (90 problems)

Schema:
  year, contest, problem_number, problem, answer, solution (str | None)

"""

import re
import argparse
from datasets import load_dataset, Dataset


def parse_url(url):
    m = re.search(r'(\d{4})_AIME_(I+)_Problems/Problem_(\d+)', url)
    if m:
        return int(m.group(1)), "AIME " + m.group(2), int(m.group(3))
    return None, None, None

def main():
    parser = argparse.ArgumentParser(description="Build a local AIME history dataset")
    parser.add_argument("output", help="Output Parquet path")
    parser.add_argument("--questions", help="Local question-history Parquet file")
    args = parser.parse_args()

    print("Loading thulthula/AIME-history-questions ...")
    base = (load_dataset("parquet", data_files=args.questions, split="train") if args.questions
            else load_dataset("thulthula/AIME-history-questions", split="train"))
    print(f"  {len(base)} problems")

    print("Loading AI-MO/aimo-validation-aime ...")
    sol_ds = load_dataset("AI-MO/aimo-validation-aime", split="train")

    # Build solution lookup: (year, contest, problem_number) -> solution
    sol_map = {}
    for row in sol_ds:
        y, c, p = parse_url(row["url"])
        if y:
            sol_map[(y, c, p)] = row["solution"]
    print(f"  {len(sol_map)} solutions loaded (2022–2024)")

    rows = []
    with_sol = 0
    for row in base:
        key = (int(row["year"]), row["contest"], int(row["problem_number"]))
        sol = sol_map.get(key, None)
        if sol:
            with_sol += 1
        rows.append({
            "year":           int(row["year"]),
            "contest":        row["contest"],
            "problem_number": int(row["problem_number"]),
            "problem":        row["problem"],
            "answer":         row["answer"],
            "solution":       sol,
        })

    rows.sort(key=lambda r: (r["year"], {"AIME":0,"AIME I":1,"AIME II":2}.get(r["contest"],1), r["problem_number"]))
    print(f"\nTotal: {len(rows)} problems ({with_sol} with solutions, {len(rows)-with_sol} without)")

    dataset = Dataset.from_list(rows)
    print(dataset)
    dataset.to_parquet(args.output)
    print("Done.")

if __name__ == "__main__":
    main()
