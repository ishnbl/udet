"""
Build thulthula/AIME-history-questions

Sources:
  - gneubig/aime-1983-2024  : years 1983-2024
  - thulthula/MATH-UDET-1   : AIME25 and AIME26 splits (years 2025, 2026)

Output schema (single 'train' split):
  year            : int
  contest         : str  — "AIME" (pre-2000) | "AIME I" | "AIME II"
  problem_number  : int  — 1-indexed
  problem         : str
  answer          : str
"""

from datasets import load_dataset, Dataset
import argparse




def build_rows_from_gneubig() -> list[dict]:
    ds = load_dataset("gneubig/aime-1983-2024", split="train")
    rows = []
    for row in ds:
        part = row["Part"]
        if part is None:
            contest = "AIME"
        else:
            contest = f"AIME {part}"
        rows.append({
            "year": int(row["Year"]),
            "contest": contest,
            "problem_number": int(row["Problem Number"]),
            "problem": row["Question"],
            "answer": str(row["Answer"]),
        })
    return rows


def build_rows_from_udet(split_name: str, year: int) -> list[dict]:
    ds = load_dataset("thulthula/MATH-UDET-1", split=split_name)
    rows = []
    for row in ds:
        idx = int(row["problem_number"])
        # 0-14 → AIME I problems 1-15 | 15-29 → AIME II problems 1-15
        if idx < 15:
            contest = "AIME I"
            prob_num = idx + 1
        else:
            contest = "AIME II"
            prob_num = idx - 15 + 1
        rows.append({
            "year": year,
            "contest": contest,
            "problem_number": prob_num,
            "problem": row["original_problem"],
            "answer": str(row["original_answer"]),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Build a local AIME history dataset")
    parser.add_argument("output", help="Output Parquet path")
    args = parser.parse_args()

    print("Loading gneubig/aime-1983-2024 ...")
    rows = build_rows_from_gneubig()
    print(f"  {len(rows)} problems from 1983-2024")

    print("Loading MATH-UDET-1 AIME25 ...")
    rows25 = build_rows_from_udet("AIME25", 2025)
    print(f"  {len(rows25)} problems from 2025")

    print("Loading MATH-UDET-1 AIME26 ...")
    rows26 = build_rows_from_udet("AIME26", 2026)
    print(f"  {len(rows26)} problems from 2026")

    all_rows = rows + rows25 + rows26
    all_rows.sort(key=lambda r: (r["year"], r["contest"], r["problem_number"]))

    print(f"\nTotal problems: {len(all_rows)}")
    years = sorted(set(r["year"] for r in all_rows))
    print(f"Year range: {years[0]} – {years[-1]}")

    dataset = Dataset.from_list(all_rows)
    print(f"\nDataset:\n{dataset}")

    dataset.to_parquet(args.output)
    print("Done.")


if __name__ == "__main__":
    main()
