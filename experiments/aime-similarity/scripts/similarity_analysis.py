"""Report nearest-prior AIME cosine similarities and threshold pairs."""

import os
import numpy as np
import json
from pathlib import Path
from collections import defaultdict
from datasets import load_dataset

DIR         = Path(__file__).parent
EXPERIMENT  = DIR.parent          # aime-similarity/
RESULTS_DIR = EXPERIMENT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
THRESHOLD = 0.84
TOP_N = 3

# ── helpers ───────────────────────────────────────────────────────────────────
def order_key(m):
    return (m["year"], {"AIME": 0, "AIME I": 1, "AIME II": 2}.get(m["contest"], 1), m["problem_number"])

def label(m):
    return f"{m['year']} {m['contest']} P{m['problem_number']}"

# ── load ──────────────────────────────────────────────────────────────────────
print("Loading embeddings and metadata ...")
emb = np.load(RESULTS_DIR / "embeddings.npy").astype(np.float32)
meta = np.load(RESULTS_DIR / "metadata.npy", allow_pickle=True)

local = os.environ.get("UDET_AIME_HISTORY")
ds = (load_dataset("parquet", data_files=local, split="train") if local
      else load_dataset("thulthula/AIME-history-questions", split="train"))
problems = ds["problem"]

indices  = sorted(range(len(meta)), key=lambda i: order_key(meta[i]))
emb_ord  = emb[indices]
meta_ord = [meta[i] for i in indices]
prob_ord = [problems[i] for i in indices]

norms   = np.linalg.norm(emb_ord, axis=1, keepdims=True)
emb_ord = emb_ord / np.clip(norms, 1e-8, None)
N = len(emb_ord)

years     = [int(m["year"])            for m in meta_ord]
contests  = [m["contest"]              for m in meta_ord]
prob_nums = [int(m["problem_number"])  for m in meta_ord]
answers   = [m["answer"]               for m in meta_ord]

# ── full sim matrix ───────────────────────────────────────────────────────────
print(f"Computing {N}x{N} similarity matrix ...")
sim_matrix = (emb_ord @ emb_ord.T).astype(np.float32)
np.fill_diagonal(sim_matrix, 0.0)

# ── per-problem top-3 prior matches → results.json ───────────────────────────
print("Building results.json ...")
results = []
for i in range(N):
    sims_prior = sim_matrix[i, :i] if i > 0 else np.array([])
    top3 = []
    if len(sims_prior) > 0:
        top_idx = np.argsort(sims_prior)[::-1][:TOP_N]
        for j in top_idx:
            top3.append({
                "year":           years[j],
                "contest":        contests[j],
                "problem_number": prob_nums[j],
                "answer":         answers[j],
                "problem":        prob_ord[j],
                "similarity":     round(float(sims_prior[j]), 4),
            })
    results.append({
        "year":           years[i],
        "contest":        contests[i],
        "problem_number": prob_nums[i],
        "answer":         answers[i],
        "problem":        prob_ord[i],
        "top3_prior_matches": top3,
    })

with open(RESULTS_DIR / "results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved -> results.json  ({N} entries)")

# ── threshold pairs ───────────────────────────────────────────────────────────
pairs = []
for i in range(1, N):
    for j in np.flatnonzero(sim_matrix[i, :i] >= THRESHOLD):
        s = float(sim_matrix[i, j])
        if s < THRESHOLD:
            continue
        pairs.append({
            "sim": round(s, 4),
            "query": {"year": years[i], "contest": contests[i], "problem_number": prob_nums[i], "answer": answers[i], "problem": prob_ord[i]},
            "match": {"year": years[j], "contest": contests[j], "problem_number": prob_nums[j], "answer": answers[j], "problem": prob_ord[j]},
        })
pairs.sort(key=lambda x: -x["sim"])
print(f"Found {len(pairs)} pairs >= {THRESHOLD}")

with open(RESULTS_DIR / "similar_pairs.jsonl", "w") as f:
    for p in pairs:
        f.write(json.dumps(p) + "\n")

with open(RESULTS_DIR / "top_similar.txt", "w") as f:
    for p in pairs[:100]:
        q, m = p["query"], p["match"]
        f.write(f"{'='*80}\n")
        f.write(f"SIM   : {p['sim']:.4f}\n")
        f.write(f"QUERY : {q['year']} {q['contest']} P{q['problem_number']} (ans={q['answer']})\n        {q['problem'][:300]}\n")
        f.write(f"MATCH : {m['year']} {m['contest']} P{m['problem_number']} (ans={m['answer']})\n        {m['problem'][:300]}\n\n")

print("\nTop 10 pairs:")
for p in pairs[:10]:
    q, m = p["query"], p["match"]
    print(f"  {p['sim']:.4f}  {q['year']} {q['contest']} P{q['problem_number']}  <->  {m['year']} {m['contest']} P{m['problem_number']}")


print(f"Pairs at or above {THRESHOLD} with the same answer: " +
      str(sum(str(p["query"]["answer"]).strip() == str(p["match"]["answer"]).strip() for p in pairs)))

by_year = defaultdict(list)
for row in results:
    if row["top3_prior_matches"]:
        by_year[row["year"]].append(row["top3_prior_matches"][0]["similarity"])
for year, scores in sorted(by_year.items()):
    print(f"{year}: mean best-prior cosine = {np.mean(scores):.4f}")
