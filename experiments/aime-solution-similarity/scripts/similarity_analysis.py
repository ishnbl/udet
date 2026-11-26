"""Report nearest-prior AIME cosine similarities and threshold pairs."""

import os
import numpy as np
import json
from pathlib import Path
from collections import defaultdict
from datasets import load_dataset

DIR         = Path(__file__).parent
EXPERIMENT  = DIR.parent          # aime-solution-similarity/
RESULTS_DIR = EXPERIMENT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
THRESHOLD = 0.84
TOP_N     = 3

def order_key(m):
    return (m["year"], {"AIME":0,"AIME I":1,"AIME II":2}.get(m["contest"],1), m["problem_number"])

def lbl(m):
    return f"{m['year']} {m['contest']} P{m['problem_number']}"

# ── load ──────────────────────────────────────────────────────────────────────
print("Loading embeddings ...")
emb = np.load(RESULTS_DIR / "embeddings.npy").astype(np.float32)
meta = np.load(RESULTS_DIR / "metadata.npy", allow_pickle=True)

print("Loading dataset ...")
from datasets import Features, Value
_feat = Features({"year": Value("int64"), "contest": Value("string"),
                  "problem_number": Value("int64"), "problem": Value("string"),
                  "answer": Value("string"), "solution": Value("string")})
local = os.environ.get("UDET_AIME_HISTORY")
ds = (load_dataset("parquet", data_files=local, split="train", features=_feat) if local
      else load_dataset("thulthula/AIME-history", split="train", features=_feat))
problems = ds["problem"]
solutions= ds["solution"]

indices  = sorted(range(len(meta)), key=lambda i: order_key(meta[i]))
emb_ord  = emb[indices]
meta_ord = [meta[i] for i in indices]
prob_ord = [problems[i] for i in indices]
sol_ord  = [solutions[i] for i in indices]

norms    = np.linalg.norm(emb_ord, axis=1, keepdims=True)
emb_ord  = emb_ord / np.clip(norms, 1e-8, None)
N        = len(emb_ord)

years     = [int(m["year"])           for m in meta_ord]
contests  = [m["contest"]             for m in meta_ord]
prob_nums = [int(m["problem_number"]) for m in meta_ord]
answers   = [m["answer"]              for m in meta_ord]
has_sol   = [bool(m["has_solution"])  for m in meta_ord]

# ── full sim matrix ───────────────────────────────────────────────────────────
print("Computing similarity matrix ...")
sim_matrix = (emb_ord @ emb_ord.T).astype(np.float32)
np.fill_diagonal(sim_matrix, 0.0)

# ── results.json — top-3 prior matches per problem ────────────────────────────
print("Building results.json ...")
results = []
for i in range(N):
    sims_prior = sim_matrix[i, :i] if i > 0 else np.array([])
    top3 = []
    if len(sims_prior):
        for j in np.argsort(sims_prior)[::-1][:TOP_N]:
            top3.append({
                "year": years[j], "contest": contests[j],
                "problem_number": prob_nums[j], "answer": answers[j],
                "has_solution": has_sol[j],
                "problem": prob_ord[j],
                "solution": sol_ord[j],
                "similarity": round(float(sims_prior[j]), 4),
            })
    results.append({
        "year": years[i], "contest": contests[i],
        "problem_number": prob_nums[i], "answer": answers[i],
        "has_solution": has_sol[i],
        "problem": prob_ord[i], "solution": sol_ord[i],
        "top3_prior_matches": top3,
    })

with open(RESULTS_DIR / "results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"Saved results.json ({N} entries)")

# ── similar pairs ─────────────────────────────────────────────────────────────
pairs = []
lbl_map = {lbl(meta_ord[k]): k for k in range(N)}
for i in range(1, N):
    for j in np.flatnonzero(sim_matrix[i, :i] >= THRESHOLD):
        s = float(sim_matrix[i, j])
        if s < THRESHOLD: continue
        pairs.append({"sim": round(s, 4),
            "query": {"year":years[i],"contest":contests[i],"problem_number":prob_nums[i],"answer":answers[i],"problem":prob_ord[i],"solution":sol_ord[i]},
            "match": {"year":years[j],"contest":contests[j],"problem_number":prob_nums[j],"answer":answers[j],"problem":prob_ord[j],"solution":sol_ord[j]}})
pairs.sort(key=lambda x: -x["sim"])
print(f"Found {len(pairs)} pairs >= {THRESHOLD}")

with open(RESULTS_DIR / "similar_pairs.jsonl", "w") as f:
    for p in pairs: f.write(json.dumps(p) + "\n")

with open(RESULTS_DIR / "top_similar.txt", "w") as f:
    for p in pairs[:100]:
        q,m = p["query"],p["match"]
        f.write(f"{'='*80}\nSIM: {p['sim']:.4f}\n")
        f.write(f"QUERY: {q['year']} {q['contest']} P{q['problem_number']} ans={q['answer']}\n  {q['problem'][:250]}\n")
        f.write(f"MATCH: {m['year']} {m['contest']} P{m['problem_number']} ans={m['answer']}\n  {m['problem'][:250]}\n\n")

print("\nTop 10:")
for p in pairs[:10]:
    q,m = p["query"],p["match"]
    print(f"  {p['sim']:.4f}  {q['year']} {q['contest']} P{q['problem_number']}  <->  {m['year']} {m['contest']} P{m['problem_number']}")

print(f"Pairs at or above {THRESHOLD} with the same answer: " +
      str(sum(str(p["query"]["answer"]).strip() == str(p["match"]["answer"]).strip() for p in pairs)))

by_year = defaultdict(list)
for row in results:
    if row["top3_prior_matches"]:
        by_year[row["year"]].append(row["top3_prior_matches"][0]["similarity"])
for year, scores in sorted(by_year.items()):
    print(f"{year}: mean best-prior cosine = {np.mean(scores):.4f}")
