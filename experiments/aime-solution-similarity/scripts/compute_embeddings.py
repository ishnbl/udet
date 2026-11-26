"""
Compute embeddings for thulthula/AIME-history using Octen/Octen-Embedding-8B.

Text = problem + "\n\nSolution:\n" + solution  (if solution exists, else just problem)

Saves: embeddings.npy  (N, 4096) float32
       metadata.npy    (N,) dicts with year/contest/problem_number/answer/has_solution
"""

import os
import torch
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

MODEL_ID    = "Octen/Octen-Embedding-8B"
DATASET_ID  = "thulthula/AIME-history"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
BATCH_SIZE  = 8


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden_state * mask).sum(1) / mask.sum(1)


def build_text(row):
    prob = row["problem"] or ""
    sol  = row["solution"]
    if sol:
        return prob + "\n\nSolution:\n" + sol
    return prob


def get_embeddings(texts, model, tokenizer, device):
    all_emb = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding"):
        batch = texts[i : i + BATCH_SIZE]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=4096, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**enc)
        emb = mean_pool(out.last_hidden_state, enc["attention_mask"])
        emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
        all_emb.append(emb.cpu().float().numpy())
    return np.concatenate(all_emb, axis=0)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print(f"Loading {DATASET_ID} ...")
    from datasets import Features, Value
    features = Features({"year": Value("int64"), "contest": Value("string"),
                         "problem_number": Value("int64"), "problem": Value("string"),
                         "answer": Value("string"), "solution": Value("string")})
    local = os.environ.get("UDET_AIME_HISTORY")
    ds = (load_dataset("parquet", data_files=local, split="train", features=features) if local
          else load_dataset(DATASET_ID, split="train", features=features))
    print(f"  {len(ds)} problems")

    texts    = [build_text(r) for r in ds]
    metadata = [{
        "year":           int(r["year"]),
        "contest":        r["contest"],
        "problem_number": int(r["problem_number"]),
        "answer":         r["answer"],
        "has_solution":   r["solution"] is not None,
    } for r in ds]

    n_with = sum(1 for m in metadata if m["has_solution"])
    print(f"  {n_with} with solution, {len(texts)-n_with} problem-only")

    print(f"Loading model {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model     = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to(device)
    model.eval()

    emb = get_embeddings(texts, model, tokenizer, device)
    print(f"Embeddings shape: {emb.shape}")

    np.save(os.path.join(OUTPUT_DIR, "embeddings.npy"), emb)
    np.save(os.path.join(OUTPUT_DIR, "metadata.npy"),   np.array(metadata, dtype=object))
    print("Saved embeddings.npy and metadata.npy")


if __name__ == "__main__":
    main()
