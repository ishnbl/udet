"""
Compute text embeddings for problems in thulthula/MATH-UDET-1
using Octen/Octen-Embedding-8B and save to disk.
"""

import os
import torch
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm

MODEL_ID = "Octen/Octen-Embedding-8B"
DATASET_ID = "thulthula/AIME-history-questions"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
EMBEDDINGS_PATH = os.path.join(OUTPUT_DIR, "embeddings.npy")
METADATA_PATH = os.path.join(OUTPUT_DIR, "metadata.npy")
BATCH_SIZE = 8


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden_state * mask).sum(1) / mask.sum(1)


def get_embeddings(texts: list[str], model, tokenizer, device: str) -> np.ndarray:
    all_embeddings = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Embedding"):
        batch = texts[i : i + BATCH_SIZE]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=2048,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            out = model(**encoded)
        emb = mean_pool(out.last_hidden_state, encoded["attention_mask"])
        emb = torch.nn.functional.normalize(emb, p=2, dim=-1)
        all_embeddings.append(emb.cpu().float().numpy())
    return np.concatenate(all_embeddings, axis=0)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print(f"Loading dataset {DATASET_ID} ...")
    local = os.environ.get("UDET_AIME_HISTORY")
    ds = load_dataset("parquet", data_files=local) if local else load_dataset(DATASET_ID)
    # Combine all splits
    problems, metadata = [], []
    for split_name, split in ds.items():
        for row in split:
            problem_text = row.get("problem") or row.get("question") or row.get("Question") or ""
            problems.append(problem_text)
            metadata.append({"split": split_name, **{k: v for k, v in row.items() if k != "problem"}})

    print(f"Total problems: {len(problems)}")

    print(f"Loading model {MODEL_ID} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to(device)
    model.eval()

    embeddings = get_embeddings(problems, model, tokenizer, device)
    print(f"Embeddings shape: {embeddings.shape}")

    np.save(EMBEDDINGS_PATH, embeddings)
    np.save(METADATA_PATH, np.array(metadata, dtype=object))
    print(f"Saved embeddings -> {EMBEDDINGS_PATH}")
    print(f"Saved metadata  -> {METADATA_PATH}")


if __name__ == "__main__":
    main()
