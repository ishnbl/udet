"""Read the hosted benchmark or rows exported from a local generation run."""

import json
import os
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset


def load_benchmark(dataset_id):
    local_file = os.environ.get("UDET_DATA_FILE")
    if not local_file:
        return load_dataset(dataset_id)

    splits = defaultdict(list)
    with Path(local_file).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                splits[row["split"]].append(row)
    if not splits:
        raise ValueError(f"No benchmark rows in {local_file}")
    return splits
