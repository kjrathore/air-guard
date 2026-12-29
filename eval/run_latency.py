"""Single-request latency of one model on this machine, after warmup.

    python eval/run_latency.py models/stage1
    python eval/run_latency.py models/slm_v2_8bit

Run one model at a time. Every model is timed on the same texts.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from common import load_guard
from transformers import AutoTokenizer

BANDS = [(0, 128), (128, 256), (256, 512), (512, 958)]  # tokens of checked text (Qwen tokenizer)
PER_BAND = 60


def main() -> None:
    path = sys.argv[1]
    tokenizer = AutoTokenizer.from_pretrained("models/slm_v2_8bit")
    # Training text is fine here: only its length matters.
    texts = pd.read_parquet("data/processed_v2/train.parquet").text.sample(6000, random_state=0).tolist()
    lengths = [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]

    guard, rows = load_guard(path), []
    for low, high in BANDS:
        chosen = [t for t, n in zip(texts, lengths) if low < n <= high][:PER_BAND]
        for text in chosen[:10]:
            guard.score(text)
        times = []
        for text in chosen:
            start = time.perf_counter()
            guard.score(text)
            times.append((time.perf_counter() - start) * 1000)
        p50, p95 = np.percentile(times, [50, 95])
        rows.append({"model": Path(path).name, "tokens": f"{low}-{high}", "requests": len(times),
                     "p50_ms": round(float(p50), 1), "p95_ms": round(float(p95), 1), "max_ms": round(max(times), 1)})
        print(rows[-1], flush=True)
    Path("results").mkdir(exist_ok=True)
    Path(f"results/latency_{Path(path).name}.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
