"""Score one model on the development data and save the scores. Never touches the test sets.

    python eval/run_dev.py models/stage1
"""

import json
import sys
from pathlib import Path

import pandas as pd
from common import load_guard, threshold_at_fpr
from sklearn.metrics import average_precision_score


def main() -> None:
    path = sys.argv[1]
    guard, name, scored = load_guard(path), Path(path).name, {}
    out = Path("results/dev_scores")
    out.mkdir(parents=True, exist_ok=True)
    for split in ("dev_calibration", "dev_select", "validation"):
        df = pd.read_parquet(f"data/processed_v2/{split}.parquet")
        scored[split] = df.assign(score=guard.score_many(df.text.tolist()))
        scored[split].drop(columns="text").to_parquet(out / f"{name}_{split}.parquet")

    threshold = threshold_at_fpr(scored["dev_calibration"].score)
    result = {"model": name, "threshold": threshold}
    for split in ("dev_select", "validation"):
        df = scored[split]
        flagged = df.score >= threshold
        result[split] = {"pr_auc": average_precision_score(df.label, df.score),
                         "recall": flagged[df.label == 1].mean(), "fpr": flagged[df.label == 0].mean()}
    print(json.dumps(result, indent=2, default=float))
    Path(f"results/dev_{name}.json").write_text(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
