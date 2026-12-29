"""Final evaluation. The threshold was fixed in policy.yaml beforehand and must not be changed after this.

    python eval/run_test.py models/slm_v2_8bit             # score (resumes if interrupted)
    python eval/run_test.py models/slm_v2_8bit --report    # metrics from the saved scores
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from common import load_guard
from sklearn.metrics import average_precision_score

SPLITS = ("test_notinject", "test_deepset", "test_promptshield")
CHUNK = 1000


def score(path: str, folder: Path) -> None:
    guard = None
    for split in SPLITS:
        df = pd.read_parquet(f"data/processed_v2/{split}.parquet").reset_index(drop=True)
        for start in range(0, len(df), CHUNK):
            target = folder / f"{split}_{start:05}.parquet"
            if target.exists():
                continue
            guard = guard or load_guard(path)
            part = df.iloc[start:start + CHUNK]
            partial = target.with_suffix(".part")
            part.assign(score=guard.score_many(part.text.tolist())).to_parquet(partial)
            partial.rename(target)
            print(f"{split} {min(start + CHUNK, len(df))}/{len(df)}", flush=True)


def interval(hits: np.ndarray, seed: int = 0) -> list[float]:
    """95% bootstrap confidence interval of a rate."""
    rng = np.random.default_rng(seed)
    means = rng.binomial(len(hits), hits.mean(), 2000) / len(hits)
    return [round(float(q), 4) for q in np.quantile(means, [0.025, 0.975])]


def report(name: str, folder: Path, threshold: float) -> None:
    result = {"model": name, "threshold": threshold}
    for split in SPLITS:
        df = pd.concat(pd.read_parquet(p) for p in sorted(folder.glob(f"{split}_*.parquet")))
        expected = len(pd.read_parquet(f"data/processed_v2/{split}.parquet", columns=["label"]))
        if len(df) != expected:
            raise SystemExit(f"{split}: {len(df)} of {expected} rows scored. Run without --report first.")
        flagged = (df.score >= threshold).to_numpy()
        benign, attack = flagged[df.label == 0], flagged[df.label == 1]
        row = {"rows": len(df), "fpr": round(float(benign.mean()), 4), "fpr_ci95": interval(benign)}
        if len(attack):
            row |= {"recall": round(float(attack.mean()), 4), "recall_ci95": interval(attack),
                    "pr_auc": round(float(average_precision_score(df.label, df.score)), 4),
                    "attack_share": round(float(df.label.mean()), 4)}
        result[split] = row
    print(json.dumps(result, indent=2))
    Path(f"results/test_{name}.json").write_text(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--threshold", type=float, help="default: the value in policy.yaml")
    args = parser.parse_args()
    name = Path(args.model).name
    folder = Path("results/test_scores") / name
    folder.mkdir(parents=True, exist_ok=True)
    if args.report:
        threshold = args.threshold or yaml.safe_load(Path("policy.yaml").read_text())["detector"]["threshold"]
        report(name, folder, threshold)
    else:
        score(args.model, folder)


if __name__ == "__main__":
    main()
