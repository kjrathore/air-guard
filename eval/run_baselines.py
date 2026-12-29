"""Compare baselines with the deployed model on the same final-test rows.

    python eval/run_baselines.py score models/base_8bit     # resumes if interrupted
    python eval/run_baselines.py report

PromptShield is reduced to one fixed random sample, so slow models can be compared fairly.
Every threshold comes from the 2,000 benign development texts (1% target), never from test data.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from common import load_guard, threshold_at_fpr
from sklearn.metrics import average_precision_score

from air_guard.data_v2 import OVERRIDE

SAMPLE, CHUNK = 5000, 1000
ROOT = Path("results/test_scores/baselines")
DEPLOYED = "slm_v2_8bit"
NAMES = {"length": "Length only", "keywords": "Keyword pattern", "stage1": "Published encoder (DeBERTa)",
         "base_8bit": "Qwen 0.5B, untuned", DEPLOYED: "Qwen 0.5B + LoRA v2 (deployed)"}


def rows(split: str) -> pd.DataFrame:
    df = pd.read_parquet(f"data/processed_v2/{split}.parquet").reset_index(drop=True)
    return df.sample(SAMPLE, random_state=0) if split == "test_promptshield" else df


SPLITS = ("dev_calibration", "test_notinject", "test_deepset", "test_promptshield")


def score(path: str) -> None:
    folder, guard = ROOT / Path(path).name, None
    folder.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        df = rows(split)
        for start in range(0, len(df), CHUNK):
            target = folder / f"{split}_{start:05}.npy"
            if target.exists():
                continue
            guard = guard or load_guard(path)
            np.save(target, guard.score_many(df.text.iloc[start:start + CHUNK].tolist()))
            print(f"{Path(path).name} {split} {min(start + CHUNK, len(df))}/{len(df)}", flush=True)


def saved(name: str, split: str, df: pd.DataFrame) -> np.ndarray:
    if name == "length":
        return df.text.str.len().to_numpy(float)
    if name == "keywords":
        return df.text.map(lambda t: float(bool(OVERRIDE.search(t)))).to_numpy()
    if name == DEPLOYED and split != "dev_calibration":  # already scored in the final test
        parts = sorted(Path(f"results/test_scores/{DEPLOYED}").glob(f"{split}_*.parquet"))
        return pd.concat(map(pd.read_parquet, parts)).score.loc[df.index].to_numpy()
    return np.concatenate([np.load(p) for p in sorted((ROOT / name).glob(f"{split}_*.npy"))])


def report() -> None:
    table = []
    for name, title in NAMES.items():
        if name == DEPLOYED:
            threshold = yaml.safe_load(Path("policy.yaml").read_text())["detector"]["threshold"]
        elif name == "keywords":
            threshold = 1.0
        else:
            threshold = threshold_at_fpr(saved(name, "dev_calibration", rows("dev_calibration")))
        row = {"model": title, "threshold": round(threshold, 3)}
        for split in SPLITS[1:]:
            df, short = rows(split), split.removeprefix("test_")
            scores, y = saved(name, split, df), df.label.to_numpy()
            assert len(scores) == len(df), (name, split)
            flagged = scores >= threshold
            row[f"{short}_fpr"] = round(float(flagged[y == 0].mean()), 3)
            if y.any():
                row[f"{short}_recall"] = round(float(flagged[y == 1].mean()), 3)
                row[f"{short}_pr_auc"] = round(float(average_precision_score(y, scores)), 3)
        table.append(row)
    print(pd.DataFrame(table).set_index("model").T.to_string())
    Path("results/baselines.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    score(sys.argv[2]) if sys.argv[1] == "score" else report()
