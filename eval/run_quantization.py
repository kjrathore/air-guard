"""Does quantization cost accuracy? Uses development data only, never the test sets.

    python eval/run_quantization.py models/slm_v2_fp16 models/slm_v2_8bit models/slm_v2_4bit

The first model is the reference for "decisions changed".
"""

import json
import sys
from pathlib import Path

import pandas as pd
from common import threshold_at_fpr
from sklearn.metrics import average_precision_score

from air_guard.stage2 import SLMGuard

DATA = Path("data/processed_v2")


def main() -> None:
    dev, validation, calibration = (
        pd.read_parquet(DATA / f"{n}.parquet") for n in ("dev_select", "validation", "dev_calibration"))
    y, rows, reference = dev.label.to_numpy(), [], None
    for path in sys.argv[1:]:
        guard = SLMGuard(path)
        d, v, c = (guard.score_many(df.text.tolist()) for df in (dev, validation, calibration))
        old, new = guard.config["threshold_1pct_fpr"], threshold_at_fpr(c)
        reference = d if reference is None else reference
        rows.append({
            "model": Path(path).name,
            "unseen_pr_auc": average_precision_score(y, d),
            "validation_pr_auc": average_precision_score(validation.label, v),
            "recall@colab_thr": (d[y == 1] >= old).mean(), "fpr@colab_thr": (d[y == 0] >= old).mean(),
            "own_thr": new, "recall@own_thr": (d[y == 1] >= new).mean(), "fpr@own_thr": (d[y == 0] >= new).mean(),
            "decisions_changed": int(((d >= old) != (reference >= old)).sum()),
        })
    print(pd.DataFrame(rows).set_index("model").round(4).T.to_string())
    Path("results").mkdir(exist_ok=True)
    Path("results/quantization.json").write_text(json.dumps(rows, indent=2, default=float))


if __name__ == "__main__":
    main()
