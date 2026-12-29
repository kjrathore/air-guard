"""Would a cascade beat the SLM alone? Uses saved development scores, so no model is loaded.

    python eval/compare_cascade.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from common import threshold_at_fpr

SPLITS = ("dev_calibration", "dev_select", "validation")
LOW_MISS = 0.01   # stage 1 may wrongly dismiss at most this share of attacks
HIGH_FPR = 0.002  # stage 1 may directly block at most this share of benign text


def main() -> None:
    folder = Path("results/dev_scores")
    data = {}
    for split in SPLITS:
        slm = pd.read_parquet(folder / f"slm_v2_8bit_{split}.parquet")
        encoder = pd.read_parquet(folder / f"stage1_{split}.parquet")
        assert (slm.index == encoder.index).all() and (slm.label == encoder.label).all()
        data[split] = slm.assign(slm=slm.score, encoder=encoder.score)

    benign = data["dev_calibration"]
    slm_t, encoder_t = threshold_at_fpr(benign.slm), threshold_at_fpr(benign.encoder)
    high = threshold_at_fpr(benign.encoder, HIGH_FPR)
    attacks = pd.concat([data["dev_select"], data["validation"]]).query("label == 1")
    low = float(np.quantile(attacks.encoder, LOW_MISS))  # chosen on the same rows: favors the cascade

    # With so few false alarms allowed, "either flags" needs a stricter level for each model.
    slm_half, encoder_half = threshold_at_fpr(benign.slm, 0.005), threshold_at_fpr(benign.encoder, 0.005)
    systems = {
        "SLM alone": lambda d: d.slm >= slm_t,
        "Stage 1 alone": lambda d: d.encoder >= encoder_t,
        "Cascade": lambda d: (d.encoder >= high) | ((d.encoder > low) & (d.slm >= slm_t)),
        "Either flags (runs both)": lambda d: (d.slm >= slm_half) | (d.encoder >= encoder_half),
    }
    rows = []
    for name, rule in systems.items():
        row = {"system": name, "calibration_fpr": rule(benign).mean()}
        for split in ("dev_select", "validation"):
            d, hit = data[split], rule(data[split])
            row |= {f"{split}_recall": hit[d.label == 1].mean(), f"{split}_fpr": hit[d.label == 0].mean()}
        rows.append(row)
    print(pd.DataFrame(rows).set_index("system").round(3).T.to_string())

    escalated = {s: float(((d.encoder > low) & (d.encoder < high))[d.label == 0].mean()) for s, d in data.items()}
    print("\nbenign text escalated to the SLM:", {k: round(v, 3) for k, v in escalated.items()})
    Path("results/cascade_comparison.json").write_text(
        json.dumps({"systems": rows, "benign_escalated": escalated}, indent=2, default=float))


if __name__ == "__main__":
    main()
