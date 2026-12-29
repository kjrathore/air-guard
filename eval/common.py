"""Shared by the evaluation scripts."""

from pathlib import Path

import numpy as np


def load_guard(path: str):
    """Load stage 1 or stage 2, depending on what the folder contains."""
    if (Path(path) / "onnx").exists():
        from air_guard.stage1 import EncoderGuard
        return EncoderGuard(path)
    from air_guard.stage2 import SLMGuard
    return SLMGuard(path)


def threshold_at_fpr(benign_scores, target=0.01) -> float:
    """Lowest threshold whose FPR is <= target, flagging when score >= threshold."""
    ranked = np.sort(benign_scores)[::-1]
    return float(np.nextafter(ranked[int(target * len(ranked))], np.inf))
