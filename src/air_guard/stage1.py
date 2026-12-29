"""Stage 1: a pretrained DeBERTa injection classifier, running on the CPU with ONNX Runtime.

Download once:
    hf download protectai/deberta-v3-base-prompt-injection-v2 --include "onnx/*" \\
        --revision 90c9989b1a342275dd0d1a95aad283c04e075671 --local-dir models/stage1
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

MAX_TOKENS = 512
OVERLAP = 64


class EncoderGuard:
    """Scores text as logit(injection) - logit(safe). Higher = more likely an attack."""

    def __init__(self, path: str | Path = "models/stage1", threads: int = 4):
        folder = Path(path) / "onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(folder / "model.onnx", options, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.window = MAX_TOKENS - 2  # room for [CLS] and [SEP]

    def sequences(self, text: str) -> list[list[int]]:
        content = self.tokenizer(text, add_special_tokens=False, split_special_tokens=True, verbose=False)["input_ids"]
        starts = range(0, max(len(content) - OVERLAP, 1), self.window - OVERLAP)
        cls, sep = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
        return [[cls, *content[s:s + self.window], sep] for s in starts]

    def _margins(self, batch: list[list[int]]) -> np.ndarray:
        width = max(map(len, batch))
        ids = np.full((len(batch), width), self.tokenizer.pad_token_id, dtype=np.int64)
        mask = np.zeros_like(ids)
        for row, seq in enumerate(batch):
            ids[row, :len(seq)], mask[row, :len(seq)] = seq, 1
        feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        logits = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        return logits[:, 1] - logits[:, 0]

    def score(self, text: str) -> float:
        return float(max(self._margins([seq])[0] for seq in self.sequences(text)))

    def score_many(self, texts: list[str], token_budget: int = 4096) -> np.ndarray:
        return score_batched(self, texts, token_budget)


def score_batched(guard, texts: list[str], token_budget: int) -> np.ndarray:
    """Score many texts in batches of similar length. The highest window score wins."""
    items = [(seq, row) for row, text in enumerate(texts) for seq in guard.sequences(text)]
    items.sort(key=lambda item: len(item[0]))
    scores, start = np.full(len(texts), -np.inf), 0
    while start < len(items):
        end = start + 1
        while end < len(items) and (end - start + 1) * len(items[end][0]) <= token_budget:
            end += 1
        margins = guard._margins([seq for seq, _ in items[start:end]])
        for (_, row), margin in zip(items[start:end], margins):
            scores[row] = max(scores[row], margin)
        start = end
    return scores
