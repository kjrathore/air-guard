"""Runs the SLM behind a time limit. A timeout or error counts as suspicious, not as safe."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

log = logging.getLogger("air_guard")


@dataclass(frozen=True)
class Detection:
    flagged: bool
    score: float | None  # None if the model did not answer
    status: str          # "ok", "timeout" or "error"
    latency_ms: float


class Detector:
    def __init__(self, load, threshold: float, timeout_ms: float):
        """`load` builds the model. It runs in the same single thread that later uses the GPU."""
        self.threshold, self.timeout = threshold, timeout_ms / 1000
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="slm")
        self.guard = self.worker.submit(load).result()
        self.worker.submit(self.guard.score, "warm up").result()

    def inspect(self, text: str) -> Detection:
        start, score, status = time.perf_counter(), None, "ok"
        job = self.worker.submit(self.guard.score, text)
        try:
            score = job.result(timeout=self.timeout)
        except TimeoutError:
            job.cancel()  # drops it if it has not started yet
            status = "timeout"
        except Exception:
            log.exception("detector failed")
            status = "error"
        flagged = score is None or score >= self.threshold
        return Detection(flagged, score, status, round((time.perf_counter() - start) * 1000, 1))

    def close(self) -> None:
        self.worker.shutdown(cancel_futures=True)
