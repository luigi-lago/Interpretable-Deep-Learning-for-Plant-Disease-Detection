"""Inference timing with warm-up and repeats.

The original comparison timed a single `model.predict` call over the whole test set,
with no warm-up. The first call also pays for graph tracing and memory allocation,
so one run can misstate the steady-state speed. This helper discards warm-up runs
and reports the median of several timed runs.
"""
import statistics
import time
from typing import Callable, Dict


def time_inference(run: Callable[[], object], n_images: int, warmup: int = 1,
                   repeats: int = 3) -> Dict[str, float]:
    """Time `run()` (which must predict `n_images` images) and return seconds and ms/image."""
    for _ in range(warmup):
        run()
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        seconds.append(time.perf_counter() - start)
    median = statistics.median(seconds)
    return {"median_s": median, "min_s": min(seconds), "max_s": max(seconds),
            "ms_per_image": 1000 * median / n_images, "repeats": repeats, "warmup": warmup}
