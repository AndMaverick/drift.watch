"""Replay harness: labeled simulated streams with a known change point, scored for detection delay and false alarms."""
from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Evaluation:
    streams: int
    change_at: int
    shift: float
    false_alarm_streams: int
    detected: int
    missed: int
    mean_delay: float
    median_delay: float

    @property
    def false_alarm_rate(self) -> float:
        return self.false_alarm_streams / self.streams


def evaluate(make: Callable[[], object], streams: int = 200, length: int = 600, change_at: int = 300, shift: float = 1.0, seed: int = 0) -> Evaluation:
    """Run a fresh detector (``update(x) -> truthy`` on alarm) over ``streams`` N(0,1) series whose mean steps to ``shift``
    at ``change_at``. An alarm before the change is a false alarm; the delay is measured to the first alarm after it."""
    rng = random.Random(seed)
    fa, delays, missed = 0, [], 0
    for _ in range(streams):
        det = make()
        false_alarm = False
        hit = None
        for t in range(length):
            x = rng.gauss(shift if t >= change_at else 0.0, 1.0)
            if det.update(x):  # type: ignore[attr-defined]
                if t < change_at:
                    false_alarm = True
                    break
                hit = t - change_at + 1
                break
        fa += false_alarm
        if not false_alarm:
            if hit is None:
                missed += 1
            else:
                delays.append(hit)
    delays.sort()
    mean = sum(delays) / len(delays) if delays else float("nan")
    med = delays[len(delays) // 2] if delays else float("nan")
    return Evaluation(streams, change_at, shift, fa, len(delays), missed, mean, med)
