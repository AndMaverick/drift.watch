"""Throughput and accuracy of the quantile sketch and the durable store. Run: python benchmarks/bench_sketch.py"""
import bisect
import os
import random
import tempfile
import time

from drift_watch.sketch import QuantileSketch
from drift_watch.state import StateStore


def main() -> None:
    with open("/proc/loadavg") as f:
        print("load:", f.read().strip())
    rng = random.Random(1)
    n = 200_000
    vals = [rng.gauss(0, 1) for _ in range(n)]
    ref = sorted(vals)
    for k in (64, 128, 256):
        sk = QuantileSketch(k)
        t = time.perf_counter()
        sk.extend(vals)
        dt = time.perf_counter() - t
        worst = max(abs(sk.rank(x) - bisect.bisect_right(ref, x)) for x in ref[::2000])
        print(f"k={k}: {n / dt:,.0f} updates/s, items kept {sk.size()}, worst observed rank error {worst} ({worst / n:.4%}), proven bound {sk.error_bound()} ({sk.error_bound() / n:.2%})")
    with tempfile.TemporaryDirectory() as d:
        st = StateStore(os.path.join(d, "b.db"))
        st.create("s", 0, 1, k=64)
        batch = 100
        t = time.perf_counter()
        for i in range(0, 20_000, batch):
            st.observe("s", vals[i:i + batch])
        dt = time.perf_counter() - t
        print(f"durable observe: {20_000 / dt:,.0f} values/s at batch {batch}, {20_000 / batch / dt:,.0f} commits/s (synchronous=FULL)")


if __name__ == "__main__":
    main()
