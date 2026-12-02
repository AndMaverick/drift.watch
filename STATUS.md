# Status

Measured on 2026-12-02 in the development container (2 shared CPUs, other jobs running).

| Item | Value |
|---|---|
| Product source (`git ls-files 'drift_watch/*.py'`) | 1,600 physical lines, 1,359 non-blank |
| Test source (`git ls-files 'tests/*.py'`) | 894 physical lines, 751 non-blank |
| Tests | 85 collected, 85 passed, 0 failed (66 original plus 19 new) |
| Duration | 15.8 to 19.1 s per full run, load average 1.3 (`uptime` at start of the run) |
| Coverage (`coverage run --source=drift_watch`) | 97% total; sketch 95%, sequential 97%, state 94%, evaluate 100% |
| Lint and types | `ruff check` clean, `mypy --strict drift_watch` clean |

Test count note: the baseline suite had 66 tests per its README and the new modules add 19 (`tests/test_sketch_sequential.py`, `tests/test_state.py`); the original test files are unmodified.

## Benchmarks (`benchmarks/bench_sketch.py`, load average 1.37 at start)

| Case | Result |
|---|---|
| Sketch k=64, 200,000 normal values | 2.14 M updates/s, 192 items kept, worst observed rank error 1.70%, proven bound 18.06% |
| Sketch k=128 | 3.72 M updates/s, 384 items kept, observed 0.97%, bound 8.25% |
| Sketch k=256 | 3.61 M updates/s, 704 items kept, observed 0.52%, bound 3.73% |
| Durable `observe`, batch of 100, `synchronous=FULL` | 84,775 values/s, 848 commits/s |

The proven bound is a worst case and is loose by 5 to 20 times against what was observed.

## Detector replay (`python -m drift_watch evaluate`, seed 7, 300 streams of 600 values, change at 300)

| Detector | Shift 1 sd: false alarm streams, median delay | Shift 2 sd |
|---|---|---|
| mixture SPRT, alpha 0.01 | 1 (0.3%), 74 | 0 (0.0%), 36 |
| CUSUM, k 0.5, h 5 | 74 (24.7%), 8 | not run |
| Page-Hinkley calibrated, false_alarm 1e-4 | 2 (0.7%), 17 | 3 (1.0%), 5 |
| EWMA, width 3, lam 0.2 | 111 (37.0%), 9 | not run |

CUSUM and EWMA at these settings have a finite average run length in control (about 930 and 500 values), so over a 300 value quiet period they false alarm often. That is the setting, not a defect: it is why `Cusum` takes `h` and `cusum_arl` exists to choose it.

## Not run

- No multi-process concurrent writers to one stream (threads only, one stream per thread plus a single shared connection).
- No power loss test (SIGKILL only, which does not test the disk cache).
- Seasonal baselines, multivariate drift and alert prioritization were not built.

## Known limitations

- `MixtureSPRT` weighs the whole history since its last reset, so a change after a long quiet stretch is slower to confirm (median 74 values for a 1 sd shift after 300 quiet values).
- `QuantileSketch.rank` is linear in the kept items, and `to_json` stores floats as text, so state writes cost O(sketch size) per batch.
- The sketch error bound is worst case. Typical error is much lower, and the bound grows with the number of merges.
- `StateStore` serialises all writes behind one lock and one connection.
