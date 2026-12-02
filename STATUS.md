# Status

Measured on 2026-12-02 in the development container (2 shared CPUs, other jobs running).

| Item | Value |
|---|---|
| Product source (`git ls-files 'drift_watch/*.py'`) | 1,813 physical lines, 1,531 non-blank |
| Test source (`git ls-files 'tests/*.py'`) | 1,156 physical lines, 968 non-blank |
| Tests | 98 passed, 0 failed (66 original plus 32 new) |
| Duration | 34.5 s for the final full run, executed under `coverage` (14.9 to 19.1 s without it in earlier runs); load average 1.09 at its start (`uptime`) |
| Coverage (`coverage run --source=drift_watch`) | 97% total; sketch 95%, sequential 97%, state 98%, multivariate 100%, seasonal 97%, triage 98%, evaluate 100% |
| Lint and types | `ruff check` clean, `mypy --strict drift_watch` clean |

Test count note: the baseline suite had 66 tests per its README and the new modules add 19 (`tests/test_sketch_sequential.py`, `tests/test_state.py`); the original test files are unmodified.

## Benchmarks (`benchmarks/bench_sketch.py`, final run, load average 1.61 at start)

| Case | Result |
|---|---|
| Sketch k=64, 200,000 normal values | 3.75 M updates/s, 192 items kept, worst observed rank error 1.70%, proven bound 18.06% |
| Sketch k=128 | 3.88 M updates/s, 384 items kept, observed 0.97%, bound 8.25% |
| Sketch k=256 | 3.48 M updates/s, 704 items kept, observed 0.52%, bound 3.73% |
| Durable `observe`, batch of 100, `synchronous=FULL` | 147,524 values/s, 1,475 commits/s (an earlier run of the same script under different load gave 84,775 values/s and 848 commits/s, so treat throughput as load dependent) |

The proven bound is a worst case and is loose by 5 to 20 times against what was observed.

## Other measured results

- Energy test (`tests/test_multivariate.py`): under the null, 4 of 120 seeded runs (3.3%) rejected at 0.05 (20 points per sample, 3 features, 99 permutations). A correlation flip from 0.9 to -0.9 with matching marginals gives p at or below 0.01.
- Seasonal (`tests/test_seasonal.py`, period 24, amplitude 4, noise sd 1, seed 12, 200 streams of 480 values, change at 240): false alarms before the change were 4 for the seasonal detector (2.0%, above its alpha of 1% because bucket mean and sd are estimated from 60 cycles) and 6 (3.0%) for the global one. A 0.5 sd shift was detected in 189 of 200 streams (median delay 143) by the seasonal detector and in 0 by the global one. A 1 sd shift: seasonal median delay 67, global 224 with 130 of 200 detected.
- Triage (`tests/test_triage.py`): 12 streams in 3 groups, one group shifted, no cooldown: 222 raw alerts became 1 incident (group `api`, 4 streams, severity critical).

## Detector replay (`python -m drift_watch evaluate`, seed 7, 300 streams of 600 values, change at 300)

| Detector | Shift 1 sd: false alarm streams, median delay | Shift 2 sd |
|---|---|---|
| mixture SPRT, alpha 0.01 | 1 (0.3%), 74 | 0 (0.0%), 36 |
| CUSUM, k 0.5, h 5 | 74 (24.7%), 8 | not run |
| Page-Hinkley calibrated, false_alarm 1e-4 | 2 (0.7%), 17 | 3 (1.0%), 5 |
| EWMA, width 3, lam 0.2 | 111 (37.0%), 9 | not run |

CUSUM and EWMA at these settings have a finite average run length in control (about 930 and 500 values), so over a 300 value quiet period they false alarm often. That is the setting, not a defect: it is why `Cusum` takes `h` and `cusum_arl` exists to choose it.

## Not run

- Multi-process writers were tested with 4 processes on one stream; more processes and long runs were not.
- No power loss test (SIGKILL only, which does not test the disk cache).
- Adaptive thresholds, a sliced or closed form multivariate calibration, and cross-group alert correlation were not built.
- The triage severity bands (p below 1e-2, 1e-4, 1e-6) are conventions, not calibrated against a cost model.

## Known limitations

- `MixtureSPRT` weighs the whole history since its last reset, so a change after a long quiet stretch is slower to confirm (median 74 values for a 1 sd shift after 300 quiet values).
- `QuantileSketch.rank` is linear in the kept items, and `to_json` stores floats as text, so state writes cost O(sketch size) per batch.
- The sketch error bound is worst case. Typical error is much lower, and the bound grows with the number of merges.
- `StateStore` serialises all writes behind one lock and one connection.
- `energy_test` is O(N^2) memory and O(B N^2) time for N pooled points and B permutations, so it suits samples of a few hundred points.
- A state file written by this release (schema 2) cannot be opened by the first release's code; the upgrade runs automatically on open.
- Seasonal buckets assume a fixed integer period with no missing steps.
