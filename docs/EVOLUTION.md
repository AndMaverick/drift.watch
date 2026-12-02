# Evolution of drift.watch

## 1. History

Baseline (from `git log`):

- 2026-11-08: 404af00 package, 7f6a500 and 7ea5f92 tests, 219a736 README, ca85c81 license, 70057fd pyproject, 9599281 gitignore, dd8190e CI, af70d13 and 7181dc1 and f932a42 small updates.
- 2026-11-19: 726e027 0.2.0, noise aware verdicts, text features, streaming detectors, CLI. cb01679 lint fix.
- 2026-11-20: de6c5b3, 131274c README edits; merges dcfe4d0 and 614ba9a.

New work (2026-12-02):

- 7940f4a quantile sketch, sequential tests, evaluation harness.
- 6265466 durable state with crash recovery.
- ad217fe evaluate CLI, exports, benchmark, README.
- 5874bea lint and typing.
- c2ae7b3 STATUS, CHANGELOG, EVOLUTION.

## 2. Defects and corrections

No defects were found in the baseline code during this work. The lint and typing corrections in 5874bea were in the new modules before release, not baseline defects. One test expectation of mine was wrong while writing (the one sided CUSUM in control ARL is 336, twice the tabulated two sided 168) and was corrected against the numerical solution and simulation before the first commit.

## 3. Architectural decisions and tradeoffs

- Sketch: deterministic compaction with a running bound instead of a probabilistic guarantee, so the claim is testable against brute force on every input order. Cost: a loose bound (5 to 20 times the observed error).
- Sequential: a mixture martingale gives a closed form and a proof of false alarm control under continuous monitoring. Cost: it needs a known null mean and sd, and it is slow to react after a long quiet stretch. CUSUM and Page-Hinkley remain for fast reaction.
- State: one transaction per batch holding sketch, test state, offset and alerts. Recovery is "resume from `offset`", which makes recovery exact without a separate log. Cost: whole sketch rewritten per batch.
- Alert cooldown is counted in observations and suppressed alerts are counted, not dropped silently.

## 4. Distinctive subsystems

- `drift_watch/sketch.py` `QuantileSketch.update/merge/error_bound/rank/quantile`. Tests: `test_rank_error_within_deterministic_bound`, `test_merge_matches_bound_and_brute_force`, `test_total_weight_is_conserved`, `test_json_roundtrip_continues_identically`.
- `drift_watch/sequential.py` `MixtureSPRT`, `mixture_log_lr`, `Cusum`, `cusum_arl`. Tests: `test_mixture_lr_matches_numerical_integration`, `test_mixture_sprt_false_alarm_rate_under_continuous_peeking` (4,000 seeded runs, 500 peeks each, rate within alpha), `test_cusum_arl_closed_form_check_and_simulation`.
- `drift_watch/state.py` `StateStore.observe`. Tests: `test_sigkill_recovery_equals_uninterrupted_run`, `test_failed_batch_rolls_back_and_keeps_prior_state`, `test_concurrent_streams_are_isolated_and_exact`, `test_cooldown_suppresses_repeat_alerts`.
- `drift_watch/evaluate.py` `evaluate`. Tests: `test_evaluate_harness_measures_delay_and_false_alarms`, `test_cli_evaluate`.

## 5. Unresolved challenges kept on purpose

Mixture test history weighting, O(sketch) state writes, single writer lock, no power loss test, no multivariate or seasonal baselines, no alert prioritization. See STATUS.md.

## 6. Reproduction

```
python -m pytest -q tests                      # 85 passed in 14.9 to 19.1 s
python benchmarks/bench_sketch.py              # figures in STATUS.md
python -m drift_watch evaluate --detector mixture --shift 1.0 --streams 300 --seed 7
python -m coverage run --source=drift_watch -m pytest -q tests && python -m coverage report   # 97%
```

## 7. Evaluation and training uses

The replay harness gives labeled change point streams for scoring any detector with an `update(x)` method on false alarm rate and delay. The sketch and always valid p values suit continuous monitoring of eval score streams and production metrics where results are checked repeatedly.
