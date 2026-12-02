# Changelog

## 0.3.0 (2026-12-02)

- 7940f4a Add `QuantileSketch` (mergeable, checkable rank error bound), `MixtureSPRT`, `Cusum`, `cusum_arl` and the replay `evaluate` harness.
- 6265466 Add `StateStore`: SQLite WAL durable state, atomic batches, alert cooldown, SIGKILL recovery tests.
- ad217fe `evaluate` CLI subcommand, package exports, benchmark script, README section, version 0.3.0.
- 5874bea Lint and strict typing fixes in the new modules.
- c2ae7b3 STATUS, CHANGELOG and EVOLUTION documents.
- 78831e7 Correct timing figures in status documents.
- 78251e4 Multivariate drift: energy distance with permutation p value.
- 4b80938 Fix lost updates between writer processes in `StateStore.observe`; schema version 2 with automatic upgrade from the 78831e7 layout.
- 68b6d94 Seasonal baselines and residual detector.
- 46f544f Alert triage.

## 0.2.0 (2026-11-19)

- 726e027 Noise aware drift verdicts, text features, streaming detectors, CLI.
