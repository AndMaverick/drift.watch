# Notice and provenance

## Ownership

All code in this repository was developed for and is owned by AndMaverick LLC (commit author AndMaverick). No third-party source is known to be included; no third-party code scan has been performed.

## What was public, and what was not

| Scope | Licence | How to identify it |
|---|---|---|
| The public baseline: the repository as published up to commit `614ba9aca8221e05f2ec87e0945ad3122201d259` (17 commits, 1177 lines of package source, 624 lines of tests, Python files only) | MIT, as published (text in `LICENSE-MIT`, copyright AndMaverick LLC) | branch `public-baseline` |
| Everything committed after that point | Proprietary, all rights reserved (see `LICENSE`) | `git log 614ba9a..main` |

Some baseline files were extended rather than replaced. The baseline text of those files remains MIT; the additions and modifications made after the baseline are proprietary. `git diff 614ba9a..main -- <file>` shows exactly which lines are which.

Rights already granted under the MIT License to recipients of the baseline are not withdrawn by this notice.

## Third-party code

Runtime: none. The package imports only the Python standard library and SQLite through it. Development tools (pytest, coverage, ruff, mypy) are not shipped.
