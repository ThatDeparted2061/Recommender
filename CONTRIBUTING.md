# Contributing

Thanks for your interest in improving the Recommender system.

## Development setup

```bash
make dev-install     # deps + pre-commit hooks
make test            # run the suite
make lint            # ruff + mypy
```

## Workflow

1. Branch off `main` (`feat/...`, `fix/...`, `docs/...`).
2. Keep changes focused; add or update tests for behavior changes.
3. Run `make format && make lint && make test` before pushing.
4. Open a PR — CI must be green (lint, type-check, tests on 3.10/3.11, Docker build).

## Code style

- `black` (line length 100) + `ruff` for linting and import sorting.
- Type hints on public functions; `mypy` runs in CI.
- Prefer small, composable modules mirroring the `src/recsys/<stage>` layout.

## Commit messages

Use imperative, present-tense subjects (e.g. "Add ANN index builder"). Group
related changes into a single commit where it aids review.
