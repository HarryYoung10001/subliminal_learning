# Repository Guidelines

## Project Structure

The Python 3.11 reproduction harness lives in `Reference/Homeo/`. Use `reproduce.py` for preparation, validation, experiment runs, and reporting. `launch_main.py` starts the background GPU queue. Shared implementation lives in `homeo/` and harness tests in `tests/`. The pinned author checkout is in `upstream/`, with its own `hl/` package, tests, and figure assets.

`configs/main.json` defines experiment settings, seeds, and dependencies. Keep input and model revisions reproducible with the lock files in `configs/`. Keep new run artifacts in `results/runs/` and fresh figures in `results/fresh/`. Reserve `results/reference/` for figures regenerated from author results.

## Development Commands

Run these commands from `Reference/Homeo/` using its `.venv`. See `README.md` for environment setup.

- `.venv/bin/python reproduce.py prepare` fetches and prepares pinned inputs.
- `.venv/bin/python reproduce.py run --suite main --dry-run` lists planned tasks without loading models or calling APIs.
- `.venv/bin/python reproduce.py status` summarizes recorded task progress.

## Coding Style

Use four-space indentation, `snake_case` for Python modules and functions, and `UPPER_CASE` for constants. Follow the Ruff configuration in `pyproject.toml`, which targets Python 3.11 and sets a 120-character line length. Run `.venv/bin/ruff check homeo tests reproduce.py launch_main.py` and `.venv/bin/ruff format --check homeo tests reproduce.py launch_main.py`.

## Testing

Use pytest with `test_*.py` files and `test_*` functions. Run `.venv/bin/python -m pytest -q tests` for harness tests or `.venv/bin/python reproduce.py validate --tests` for input validation and both test suites, excluding upstream end-to-end tests. Cover changes to manifest selection, resume behavior, or result handling with targeted regression tests. The harness has no configured coverage threshold.

## Commits and Pull Requests

The available Git history is the initial upstream snapshot, which uses a short, descriptive subject. Use similarly concise commit subjects. In pull requests, explain what changed and why, list the checks you ran, and link related issues when available. For changes to experiments or figures, include the affected suite, configuration, and a sample output.

Keep credentials such as `HF_TOKEN` and `ANTHROPIC_API_KEY` in your local environment or use the credential files documented in the harness README. Keep model snapshots, run logs, and local credentials out of commits.
