# con2phys

Tools for working with con2phys conference submissions
(<https://mchini.github.io/con2phys/submissions.html>).

## Installation

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
```

This creates a local `.venv` with the package installed in editable mode.

## Usage

```bash
uv run con2phys --version
```

## Layout

- `src/con2phys/` — package source
- `data/` — local data (not tracked)
- `docs/` — notes and links
- `tests/` — test suite
