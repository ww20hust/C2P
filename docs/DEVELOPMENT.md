# Development notes

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Tests

```bash
pytest -q
```

The suite covers metric definitions (checked against SciPy/textbook values), holdout
leakage guards, token aggregation, causal masking and a short alignment run.

## Demo

```bash
python scripts/run_demo.py --patients 400 --drugs 20 --epochs 3 --out /tmp/c2p-demo
```

Writes JSON results and three figures to the output directory.

## Layout conventions

- One module per manuscript section, so `docs/RESULTS_MAP.md` can point at a function.
- Analysis code never reads files; it takes arrays/DataFrames. Loading and path handling
  live in `c2p.config` and `scripts/`.
- Evaluation functions return plain dataclasses/dicts that are JSON-serialisable, so results
  can be archived next to figures.
- No patient-level data in the repository, ever. `.gitignore` excludes `data/`,
  `artifacts/` and model checkpoint formats.

## Adding a new analysis

1. Add the function to the matching `c2p/evaluation/*.py` module.
2. Add a row to `docs/RESULTS_MAP.md`.
3. Add a unit test with a small synthetic case where the expected answer is known
   analytically (e.g. perfect ranking → AUROC 1.0).
