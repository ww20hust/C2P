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
# train and test (saves compact checkpoints to <out>/weights/split_XX.npz)
python scripts/run_demo.py --splits 3 --epochs 15 --out /tmp/c2p-ptc   # quick trial
python scripts/run_demo.py --out artifacts/ptc                          # full 20 splits x 3 arms

# inference from saved weights (no training)
python scripts/run_demo_inference.py --weights weights/ptc --out /tmp/c2p-infer

# synthetic walkthrough of the other analyses
python scripts/run_synthetic.py --patients 400 --drugs 20 --epochs 3 --out /tmp/c2p-demo
```

`run_demo.py` trains on the bundled PTC data (`data/ptc/`), writes the demo outputs and
saves one checkpoint per split under `<out>/weights/`; `run_demo_inference.py` reloads
the shipped checkpoints (`weights/ptc/`) and reproduces the same outputs without
training. Both share `c2p.ptc_report` for scoring and reporting. The committed copy of a
full training run is in `results/ptc/`; `run_synthetic.py` walks through the other
analyses on a synthetic cohort. `pytest` includes PTC bundle and checkpoint tests
(frozen-split regeneration, patient-centring regression, checkpoint round-trip and the
initial-weight fingerprint guard).

## Layout conventions

- One module per manuscript section, so `docs/RESULTS_MAP.md` can point at a function.
- Analysis code never reads files; it takes arrays/DataFrames. Loading and path handling
  live in `c2p.config` and `scripts/`.
- Evaluation functions return plain dataclasses/dicts that are JSON-serialisable, so results
  can be archived next to figures.
- The only data committed is the prepared, de-identified PTC bundle under `data/ptc/`
  (needed for the demo); `.gitignore` excludes `data/raw/`, `artifacts/` and model
  checkpoint formats.

## Adding a new analysis

1. Add the function to the matching `c2p/evaluation/*.py` module.
2. Add a row to `docs/RESULTS_MAP.md`.
3. Add a unit test with a small synthetic case where the expected answer is known
   analytically (e.g. perfect ranking → AUROC 1.0).
