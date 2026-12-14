# Contributing

Contributions are welcome through issues and pull requests at <https://github.com/zqzneptune/Purbt-Audit>.

## Setup

```bash
git clone https://github.com/zqzneptune/Purbt-Audit
cd Purbt-Audit
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check .
```

## Guidelines

* Python 3.11 or newer; type hints on public functions; docstrings state array shapes.
* Pure functions on arrays live in `metrics.py`, `inference.py`, `shift.py` and `probes.py`. Functions that read or write data live in
  `audit.py`, `design.py`, `datasets.py` and `cli.py`.
* Every stochastic function takes `seed: int = DEFAULT_SEED` and builds its own `numpy.random.Generator`. No global random state, and no
  date-stamped seeds.
* A change to a metric or a default is a change of definition: add a golden-value test, explain it in `CHANGELOG.md`.
* Documentation and comments are in English, in a neutral technical tone. Avoid long dashes and spaced double hyphens in prose.
* `tests/test_sanitization.py` must pass: no local paths, host names or internal identifiers in any file or commit message.
* New toy data must come from a source with a license that permits redistribution; record it in `DATA_LICENSES.md` and rebuild the
  manifest with `scripts/build_toy_datasets.py`. Keep each file below 2 MB and the bundle below 5 MB.

## Style

`ruff check .` with the configuration in `pyproject.toml` (line length 140).
