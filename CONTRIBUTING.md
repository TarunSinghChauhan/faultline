# Contributing

Faultline is an early research prototype. Issues and pull requests are welcome.

## Run the tests

    python -m venv .venv
    # Windows: .\.venv\Scripts\Activate.ps1      macOS/Linux: source .venv/bin/activate
    pip install -e ".[dev]"
    pytest

## Ground rules

- Report results honestly. If a change does not beat the baselines in `faultline bench`, say so.
- Never feed human labels or categories into the clustering text. Labels are only for grading.
- Add a test for any new behavior.