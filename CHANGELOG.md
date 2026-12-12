# Changelog

## Unreleased

### Added
- `faultline ingest`, `cluster` and `tests` on generic JSONL traces.
- `faultline bench`: synthetic traces with known root causes, graded against simple baselines.
- `faultline verify`: after a fix, which clusters closed, shrank, stayed, or are new, plus pass rates.
- Agglomerative merge method (`--method agglo`) so one cause worded several ways lands in one cluster.
- TRAIL loader plus `scripts/probe_trail.py` and `scripts/eval_trail.py` for evaluation on human-labeled errors.

### Changed
- Clusters are named by their most common message instead of a list of common words.

### Results
- Synthetic known-cause benchmark: ARI 0.32 to 0.43 against 0.04 to 0.06 for simple baselines.
- TRAIL (real traces): no method tried beats simple grouping in a stable way. See the README.