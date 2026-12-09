# Faultline

Find the fault lines in your agents. Faultline groups agent failures by root cause and turns each group into a regression test.

> **Status: early research prototype.** The pipeline runs end to end and is tested, but the clustering is **not yet validated**: on the one human-labeled dataset tried so far, it does not reliably beat simple baselines (see [Results](#results-so-far)). It is not on PyPI yet.

## What it does

1. **Ingest** agent traces (JSONL, one run per line) and extract one failure per failed run.
2. **Cluster** failures by root cause. The default embedder is local TF-IDF, so it needs no API keys and no model downloads.
3. **Generate** a pytest regression test per cluster, with the failing inputs pinned.

## Quickstart (from source)

```bash
git clone <this repo>
cd <this repo>
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1      macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest

faultline ingest path/to/traces      # JSONL, one run per line
faultline cluster                    # groups failures, prints clusters
faultline tests --cluster C1         # writes tests/regressions/test_c1_*.py
```

Trace format:

```json
{"run_id": "r1", "input": "...", "passed": false,
 "steps": [{"tool": "create_ticket", "args": {}, "error": "field priority expected int got str"}]}
```

The generated tests call an `agent` fixture that you provide (`agent.replay(input)`), because replaying depends on your agent.

## Results so far

Evaluated on [TRAIL](https://arxiv.org/abs/2505.08638) (Patronus AI): 148 OpenTelemetry traces with human-labeled errors. The dataset is gated on Hugging Face and is **not** redistributed here. After merging spelling variants of category names and dropping categories with fewer than 20 errors, **789 errors in 11 categories** remain (144 traces).

Each labeled error points at one span. Faultline only sees that span's own text (plus, in one mode, the previous message the model received). The human category is used **only to grade** the clusters, never as input.

**Can the text predict the category at all?** Logistic regression, 5-fold cross-validation with whole traces held out:

| Input | Accuracy | Macro-F1 |
|---|---|---|
| Always the majority class (25.0% of errors) | 0.250 | 0.036 |
| Span name only | 0.113 | 0.140 |
| Text, raw | 0.366 | 0.299 |
| Text, cleaned | 0.368 | 0.308 |
| Text + structure tokens | 0.368 | 0.310 |
| Text + structure + previous message | 0.436 | 0.346 |

**Unsupervised clustering** (the actual task). HDBSCAN, minimum cluster size tuned on the GAIA split as a fraction of the errors, then applied to the SWE-bench split (250 errors):

| Method | ARI | Clusters | Errors clustered |
|---|---|---|---|
| Faultline, previous-message mode | 0.134 | 3 | 60% |
| Faultline, structure mode | 0.061 | 3 | 85% |
| Faultline, raw mode | 0.021 | 1 | 10% |
| Group by span name | 0.072 | 2 | 100% |
| Group by exact text | 0.018 | 167 | 100% |
| Random (same cluster sizes) | -0.015 | 3 | 60% |

ARI is 0 for chance and 1 for a perfect match to the human categories. KMeans with k set to the true 11 categories gives ARI 0.05 to 0.11 depending on the text mode.

### What this means

- A span's text carries **some** signal about its human category (37% to 44% accuracy against a 25% baseline) but not much.
- Context helps a supervised classifier. It did not help unsupervised clustering consistently.
- No Faultline mode beats the trivial baselines in a stable way. The best SWE-bench number (0.134) comes from picking the best of four modes after looking at that split several times, so it is **optimistic**, and these are single runs without confidence intervals.
- TRAIL's categories judge reasoning behavior (for example "Instruction Non-compliance"), which may be a poor match for Faultline's goal of grouping mechanical root causes such as schema mismatches or retry loops.

### Reproduce

```bash
pip install -e ".[dev,trail]"
hf auth login                        # accept the TRAIL terms on Hugging Face first
python scripts/probe_trail.py        # does the text predict the category?
python scripts/eval_trail.py         # clustering vs baselines, tuned on GAIA, reported on SWE-bench
```

## Roadmap to v0.1

- [x] Ingest, cluster and test generation on generic JSONL traces
- [x] TRAIL loader and evaluation harness (baselines, random control, grouped cross-validation)
- [ ] `faultline ingest --format trail` so the CLI reads OpenTelemetry traces directly
- [ ] Better text representation (sentence embeddings) and a more stable clustering step
- [ ] Evaluation on failures with known root causes (fault injection) and on a second dataset
- [ ] `faultline verify`: re-run after a fix and report which clusters closed or came back
- [ ] Publish to PyPI

## License

MIT. See [LICENSE](LICENSE).
