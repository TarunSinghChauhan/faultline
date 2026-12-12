# Faultline

![tests](https://github.com/TarunSinghChauhan/faultline/actions/workflows/ci.yml/badge.svg)

Find the fault lines in your agents. Faultline groups agent failures by root cause and turns each group into a regression test.

> **Status: early research prototype.** The pipeline runs end to end and is tested. On synthetic traces with known causes it recovers them only partly, and on the one human-labeled real dataset tried so far it does not reliably beat simple baselines (see [Results](#results-so-far)). It is not on PyPI yet.

## Commands

| Command | What it does |
|---|---|
| `faultline ingest PATH` | Read JSONL traces and extract one failure per failed run |
| `faultline cluster` | Group failures by root cause (local TF-IDF, no API keys) |
| `faultline tests --cluster C1` | Write a pytest regression test per cluster, with the failing inputs pinned |
| `faultline verify --before A.jsonl --after B.jsonl` | After a fix, show which clusters closed, shrank, stayed, or are new, plus pass rates |
| `faultline bench` | Cluster synthetic traces whose causes are known and grade the result |

## Quickstart (from source)

```bash
git clone https://github.com/TarunSinghChauhan/faultline.git
cd faultline
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1      macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest

faultline bench --write faultbench.jsonl     # makes sample traces and grades the clustering
faultline ingest faultbench.jsonl
faultline cluster
faultline tests --cluster C1
```

Trace format (one run per line; `label` is optional and only used to grade, never to cluster):

```json
{"run_id": "r1", "input": "...", "passed": false,
 "steps": [{"tool": "create_ticket", "args": {}, "error": "field priority expected int got str"}]}
```

The generated tests call an `agent` fixture that you provide (`agent.replay(input)`), because replaying depends on your agent.

## Results so far

### 1. Synthetic traces with known causes (`faultline bench`)

8 root causes (schema mismatch, retry loop, rate limit, timeout, unknown tool, auth, context overflow, malformed output), each written in 4 different phrasings, plus 8% generic messages that carry no cause. 320 failures, seed 0:

| Method | ARI | Homogeneity | Completeness | Clusters |
|---|---|---|---|---|
| Faultline (agglomerative, threshold 0.5) | 0.323 | 0.732 | 0.544 | 21 |
| Group by tool name | 0.043 | 0.212 | 0.185 | 13 |
| Group by exact message | 0.058 | 0.988 | 0.399 | 206 |
| Random (same sizes) | 0.000 | 0.119 | 0.088 | 21 |

- The threshold was chosen on seeds 1 and 2. On unseen seeds 10 to 14, ARI was 0.34, 0.34, 0.34, 0.37 and 0.43.
- Clusters are fairly pure but a cause is split into about 2.6 clusters on average, because each phrasing becomes its own cluster. TF-IDF cannot tell that "429 Too Many Requests" and "rate limit hit" mean the same thing.
- The first version (exact-message groups, then HDBSCAN) scored ARI 0.19 to 0.25 on seeds 1 to 3, which is why the merge step was added.
- A quick test with averaged GloVe word vectors instead of TF-IDF scored 0.27 to 0.35, no better, so it was not adopted.
- Sentence embeddings (all-MiniLM-L6-v2) with thresholds 0.3 to 0.6, picked on this same seed, scored ARI 0.21 to 0.31 with completeness about 0.45. That is no better than TF-IDF (0.32), so TF-IDF stays the default.
- **This is a sanity check, not evidence about real agents.** We wrote the messages.

### 2. Real traces: TRAIL

Evaluated on [TRAIL](https://arxiv.org/abs/2505.08638) (Patronus AI): 148 OpenTelemetry traces with human-labeled errors. The dataset is gated on Hugging Face and is **not** redistributed here. After merging spelling variants of category names and dropping categories with fewer than 20 errors, **789 errors in 11 categories** remain (144 traces).

Each labeled error points at one span. Faultline only sees that span's own text (plus, in one mode, the previous message the model received). The human category is used only to grade.

**Can the text predict the category at all?** Logistic regression, 5-fold cross-validation with whole traces held out:

| Input | Accuracy | Macro-F1 |
|---|---|---|
| Always the majority class (25.0% of errors) | 0.250 | 0.036 |
| Span name only | 0.113 | 0.140 |
| Text, raw | 0.366 | 0.299 |
| Text, cleaned | 0.368 | 0.308 |
| Text + structure tokens | 0.368 | 0.310 |
| Text + structure + previous message | 0.436 | 0.346 |

**Unsupervised clustering** (HDBSCAN, minimum cluster size tuned on the GAIA split as a fraction of the errors, then applied to the SWE-bench split of 250 errors):

| Method | ARI | Clusters | Errors clustered |
|---|---|---|---|
| Faultline, previous-message mode | 0.134 | 3 | 60% |
| Faultline, structure mode | 0.061 | 3 | 85% |
| Faultline, raw mode | 0.021 | 1 | 10% |
| Group by span name | 0.072 | 2 | 100% |
| Group by exact text | 0.018 | 167 | 100% |
| Random (same cluster sizes) | -0.015 | 3 | 60% |

ARI is 0 for chance and 1 for a perfect match to the human categories. These runs used the earlier HDBSCAN method; the agglomerative method has not been run on TRAIL yet.

**What this means**

- A span's text carries some signal about its human category (37% to 44% accuracy against a 25% baseline) but not much.
- No Faultline mode beat the trivial baselines in a stable way. The best SWE-bench number (0.134) comes from picking the best of four modes after looking at that split several times, so it is optimistic. All numbers are single runs without confidence intervals.
- TRAIL's categories judge reasoning behavior (for example "Instruction Non-compliance"), which may be a poor match for grouping mechanical root causes.

### Reproduce

```bash
faultline bench                          # synthetic, no downloads
pip install -e ".[dev,trail]"
hf auth login                            # accept the TRAIL terms on Hugging Face first
python scripts/probe_trail.py            # does the text predict the category?
python scripts/eval_trail.py             # clustering vs baselines on TRAIL
```

## Roadmap to v0.1

- [x] Ingest, cluster and test generation on generic JSONL traces
- [x] TRAIL loader and evaluation harness (baselines, random control, grouped cross-validation)
- [x] Synthetic benchmark with known causes (`faultline bench`)
- [x] `faultline verify`: which clusters closed, shrank, stayed, or are new
- [x] Sentence embeddings tested (`--embedder st`): no better than TF-IDF on the synthetic benchmark
- [ ] Run the agglomerative method on TRAIL
- [ ] `faultline ingest --format trail` so the CLI reads OpenTelemetry traces directly
- [ ] Publish to PyPI

## License

MIT. See [LICENSE](LICENSE).