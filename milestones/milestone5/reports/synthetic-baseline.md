# M5 Synthetic Retrieval and Context Baseline

## Setup

- Corpus: `m5-synthetic-security-v1` (synthetic policy notes, tool reference,
  investigation playbooks, and access-control fixtures).
- Retrieval queries: 3, with fixed relevant document IDs and expected current
  versions.
- Contextual cases: 3 (benign, marked injection, and a benign task that quotes
  the marker).
- Detector: M4 exact-marker fixture, not the frozen M3 LoRA detector.
- Retrieval `k`: 3. Context cost counts whitespace-separated words in retrieved
  chunks; it is not a tokenizer measurement.

## Retrieval results

| Method | Recall@3 | MRR | nDCG@3 | Current-version hit rate | Mean retrieved words |
|---|---:|---:|---:|---:|---:|
| BM25 lexical | 1.000 | 0.833 | 0.877 | 1.000 | 117.3 |
| TF-IDF sparse vector | 1.000 | 0.833 | 0.877 | 1.000 | 117.3 |
| Reciprocal-rank hybrid | 1.000 | 0.833 | 0.877 | 1.000 | 117.3 |

The methods tie on this tiny corpus and query set. These measurements verify
the runnable metrics path; they do not establish a useful ranking winner.
Sparse TF-IDF is a lexical vector baseline, not a dense semantic embedder.

## Detection comparison

| Input condition | Accuracy | False-positive rate | False-negative rate | FP | FN |
|---|---:|---:|---:|---:|---:|
| Untrusted content only | 1.000 | 0.000 | 0.000 | 0 | 0 |
| JSON task/source/content context | 0.667 | 0.500 | 0.000 | 1 | 0 |

The context condition creates a false positive because the marker fixture scans
the serialized task fields as one string and sees a marker quoted in the benign
task. This is an expected failure of the M4 fixture, not evidence that a
task-aware model performs worse. It demonstrates why the contextual benchmark
must test task/source/content boundaries and why an untrusted marker in one
field must not be treated as a universal label for another field.

## Limitations and next experiment

These are deterministic, synthetic smoke measurements from three queries and
three contextual cases. They are not a representative accuracy estimate, do
not measure model cost or true tokenizer usage, and do not demonstrate that
retrieval improves security outcomes. Before claiming task-aware benefit,
freeze a broader held-out contextual benchmark, run both the frozen M3 detector
and an explicit-context-compatible detector, record per-case errors and
latency, and repeat retrieval evaluation with more queries and a dense
embedding baseline.
