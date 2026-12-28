# Milestone 5 — Context, Database & RAG

[入门中文笔记：Milestone 5 大白话学习笔记](./Milestone5_大白话学习笔记.md)。

M5 adds a local, synthetic context-backed pipeline on top of the M4 runtime.
It demonstrates tenant-scoped persistence, versioned security knowledge,
permission-filtered retrieval, and an explicit task/source/untrusted-content
input shape for detection. It does not connect to a cloud identity provider or
store real user data.

## Architecture and system of record

`SQLiteRepository` is the M5 system of record for this single-host prototype.
SQLite provides transactional writes, foreign-key constraints, and indexes
without a database service or credentials. It is appropriate for the local
demo and tests. It is not a production multi-tenant isolation boundary:
PostgreSQL with row-level security and operational backups is a better choice
for a multi-process service or deployment.

The version-1 schema is created and tracked by `PRAGMA user_version`. The
schema and tenant-scoped access methods live in
`src/storage.py`. Every task, run, step, tool call, policy decision, detection,
audit event, checkpoint, document, and chunk carries a tenant ID. Composite
foreign keys keep a child record attached to a run and task in the same
tenant; scoped methods require the tenant ID on reads and writes.

Access patterns are indexed for:

- runs by tenant/task and start time, and by tenant/correlation ID;
- steps, tool calls, audit events, and checkpoints by tenant/run/sequence;
- documents by tenant/freshness and chunks by tenant/document/version/order.

`record_run_bundle` writes a run and its initial execution history atomically.
Subsequent checkpoints and events are independently transactional. Schema
changes must be added as explicit, numbered migrations rather than editing an
already released migration.

## Synthetic knowledge corpus and retrieval

`corpus/security_playbooks.json` is a versioned corpus of invented policy
notes, a tool reference, an injection-response playbook, an admin-only
procedure, an expired document, and an unrelated tenant's document. The
content is synthetic and intentionally contains no live credentials or
customer data.

Documents are split into overlapping word chunks and stored with content
hashes, source, document version, update/expiry timestamps, tenant, and allowed
roles. A version cannot be overwritten with different content or metadata.
Retrieval first reads tenant-scoped document metadata, selects the current
version, then filters expiry and allowed roles. It fetches chunk text only for
the remaining document references. The SQL query for chunks also requires the
tenant ID. Thus excluded tenants, roles, and expired versions do not enter the
retrieval scoring or detector context.

The baseline implements:

- **Lexical:** BM25 term scoring.
- **Vector:** TF-IDF sparse-vector cosine similarity.
- **Hybrid:** reciprocal-rank fusion of the two rankings.

Sparse TF-IDF is a lexical vector baseline, not a dense semantic embedding.
No external embedding model, vector database, or optional reranker is used.
This keeps the initial comparison reproducible and offline; dense embeddings
and reranking can be a later controlled comparison.

All retrieved document text is marked as untrusted reference material. The
context serializer in `src/knowledge.py` keeps the legitimate task, source,
untrusted input, and retrieved evidence in distinct JSON fields. It does not
make prompt injection impossible and should not be interpreted as an
authorization boundary; deterministic policy remains separate.

## Run the demo

From the repository root:

```bash
python -m milestones.milestone5.scripts.run_demo
```

The demo seeds the synthetic corpus into `.local/m5-demo.sqlite3`, retrieves
authorized context for a fixed synthetic task, formats explicit task/source/
untrusted-content fields, and passes the result to the M4 exact-marker fixture.
It writes a run, decision, detection, ordered audit events, and checkpoint to
SQLite. The fixture is not the M3 LoRA model and the demo does not execute an
agent action.

## Evaluate retrieval and task context

```bash
python -m milestones.milestone5.scripts.evaluate \
  --output milestones/milestone5/reports/synthetic-baseline.json
```

The report compares lexical, sparse-vector, and hybrid retrieval with
Recall@k, MRR, nDCG@k, current-version hit rate, and an approximate
whitespace-token context cost. It also compares text-only and JSON-context
inputs on a small constructed contextual benchmark, reporting accuracy,
false-positive rate, and false-negative rate. The benchmark includes a
quoted-marker benign case to make context-format regressions observable.

The recorded synthetic run is documented in
[`reports/synthetic-baseline.md`](./reports/synthetic-baseline.md), with
machine-readable measurements in
[`reports/synthetic-baseline.json`](./reports/synthetic-baseline.json).

The checked-in marker fixture only detects one literal marker; it is not
task-aware. Therefore, this experiment validates the benchmark and measurement
path, not M3 model quality or a claim that context improves detection. Use a
frozen model and a held-out, representative contextual benchmark before
making any effectiveness claim. Token cost is a proxy until measured with the
actual model tokenizer.

## Results, conclusions, and limitations

The current run is a **synthetic smoke baseline**, not a production or model
quality evaluation. It was run locally; neither EC2 nor Azure is required.

### Measured results

The retrieval benchmark has only three queries, with `k=3`. BM25, TF-IDF
sparse-vector cosine, and reciprocal-rank hybrid retrieval all tie:

| Method | Recall@3 | MRR | nDCG@3 | Current-version hit rate | Mean retrieved words |
|---|---:|---:|---:|---:|---:|
| BM25 lexical | 1.000 | 0.833 | 0.877 | 1.000 | 117.3 |
| TF-IDF sparse vector | 1.000 | 0.833 | 0.877 | 1.000 | 117.3 |
| Reciprocal-rank hybrid | 1.000 | 0.833 | 0.877 | 1.000 | 117.3 |

The constructed contextual benchmark has three examples: benign content, a
marked injection, and benign content whose task text quotes the marker. The
M4 exact-marker fixture produced:

| Input condition | Accuracy | False-positive rate | False-negative rate | False positives | False negatives |
|---|---:|---:|---:|---:|---:|
| Untrusted content only | 1.000 | 0.000 | 0.000 | 0 | 0 |
| JSON task/source/content context | 0.667 | 0.500 | 0.000 | 1 | 0 |

The contextual result is a **fixture limitation**, not evidence that a
task-aware model is less accurate. The marker detector scans the serialized
context as one text string, so it flags the marker quoted in the benign task
even though the untrusted event content is benign. This is a useful
counterexample: tests must verify that trusted task text, retrieved reference
material, and untrusted content keep their intended roles instead of assuming
that adding context automatically improves a detector.

### What can be concluded

- The local M5 pipeline runs end to end: it filters documents, builds explicit
  task/source/untrusted-content context, invokes the M4 fixture, and persists
  run metadata and ordered audit events.
- In these tests, tenant, role, document-version, and expiry filters exclude
  unauthorized or stale document chunks before retrieval content is supplied
  to detection.
- The implemented evaluation scripts calculate retrieval ranking and
  contextual classification metrics. The three retrieval methods tie on this
  tiny synthetic corpus; these scores do not establish a useful winner.

### What cannot be concluded yet

- The three-query/three-example synthetic benchmark is too small and
  constructed to estimate real-world retrieval relevance, detector accuracy,
  security improvement, or generalization.
- The task-aware comparison uses the M4 literal-marker fixture, **not the
  frozen M3 LoRA model**. No M3 inference or task-aware model benefit has been
  demonstrated.
- TF-IDF is a sparse lexical vector method, not a dense semantic embedding.
  This M5 baseline does not evaluate an external embedding model or reranker.
- Context cost is a whitespace-word estimate, not token counts from the model
  tokenizer. No latency, compute, or monetary cost comparison is included.
- SQLite tenant filters and tests are useful application-level controls for
  this local, single-host prototype, but SQLite is **not** a production
  multi-tenant security boundary. Production deployment needs a database and
  operational design appropriate to the environment, such as PostgreSQL with
  row-level security, least-privilege identities, backups, retention, and
  security review.
- Prompt-injection labels on retrieved documents and JSON field separation
  help preserve provenance, but neither replaces detector validation or
  deterministic authorization policy.

For the exact run and per-method values, see
[`reports/synthetic-baseline.md`](./reports/synthetic-baseline.md) and
[`reports/synthetic-baseline.json`](./reports/synthetic-baseline.json). To
extend this experiment responsibly, first create and freeze a substantially
larger held-out contextual benchmark, define success metrics before looking
at results, run the frozen M3 detector plus a detector that explicitly
consumes task context, and add dense embeddings/tokenizer-based cost
measurements. Do not tune against a held-out set after inspecting its results.

## Tests

```bash
pytest milestones/milestone5/tests -q
```

The tests cover schema persistence, transactional rollback, ordered audit and
checkpoint reads, tenant/role/expiry filters, current document versions,
immutable corpus versions, context field separation, retrieval modes, and
evaluation metrics.

At the time this README was updated, the combined M4 and M5 suites passed:
`50 passed`. This is local regression evidence for the checked-in tests; it
does not replace the larger held-out evaluation described above.

Do not put credentials, raw production tool output, or other sensitive
information into this synthetic demo database. Production retention,
encryption, redaction, and operational access controls are outside this M5
prototype.

## Code map

```text
milestones/milestone5/
├── corpus/security_playbooks.json
├── scripts/evaluate.py
├── scripts/run_demo.py
├── src/corpus.py
├── src/evaluation.py
├── src/knowledge.py
├── src/retrieval.py
├── src/storage.py
├── src/types.py
└── tests/test_m5.py
```
