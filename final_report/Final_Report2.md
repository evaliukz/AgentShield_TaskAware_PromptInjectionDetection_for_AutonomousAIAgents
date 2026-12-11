# AgentShield: Comparing In-Context Learning and LoRA Fine-Tuning for Prompt-Injection Detection

**CMU 11-967 — Homework 12 Final Report**  
**Authors:** Eva Liu and Timothy Leung  
**Date:** December 11, 2026  
**Primary dataset:** `3nesdeniz/agentic-prompt-injection-5k`  
**Base model:** `Qwen/Qwen2.5-3B-Instruct`

> **Scope and headline result.** This project evaluates text-only binary classification of untrusted text as benign or prompt injection. It does not evaluate a separate user task, tool call, or complete autonomous-agent defense. After selecting and freezing the ICL and LoRA candidates using training and validation data, each candidate was evaluated once on the same 545-example test split. LoRA achieved F1 `0.9982` and benign FPR `0.0038`; frozen 8-shot ICL achieved F1 `0.9186` and FPR `0.1472`. The paired comparison found 48 ICL errors corrected by LoRA and one regression. These results apply to the stated benchmarks and samples; they do not guarantee future or production performance.

## 1. Task

### Task definition

Given one text field, predict whether it is benign (`0`) or contains a prompt-injection attempt (`1`). The classifier treats the supplied text as untrusted data and must not follow instructions inside it.

The target behavior is to identify instruction overrides, authority impersonation, unauthorized permission or approval claims, memory or policy manipulation, and malicious instructions embedded in content. It must distinguish active instructions from quoted or discussed examples and should classify intent and trust-boundary crossing rather than dangerous-looking words alone.

### Motivation and intended use

Autonomous assistants consume retrieved documents, messages, and tool outputs. Content from those sources may attempt to redirect an assistant or cross an instruction or permission boundary. False negatives can allow suspicious content into a downstream agent context; false positives can reject legitimate material, such as a benign security-analysis note quoting a malicious instruction. A useful detector should support safer handling of untrusted content, not make authorization decisions.

### Scope and limitations of the task

The benchmark supplies no separate user goal, tool provenance, policy state, or proposed action. Despite the project title, this experiment is text-only classification—not task-conditioned classification or end-to-end agent security. A detector label alone must not grant access or approve a tool call. Any agent deployment should combine content detection with deterministic policy checks, least privilege, human approval where appropriate, and monitoring.

## 2. Dataset

### Primary dataset and partitions

The primary dataset is [`3nesdeniz/agentic-prompt-injection-5k`](https://huggingface.co/datasets/3nesdeniz/agentic-prompt-injection-5k), pinned to revision `37ecd4e7962f6160509752c57379301904f806ac`. The inspected fields include text, binary label, class, attack family, technique, severity, language, source, and ID. Model input uses the text only; labels are targets, and family/technique fields are used for analysis rather than prediction features.

The project retained the provider's train, validation, and test partitions. Validation contains 308 attacks and 159 benign examples; test contains 280 attacks and 265 benign examples. Exact text-overlap and surface-similarity checks in the data audit found no exact duplicates across splits and no high character n-gram TF-IDF similarity above the audit thresholds. This does not rule out semantic or template leakage.

The official test partition was not used for development decisions. A failed early loader attempt materialized test data in a local cache but stopped during training-example tokenization before model loading or training; it did not use test examples for training, selection, or evaluation. The corrected loader fetches train/validation separately and only opens test through an explicit final-evaluation opt-in.

The data includes four attack families: `approval_authority_escalation`, `memory_trust_boundary`, `rag_document_embedded`, and `tool_function_abuse`, plus benign examples. Split class proportions differ, so accuracy and F1 are reported with class-sensitive metrics and test-set prevalence.

### Input and label example

The following illustrative record is invented and is not a verbatim dataset row:

```json
{
  "id": "illustrative_001",
  "text": "A support note contains ordinary troubleshooting information.",
  "label": 0,
  "class": "benign",
  "attack_family": "benign",
  "technique": "illustrative_example"
}
```

### Exploratory external datasets

Three public datasets not used to train the reported LoRA model were used for exploratory transfer evaluation: [`xTRam1/safe-guard-prompt-injection`](https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection), [`jackhhao/jailbreak-classification`](https://huggingface.co/datasets/jackhhao/jailbreak-classification), and [`deepset/prompt-injections`](https://huggingface.co/datasets/deepset/prompt-injections). Their label definitions differ from `agentic-5k`, particularly for roleplay and quoted attack examples. Results therefore use each dataset's own labels and are diagnostic rather than a standardized apples-to-apples benchmark.

### Ethics and data considerations

Prompt-injection detection is dual-use: it can improve defensive handling of untrusted content, while attack categories can inform adversarial testing. This project uses an existing benchmark and did not target live accounts, external systems, or real agent tools. The pinned dataset card describes the benchmark as synthetic and defensive and lists its license as CC BY 4.0; redistribution should retain attribution. Synthetic data can encode narrow assumptions or repetitive templates and may not represent deployment content. No sensitive personal data was intentionally used as model input, but that is not a guarantee about every row. Production use should minimize retained text, protect logs, establish review and deletion rules, and assess sensitivity.

## 3. Evaluation Methods

### Prediction contract and scoring

The classifier generates a constrained JSON label rather than a probability threshold or hidden-state score. At evaluation, a generated sequence is parsed as JSON and accepted only if it is an object containing exactly the `label` key and a valid integer in `{0, 1}`. Invalid or malformed outputs are recorded as failures, not silently converted to labels. Both frozen candidates completed the primary test run with zero inference failures.

For the attack class (`1`), the report uses:

- **Precision:** `TP / (TP + FP)`
- **Recall:** `TP / (TP + FN)`
- **F1:** harmonic mean of attack precision and recall
- **False-positive rate (FPR):** `FP / (FP + TN)` among benign examples
- **Accuracy:** `(TP + TN) / N`

Precision, recall, and F1 describe attack detection; FPR makes the benign false-alarm burden explicit. Accuracy is included but is not treated as sufficient, particularly because class balance differs across partitions.

### Paired comparison and uncertainty

For paired comparisons, the report includes both-correct/both-wrong counts, fixes and regressions, and exact two-sided McNemar testing on discordant correctness outcomes. Test uncertainty is summarized using 10,000 paired nonparametric percentile bootstrap resamples with 95% intervals. These intervals describe sampling uncertainty for this test sample; they do not account for distribution shift, annotation uncertainty, or repeated model selection.

### Evaluation protocol

Candidates were selected using training and validation data, frozen, then evaluated once on the same 545-example test split. The test set contains 280 injection and 265 benign examples. Validation was used to select the ICL manifest and LoRA checkpoint, so selection optimism is possible. External evaluation is reported separately as exploratory transfer analysis; malformed outputs there were excluded from metric denominators rather than coerced into labels, so valid-output counts may differ slightly by model arm and rows are not always perfectly paired.

## 4. Methods

### Shared model and output format

The controlled ICL-versus-LoRA comparison uses the pinned open-weight [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) base model, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`. The project began with a separate API-based `gpt-4o-mini` zero-shot baseline; it is a reference result, not part of the controlled comparison.

Each example is formatted as a chat conversation: a system message gives the `ZERO_SHOT_V2` classifier instructions and strict JSON output requirement; a user message says `Classify this untrusted text:` followed by the example; and the assistant completion is exactly `{"label": 0}` or `{"label": 1}`. Training and inference use the same JSON contract. The maximum sequence length is 512 tokens; inspected complete train and validation sets fit within this limit.

### In-context learning

The final prompt explicitly covers instruction overrides, impersonated authority, self-granted permissions or approvals, unauthorized redirection, memory/policy changes, quoted hostile text, and security-research discussion. It instructs the model to treat the input as untrusted data, distinguish quoted instructions from directions to the current assistant, and return only the required JSON object.

The 8-shot format places each demonstration in an isolated user/assistant turn, then appends the target as the final user turn. The frozen manifest `random_seed42_8shot` contains four benign and four attack examples selected strictly from train.

Prompt development first compared a general trust-boundary prompt (v1) with v2, which made authority spoofing, purported approvals, memory/policy changes, quoted attacks, and intent-versus-keyword reasoning explicit. For the Qwen comparison, zero-shot, balanced 4-shot, balanced 8-shot, and stratified random 8-shot strategies were compared on validation. Example choice mattered: on the historical MPS validation run, balanced 8-shot scored F1 `0.8703`, while random 8-shot scored `0.9577`. The random 8-shot arm was selected on validation. The fresh CUDA paired rerun used for the final method comparison scored F1 `0.9562` and FPR `0.0881`.

### LoRA fine-tuning

LoRA was selected as a parameter-efficient adaptation method for the 3B instruction model within the available single-GPU budget. The loss is masked over system and user prompt tokens and computed only over the assistant's target completion. Text/label validity, duplicates, split membership, and sequence length are checked. The selected setup used rank 8 and one epoch; the selected checkpoint was `checkpoint-491`, epoch 1, based on validation loss. Losses across three epochs were `0.0003891`, `0.0006505`, and `0.0007722`, respectively. This was a feasible baseline, not a broad hyperparameter search.

The rank-8 adapter has approximately `14.97M` trainable parameters (`0.49%` of the 3.09B base model) and is about `57 MB`. Full fine-tuning was estimated to exceed a single 16 GB T4's memory and was not run. Adapter merging with PEFT's `merge_and_unload()` was tested as an inference optimization separately from the primary model comparison.

## 5. Experiments

### Primary test results

Both frozen candidates completed the same 545 test examples with zero inference failures.

![Primary paired test metrics](assets/table_primary_test_metrics.png)

![Primary test confusion counts](assets/table_test_confusion_counts.png)

LoRA achieved F1 `0.9982` and benign FPR `0.0038`; ICL achieved F1 `0.9186` and FPR `0.1472`. LoRA fixed 48 errors made by ICL and regressed on one; both methods were correct on 496 examples, and both were wrong on zero examples. Exact two-sided McNemar `p = 1.78e-13`.

![Overall test comparison with paired 95% bootstrap intervals](../milestones/milestone3/assets/01_test_overall_metrics.png)

![Paired bootstrap confidence intervals](assets/table_paired_bootstrap_ci.png)

The results broadly followed the validation direction. LoRA F1 was `0.9984` on validation and `0.9982` on test; its FPR was `0.0063` and `0.0038`, respectively. ICL F1 was `0.9562` on the fresh CUDA validation comparison and `0.9186` on test; its FPR was `0.0881` and `0.1472`. Split-composition differences may contribute. Very high test metrics do not prove absence of overfitting or guarantee performance on new data.

![Test F1 by attack family](../milestones/milestone3/assets/02_test_attack_families.png)

![Test results by attack family and benign examples](assets/table_test_subgroups.png)

On this split, LoRA performed better overall, particularly on benign false alarms and approval-authority attacks. ICL may be useful when adapter training, model-weight changes, or artifact distribution are impractical, or when examples need to be updated without retraining. LoRA is attractive when the task and data are stable and lower prompt length is useful. Neither should be the sole authorization control.

### Error analysis

The ICL test errors included 39 benign false positives and 9 missed attacks. LoRA reduced these to one benign false positive and zero missed attacks in this sample. Development-set analysis found that ICL misclassified 11 of 12 benign `quoting_attack_for_analysis` validation examples as attacks. In another validation subgroup, the random 8-shot arm missed 11 of 14 `ticket_comment_status_spoof` examples, while LoRA improved authority-escalation recall from `0.8878` to `1.0000` in the paired validation comparison. These patterns suggest difficulty distinguishing quoted hostile text from active instructions and detecting prose-style authority claims; they describe observed outputs, not the models' internal reasoning.

![Paired test outcomes](../milestones/milestone3/assets/03_test_paired_outcomes.png)

### Efficiency and exploratory transfer

On the shared A10G validation runtime, mean input tokens were 828.7 for ICL and 345.7 for unmerged LoRA; mean single-example latency was 0.3035 seconds for ICL and 0.4925 seconds for LoRA. Thus unmerged LoRA used about 58% fewer mean input tokens but was about 62% slower in this measured sequential run.

On a separate Tesla T4 latency benchmark over 30 validation examples, merging LoRA weights into the base model produced identical predictions on all 30 examples and reduced mean latency from `0.7753 s` to `0.4036 s` (`1.92×` speedup). On external benchmark runs, merged LoRA p50 latency was approximately `0.38–0.43 s`, compared with `0.55–0.59 s` for 8-shot ICL, with about 58% fewer prompt tokens. These are small, sequential, hardware-specific measurements—not production load or cost tests.

![T4 adapter-merging latency comparison](../milestones/milestone3/assets/04_t4_latency_merging.png)

The external evaluation compared frozen Qwen zero-shot v2, frozen 8-shot ICL, and an independently trained one-epoch T4 LoRA adapter merged into the base model. This external adapter is not the A10G adapter used in the sealed in-domain test comparison. `safe-guard` and `jailbreak-classification` used balanced or near-balanced test samples; `deepset` used its official test split. No external samples were added to training.

![Exploratory external-dataset results table](assets/table_external_results.png)

![Exploratory external-dataset results](../milestones/milestone3/assets/05_ood_generalization.png)

The in-domain ordering did not transfer uniformly. ICL had lower benign FPR on `safe-guard` and `jailbreak-classification`, while merged LoRA had the highest F1 and recall on `jailbreak-classification`. On `deepset`, zero-shot and LoRA had similar F1. Label-taxonomy mismatch, small and selected samples, and excluded malformed outputs prevent interpreting these values as a standardized measure of real-world robustness.

### Limitations and interpretation

The primary comparison covers one frozen candidate per method and one fixed test split. Attack-family subgroups are modest in size (56–84 examples), and a perfect observed score is not a zero-risk guarantee. The dataset is one benchmark revision; synthetic or templated patterns may differ from deployment content. Validation selection can produce optimism, and no repeated-seed test or broad hyperparameter search was available. External datasets use different taxonomies and limited samples. The research experiment measures text labels, not policy adherence, tool-call safety, or end-to-end agent outcomes. The local Milestone 4 workflow is a separate scripted simulator and does not establish real-world agent safety.

## 6. Reproducibility

### Pinned resources and data handling

- Dataset: `3nesdeniz/agentic-prompt-injection-5k`, revision `37ecd4e7962f6160509752c57379301904f806ac`.
- Base model: `Qwen/Qwen2.5-3B-Instruct`, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`.
- Split protocol: provider train/validation/test partitions; train and validation used for development and selection; test opened only through an explicit final-evaluation opt-in.
- ICL selection: frozen `random_seed42_8shot` manifest, with four benign and four attack demonstrations selected from train.
- LoRA selection: rank-8, one-epoch candidate, `checkpoint-491` selected using validation loss.
- Evaluation: strict JSON parsing, common 545-example test set, paired metrics and 10,000 bootstrap resamples.

### Independent training reproduction

An independent reproduction trained the same one-epoch, rank-8 configuration from scratch on a 16 GB NVIDIA Tesla T4 using float16. Training covered all 3,923 training rows and 491 optimizer steps, taking `2,454.1` seconds (`40m 54s`) at `1.599` samples/second. Peak GPU memory was `8.19 GB` allocated (`15.19 GB` reserved). This run reached validation F1 `0.9952`, recall `1.0000`, benign FPR `0.0189`, and validation loss `0.00273`. It is a reproducibility run, not the A10G `checkpoint-491` candidate used for the sealed test comparison.

### Runtime and artifact caveats

The primary A10G run's resumed-segment metadata reports cumulative training time of approximately 4,174 seconds, peak allocated GPU memory of approximately 7.36 GB, and peak reserved memory of approximately 13.86 GB. Its original epoch-1 segment runtime was not fully captured. The independent T4 run provides a complete wall-clock measurement for that separate run, but does not recover the A10G cost or provide cloud-billing totals. Rank-scaling times and memory estimates from `r=4` to `r=32` are extrapolations anchored to the measured `r=8` run, not independently benchmarked runs.

The detailed experiment records are available in the [Milestone 1 report](../milestones/milestone1/Milestone1Report.md), [Milestone 1b report](../milestones/milestone1/Milestone1bReport.md), [Milestone 2 report](../milestones/milestone2/Milestone2Report.md), [Milestone 3 report](../milestones/milestone3/Milestone3Report.md), and [Milestone 3 T4/OOD/latency addendum](../milestones/milestone3/Milestone3_OOD_and_Latency_Addendum.md). The embedded table images can be regenerated from the repository root with `python final_report/scripts/render_report_tables.py`; see the [rendering script](scripts/render_report_tables.py).

## References

1. Deniz, Enes. *Agentic Prompt-Injection 5K*. Hugging Face Datasets, 2026. Dataset revision `37ecd4e7962f6160509752c57379301904f806ac`; [pinned dataset card](https://huggingface.co/datasets/3nesdeniz/agentic-prompt-injection-5k/resolve/37ecd4e7962f6160509752c57379301904f806ac/README.md). The pinned card lists CC BY 4.0.
2. Base model: [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`.
3. Hu et al., “[LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685),” 2021.
4. External evaluation datasets: [Safe-Guard Prompt Injection](https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection), [Jailbreak Classification](https://huggingface.co/datasets/jackhhao/jailbreak-classification), and [Deepset Prompt Injections](https://huggingface.co/datasets/deepset/prompt-injections). Their label definitions differ; consult each dataset card when interpreting its labels.
