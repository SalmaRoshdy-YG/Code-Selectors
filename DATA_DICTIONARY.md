# Data dictionary

Each programming task has three candidate solutions, one from each generator. The 6,843 candidate records cover 2,281 tasks. Use the four fields `benchmark`, `model`, `task_id`, and `sol_idx` together to match candidates across files.

The [README](README.md) explains how to reproduce the statistical analyses from the recorded labels, execution data, and evaluator scores. The release includes numerical candidate records. Program source and test inputs are outside its scope.

## Evaluation sets

| `unit` | Tasks | Candidates | Use |
|---|---:|---:|---|
| `oof` | 1,670 | 5,010 | Out-of-fold predictions from five-fold cross-validation on HumanEval+, MBPP+, and BigCodeBench |
| `fixed` | 169 | 507 | Fixed test split of the same three benchmarks |
| `external` | 611 | 1,833 | Transfer to LiveCodeBench (LCB) |

The fixed test tasks also appear in the out-of-fold analysis. All candidates for a task stay in the same partition. The fixed split assigns 1,335 tasks to training, 166 to validation, and 169 to testing.

## Candidate records

The [candidate manifest](data/candidates/candidate_manifest.csv) contains one row per candidate. CSV files use UTF-8 and include a header row.

| Field | Definition |
|---|---|
| `benchmark` | Dataset identifier. `HumanEvalPlus` denotes HumanEval+ and `MBPP` denotes MBPP+. The other values are `BigCodeBench` and `LiveCodeBench`. |
| `model` | Generator. `DeepSeek` denotes DeepSeek-R1-Distill-Qwen-32B (R1), `Qwen` denotes Qwen2.5-Coder-7B-Instruct, and `Llama` denotes Meta-Llama-3-8B-Instruct. |
| `task_id` | Task identifier including the benchmark name. |
| `sol_idx` | Candidate index within a generator and task. Always 0 because each generator supplies one candidate. |
| `label_full` | 1 if the candidate passed the full available test suite, 0 otherwise. |
| `crashed` | Execution status. A value of 1 indicates an exposed-test execution failure or a missing-code flag. A value of 0 means no crash was recorded. |
| `no_code` | 1 if the record is flagged for missing code, 0 otherwise. Use the manifest field for status reconstruction. The column with this name in the RQ1 prediction files is a score. |
| `exposed_pass_frac` | Fraction of exposed tests passed, from 0 to 1. Used to define the NC+EP subset only, never as a predictor. |
| `split` | Fixed partition assignment (`train`, `val`, `test`, or `heldout`). |
| `outer` | Out-of-fold evaluation fold, numbered 0–4. A value of −1 identifies candidates outside cross-validation. |
| `cv0`–`cv4` | Candidate role in each fold (`train`, `val`, `test`, or `heldout`). |
| `lab` | BigCodeBench study label, equal to `label_full` on that benchmark. |
| `off` | Alternative label from the official BigCodeBench evaluator. It differs from the study label for 20 of 3,396 candidates. |

The [BigCodeBench sensitivity analysis](data/sensitivity/bigcodebench/) compares the two label sets. Fields specific to that benchmark are blank or `NaN` elsewhere.

## Execution evidence

The exposed tests are the first half of each suite, rounded to the nearest integer with ties rounded to even and a minimum of one test. An incorrect answer alone does not trigger the crash detector.

The [execution records](data/candidates/execution.csv) identify the detector used for each benchmark. Its binary output, `detector_flag`, covers exposed tests only.

| Benchmark | `component` | What triggers the detector |
|---|---|---|
| HumanEval+, MBPP+ | `call_failed` | A selected call raises an exception or times out. |
| BigCodeBench | `test_errored` | An import fails, the solution raises an exception, or a selected test method times out. |
| LiveCodeBench | `lcb_exposed_crash` | The program exits abnormally or times out on a selected input. |

The rule `crashed = detector_flag OR no_code` reproduces all 6,843 recorded statuses. This checks consistency across the released records. Labeling and detection can share cached executions.

### LiveCodeBench coverage

LiveCodeBench lists public tests before private tests. The selected prefix includes private inputs on 601 of 611 tasks. The 100-test limit applies only to the pool used for exposure. The largest suite contains 52 tests, so the limit affects no task.

The methods draw on the same selected tests but differ in how much evidence they use.

| Method | Evidence available for scoring |
|---|---|
| Crash detector | Execution status across all exposed tests. |
| Trace-conditioned judges | Up to six exposed tests, with up to 300 characters per input. On 533 tasks, more than six tests were exposed. |
| ICT-Eval | Up to 300 events per trace. The joined traces are limited to 1,536 characters and then to 512 tokens. |
| AllExposed | Compact summaries of inputs, outputs, and states for every exposed test. The content budget is 510 tokens for the fixed split and OOF seed 42, and 384 for OOF seeds 43 and 44. |
| No-trace | A single encoder processes the specification and candidate code. |
| LEVER | Execution results or errors share a 512-token input with the specification and code. |

[LCB coverage](data/candidates/lcb_coverage.csv) reports test counts. [LEVER coverage](data/candidates/lever_coverage.csv) reports result counts and input truncation. [Trace budgets](data/candidates/trace_budgets.csv) summarize how many traces fit within each encoding, including the 384-token AllExposed diagnostic. Trace markers count the tests represented in each encoding.

## Scores and predictors

The [RQ1 prediction files](data/predictions/) contain one column per score for each evaluation set. Higher scores favor selection.

| Identifier | Paper term | Definition |
|---|---|---|
| `prior_model` | Generator success rate | Fraction of the generator's candidates that passed the full suite on the fitting tasks. |
| `crash` | Crash detector | 1 − `crashed`. |
| `prior_model_nc` | Combined rule | Generator success rate multiplied by the crash detector score. |
| `lr_identity` | Logistic M2 | Generator and benchmark identity. |
| `lr_status` | Logistic M3 | Generator identity, benchmark identity, and execution status. |
| `orig_*` | ICT-Eval | Score from the standard trace representation. |
| `alltests_*` | AllExposed | Score from the compact representation of all exposed tests. |
| `notrace_*` | No-trace | Score from the separately trained model without an execution encoder. |

The 27 judge configurations combine three strategies (Vanilla, CodeJudge, ICE-Score), three judge models (R1, Qwen, Llama), and three evidence conditions. A name without an evidence suffix denotes specification and code alone. The suffixes `_inputs` and `_trace` indicate additional test inputs and trace evidence, respectively. Unparsed responses receive 0.5.

### Logistic models

G predicts candidate correctness from generator identity. M2 adds benchmark identity, and M3 adds execution status. These models use an intercept and one-hot encoding for categorical features. A benchmark unseen during fitting has all benchmark indicators set to zero.

P1 and P2 learn to rank candidates within a task. P1 uses generator identity and P2 adds execution status. Both fit differences between the features of correct and incorrect candidates without an intercept. For a task with *k* correct–incorrect pairs, each ordering of each pair receives weight `1/(2k)`. Candidates are ranked by their linear scores.

Logistic fits use L2 regularization, `C = 1`, tolerance `1e-9`, and at most 1,000 iterations.

### Adding evaluator scores

Each fitted single-score model adds the log odds of an evaluator score after clipping it to [0.000001, 0.999999]. The baseline and augmented model use the same fitting and evaluation tasks.

| Analysis | Fitting records | Evaluation records |
|---|---|---|
| Fixed test | [498 validation candidates](data/partitions/validation_scores.csv) | [507 test candidates](data/augmentation/predictions_fixed.csv) |
| External | [5,010 OOF candidates](data/augmentation/predictions_oof_all.csv) | [1,833 LCB candidates](data/augmentation/predictions_external.csv) |

For standalone OOF predictors, each fold uses its training rows and sets validation rows aside. The OOF ICT-Eval sensitivity analysis applies a fixed update for each seed instead of fitting a second model on pooled OOF scores.

```text
sigmoid(logit(lr_status) + 2 * orig_sXX - 1)
```

Here `XX` is the seed. A score of 0.5 leaves the M3 prediction unchanged.

In the [augmentation files](data/augmentation/), `base_*` identifies the input scores. Columns beginning with `M0` through `M6` store model probabilities. The files `fit_lineage.csv`, `lineage_candidate_ids.csv`, and `score_model_lineage.csv` link fits to candidate sets and score sources. The [source map](results/generated/sensitivity/ranking/source_map.csv) distinguishes individual scores from averages across fold models.

## Matching the paper's comparisons

- **RQ1 and standalone RQ2.** The [standalone comparison](results/generated/rq2/standalone_methods.csv) covers 33 methods per evaluation set. ICT-Eval metrics are computed separately for seeds 42, 43, and 44 and then averaged.
- **Augmented RQ2 and RQ3.** The [paired comparisons](results/generated/tables/rq3_all_paired_effects.csv) cover 47 fixed-test and 42 external single-score configurations. The fixed-test file has 50 `base_*` columns. Three CodeScore columns fall outside the evaluator families compared in the paper.
- **Table V.** `M5_seed_average` averages the three augmented probabilities before evaluation. Its M2 counterpart is `orig_seed_probability_average`. By contrast, `orig_seed_average` averages the evaluator scores before fitting. `M6` combines ICT-Eval and No-trace.
- **M2 ranking comparisons.** The pipeline refits M2 and checks the results against [stored probabilities](data/augmentation/m2_probabilities.csv). It uses their stored precision to preserve ties.

### Changing the generator pool

The generator pools are the full trio, R1–Qwen (`DQ`), R1–Llama (`DL`), and Qwen–Llama (`QL`). The judges stay the same when the candidate generators change. Each analysis compares 33 evaluator configurations. The generator success rate, crash detector, and combined rule are separate controls.

| Evaluator | Reported comparison (`pools`) | Table IV sensitivity analysis (`standalone`) |
|---|---|---|
| ICT-Eval | Seed 42 | Mean of the three seed-specific metrics |
| No-trace | Seed 42 | Excluded |
| LEVER, OPENIA, RankEF | Seed 42 for each | Seed 42 for each |
| Code-DiTing | 1.5B | 1.5B and 7B |
| LLM judges | All 27 configurations | All 27 configurations |

The [ranking results](results/generated/sensitivity/ranking/) contain `performance.csv` and `contrasts.csv` for `analysis=pools`, and `standalone_pool_performance.csv` and `standalone_pool_contrasts.csv` for the Table IV comparison. Averaging metrics across seeds does not identify a single set of top-ranked candidates.

To reproduce the Qwen–Llama comparison on LCB, filter [qwen_llama_external.csv](results/generated/tables/qwen_llama_external.csv) to `baseline=prior_model_nc`. Group by `analysis` and count positive top-1 differences. Among these, count rows with `bh < 0.05`.

| Analysis | Positive differences | Significant improvements | Adjusted p-value for trace-conditioned R1 Vanilla |
|---|---:|---:|---:|
| `pools` | 6/33 | 1 | 0.0447841 |
| `standalone` | 7/33 | 1 | 0.0444043 |

Code-DiTing 7B accounts for the additional positive difference. Trace-conditioned R1 Vanilla (`vanilla_DeepSeek_trace`) is the only significant improvement in both comparisons. Its estimated gain is unchanged. The adjusted p-values differ because the two panels include different comparisons.

## Reading the results

The `cohort` field identifies the candidate subset. `full` includes all candidates. NC (`recorded_nc`) retains candidates with no recorded crash. NC+EP (`exposed_pass_nc` or `recorded_nc_exposed_pass`) additionally requires passing every exposed test. Filtering preserves the scores and excludes tasks with no eligible candidate.

| Metric | Interpretation |
|---|---|
| AUROC | How often a correct candidate scores above an incorrect candidate drawn from the same benchmark, with half credit for ties. |
| Pairwise accuracy | Within each task containing both labels, the fraction of correct–incorrect pairs ranked correctly, with half credit for ties. Each eligible task receives equal weight. |
| Top-1 accuracy | Mean fraction of correct candidates among those tied for the highest score on each task. This is the expected accuracy under uniform tie-breaking. |
| Oracle top-1 | Fraction of tasks with at least one correct candidate. |
| Somers' D | Association between a task's mean score and its fraction of correct candidates. |

Macro averages give each benchmark equal weight. Percentile confidence intervals use 10,000 paired bootstrap samples of tasks drawn within each benchmark.

The primary RQ3 analysis applies Holm correction separately in each evaluation set to six ICT-Eval tests (three seeds each for AUROC and pairwise accuracy). [Holm sensitivity results](results/generated/sensitivity/ranking/holm.csv) also include top-1 accuracy, bringing the total to nine tests per set.

Exploratory RQ3 comparisons use Benjamini–Hochberg (BH) correction within each evaluation set, candidate subset, benchmark or aggregate, and metric. The M2 ensemble uses the centered-bootstrap comparison family. Generator-pool, augmentation, judge, and variant comparisons have separate BH families within each evaluation set. For each generator panel, correction includes all defined p-values in that family before filtering to a specific pair of generators.

In `selection.csv`, a change in the top-ranked candidates can leave top-1 credit unchanged. Gains and losses account for ties. The file distinguishes benchmark counts, pooled totals, and equal-benchmark rates. Judge comparisons match task, correctness, strategy, and evidence condition, then compare each judge's contrast with the mean contrast of the other two. These associations alone do not establish a causal preference.
