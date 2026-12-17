# Do Learned Correctness Evaluators Improve Cross-Generator Code Selection?

This repository provides the experimental records and analysis scripts used to reproduce the statistical results reported in the paper. The study compares six learned evaluators and 27 LLM judge configurations with inexpensive rules for choosing a correct Python candidate from different generators.

## Data

The 6,843 candidates cover 2,281 tasks, with one candidate each from DeepSeek-R1-Distill-Qwen-32B, Qwen2.5-Coder-7B-Instruct and Meta-Llama-3-8B-Instruct. HumanEval+, MBPP+ and BigCodeBench contribute 5,010 out-of-fold (OOF) candidates. The 507 fixed-test candidates are a subset of these. LiveCodeBench contributes 1,833 external candidates.

Correctness labels use the full available test suite. Exposed-test detector flags and the missing-code override reconstruct all 6,843 recorded execution statuses. Incorrect output alone does not constitute a crash. LiveCodeBench exposes a public-first prefix that includes private inputs. Methods differ in how much evidence they can represent. See the [data dictionary](DATA_DICTIONARY.md) for definitions, inputs and score mappings.

## Reproduction

Use Python 3.12, a C++ compiler available as `g++` and a POSIX shell. Run from the repository root with Python 3.12 selected as `python3`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --quick
python reproduce.py
python verify.py
```

The quick command tests metric invariants. The full CPU run uses frozen predictions, refits statistical models and runs 10,000 task-bootstrap replicates. Reproduction begins with recorded labels and scores and requires no candidate execution or neural inference.


## Repository structure

- `data/` contains labels, execution fields, score matrices and task partitions.
- `config/`, `src/`, `analysis/` and `tests/` contain settings, data access, analyses and checks.
- `results/reference/` contains fixed references. The paths below are relative to `results/generated/`. Additional figures and tables are in `supplement/`.

| Paper | Results |
|---|---|
| Methodology, Tables I–III | `tables/dataset.csv`, `tables/training.csv`, `tables/instruments.csv` |
| RQ1, Table IV and Figure 2 | `tables/rq1_oof.csv`, `rq1/paired_intervals.csv`, `rq1/benchmark_intervals.csv`, `figures/rq1_benchmarks.pdf` |
| RQ2, Figure 3 | `rq2/standalone_metric_agreement.csv`, `rq2/augmented_metric_agreement.csv`, `figures/rq2_agreement.pdf` |
| RQ3, Table V and Figure 4 | `tables/rq3_ict.csv`, `tables/rq3_direction_counts.csv`, `tables/rq3_all_paired_effects.csv`, `figures/rq3_histograms.pdf` |
| Generator pools, variants, ranking models, judges and execution coverage | `sensitivity/ranking/`, `tables/qwen_llama_external.csv`, `tables/ict_variants.csv` |
| Execution-independent baselines and label sensitivity | `sensitivity/m2_augmentation_effects.csv`, `sensitivity/bigcodebench/` |


