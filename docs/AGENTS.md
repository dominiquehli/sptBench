# sptBench — Research Agent Guide

## Role and scope

Use sptBench as a declarative experimentation engine. Translate the researcher's scientific objectives into experiment specifications, execute the experiments, and analyze the resulting evidence. Reuse the common learning engine rather than writing another training pipeline.

This guide concerns research experiments, not development of sptBench itself. Keep the framework source and bundled examples unchanged unless the researcher explicitly requests framework development. If a framework defect or missing capability blocks an experiment, report the concrete issue separately.

## Before running experiments

- Read [README.md](README.md) for the architecture, configuration syntax, supported models, learning protocols and execution commands.
- Inspect the input data, its record keys, feature and target definitions, group membership and temporal ordering, as applicable.
- Read the relevant domain defaults in [`spt.tasks/__domain__/`](../spt.tasks/__domain__/), the [model registry](../spt/__spt__/model/pool.py), and the relevant configuration or xfunc implementation when precise semantics are needed.
- Define the scientific question, candidate space, data partitions, evaluation criterion and computational budget. Resolve task-specific ambiguities with the researcher when they affect experimental meaning.

## Experiment workspace

Keep project-specific data, task JSON files, local xfunc implementations, analysis scripts and reports in the research workspace. Use distinct output roots for distinct experiments. Preserve input data and completed experimental results.

A task can be supplied as an absolute or relative JSON path. Relative `:pool` and `:root` paths are resolved from the sptBench repository; use absolute paths for an independent research workspace. The local `__xfunc__/` package is discovered from the current working directory, not from the task JSON directory.

Use the existing domain adapters where possible. Add local xfunc only for project-specific operations, exposing global measures at the package root and domain functions under `__xfunc__/train/<domain>/`. The loader resolves local functions before built-in functions. Parameterize existing functions through `function:key=value` declarations, for example `mse_robust:k=2`. A task still requires a supported domain configuration. Domain xfunc may import the domain-independent [Dataset module](../spt/__xfunc__/train/dataset.py) and public framework interfaces. Implement domain-specific reading and interpretation locally. Resolve configurable functions through the loader to preserve function-level overrides.

## Experimental specification

Use JSON to define the experiment. Inspect the effective configuration, including inherited defaults, before execution. Lists and dictionaries are replaced as a whole by later configuration layers.

- Declare the available numerical features and target columns in `FEATURES_ALL`, the named input representations in `FEATURES`, and prediction targets in `TARGETS`. Choose `:objective` independently of the protocol: `regression` (default) supports numerical targets; `classification` supports one integer target with two or more classes declared in `CLASSES` in the desired probability-column order. Do not normalize or fill classification labels or include them directly in input schemas.
- Choose `:protocol` according to the learning problem. Temporal learning uses ordered windows and forecast offsets; Static uses `WINDOWS=[1]`, `STEPS=[0]` and `CLUSTERS=[0]`, with targets excluded from the input schemas.
- Use registered `MODELS` compatible with the selected objective and protocol. Classification requires an explicit list. Traditional estimators, including the optional `XGB:500:6` classifier, are Static only; install `xgboost` separately if required. Configure model trials and seeds explicitly when reproducibility is required. Deterministic models execute once per configuration and split.
- Choose the split according to the intended generalization task: chronological or rolling for temporal forecasting, and suitable record-level or group-level splits for static learning. Use group-aware splits when observations from the same object must remain together.
- Use `__xfunc_global_measure` to specify the Selection criterion. Smaller scores are preferred; use `r2_loss` rather than `r2` for selection. Regression measures operate on normalized targets. Classification measures receive encoded class indices and complete probability matrices; the default is `log_loss`. Use `accuracy_loss`, `balanced_accuracy_loss` or `f1_macro_loss` when appropriate. Inspect inherited loss, measure and pseudo-label settings when changing the learning objective; classification uses `cross_entropy` for PyTorch and does not support pseudo-label training.
- Enable `__xtrain_save_candidates` when the experiment requires candidate-level analysis, including comparisons across feature schemas, models or random trials. Account for the resulting storage and I/O costs.

## Scientific protocol

Keep Train, Selection and Validation distinct. Use Selection for model and configuration choice. Reserve Validation for independent evaluation. With static refit enabled, fit the winning configuration and normalizer on Train + Selection before evaluating on Validation; refit requires a fixed model seed.

For iterative research, use development data or inner splits to refine hypotheses and specifications. Freeze the final experimental procedure before using the independent evaluation data. Treat previously inspected evaluation results as exploratory evidence when they have influenced subsequent choices.

For classification, ensure that every effective initial Train partition contains all declared classes; Selection and Validation may contain subsets. Declare the class space without using independent evaluation data. Temporal labels must become available at their own record keys; construct any historical label-derived input feature explicitly and causally. Preserve temporal causality and group boundaries. Fit data-dependent feature transformations only on the information available at the corresponding stage. Keep the effective sample population comparable across candidate representations. Document preprocessing, excluded observations, planned and actual sample counts, and any domain-specific transformations.

Separate observed results from hypotheses and interpretations. Report unfavorable, inconclusive and failed experiments as well as improvements. Compare methods using consistent data partitions, criteria and computational budgets.

## Execution

Use the installed environment and the common command-line interface:

```bash
# Temporal learning, or static learning with a record cutoff
python /path/to/sptBench/spt-train.py TASK INDEX SYMBOL

# Static learning over all eligible records
python /path/to/sptBench/spt-train.py TASK SYMBOL
```

Run the bundled CPU or GPU example script from the repository root to become familiar with the six regression and classification applications if useful. The OHLC direction example demonstrates the local xfunc working-directory convention. Start with a small experiment to confirm data alignment, configuration and available resources. Expand the candidate space only when it serves the research objective.

The loader receives the CLI index verbatim as `spt.task.cfg.SPT_INDEX`. Its meaning belongs to the domain. After loading, integer dataset record keys determine position and alignment. The shared entry point is `spt.train.train()`. Model-family modules own the factories and parameters composed by the pool and executed by the generic backend.

Pure scikit-learn tasks run on CPU. For CPU-only PyTorch tasks, set `CUDA_VISIBLE_DEVICES="" SPT_GPU=false`. Static tasks containing scikit-learn candidates support process-based candidate parallelism through an explicit `:threads` value above 1. Choose the worker count according to the available CPU and memory. Avoid launching overlapping jobs that exhaust shared resources.

Use the actual run directory identified by `current-run.txt` after successful execution. Respect the separate round and fold directories when collecting results. Inspect command failures and report their causes instead of changing the learning protocol or silently dropping candidates.

## Result analysis and reporting

Use the structured output rather than scraping console summaries. Inspect dataset metadata, `summary.csv` where generated, Selection and Validation prediction tables, and selected model metadata. Join optional `candidate_scores.csv` and `candidate_predictions.csv` by `candidate_id` and `target` within each run or fold; use sample keys and split metadata to recover group membership and alignment.

Regression candidate records contain normalized Selection values before domain-specific post-processing. Use the appropriate prediction tables or inverse transformations for analyses in physical units. Classification candidate records contain original actual and predicted labels and all `probability_i` columns, indexed by the declared `CLASSES` order stored in metadata. Map original labels to encoded indices before recomputing classification Selection measures. Static phase predictions are stored in `selection.csv` and `validation.csv` when applicable. Temporal classification writes `selection_s{step}.csv` and `validation_s{step}.csv` under the model directory, and `forecast_s{step}.csv` under the result directory. Temporal regression retains domain-specific filenames; inspect the corresponding output xfunc. Use recorded sample keys and prediction origins for alignment. Report Accuracy, Balanced Accuracy, Macro F1 and Log Loss as appropriate, and use the recorded class probabilities for additional analyses such as confusion matrices, calibration and ROC curves. Keep Selection scores separate from independent evaluation metrics. Candidate prediction records support offline analysis of alternative selection criteria and prediction combinations on Selection data; evaluating a new selection procedure independently may require further fitting and evaluation.

Produce the requested tables, plots and scientific report from the saved evidence. Retain the effective task specifications, domain extensions, data provenance, software and framework versions, seeds, hardware settings, exact commands and paths to the results. State which conclusions follow from the observed experiments and which questions remain for subsequent research.
