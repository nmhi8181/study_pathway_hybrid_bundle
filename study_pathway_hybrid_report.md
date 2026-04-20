# Study Pathway Hybrid Pipeline Report

Source reviewed: `C:\Users\hanaf\Downloads\study_pathway_hybrid_pipeline (2).py`

## Executive Summary

The original file is a Google Colab notebook export used to predict `ACADEMIC_PROGRAM` from a mixture of static tabular features and short temporal feature pairs. Its central modeling idea is strong: it combines a static MLP branch with a causal temporal branch built from a Temporal Convolutional Network and a forward recurrent layer, then fuses both representations for multi-class classification.

The notebook is valuable as a research prototype, but the export itself is not a clean Python program. It contains duplicated cells, repeated class/function definitions, notebook-only commands, embedded markdown artifacts, and global-state dependencies that make it hard to run or maintain as a normal script.

## Core Pipeline

The intended workflow is:

1. Load a CSV dataset from Google Drive.
2. Detect the target column automatically.
3. Detect a group identifier, sensitive attributes, and temporal feature pairs such as `*_S11` and `*_PRO`.
4. Build engineered temporal features:
   - `change = PRO - S11`
   - `ratio = PRO / (S11 + epsilon)`
5. Split the dataset into train, validation, and test sets.
6. Preprocess static features with imputation, scaling, and one-hot encoding.
7. Build a 2-step temporal tensor for the sequential branch.
8. Train a hybrid model:
   - static branch: MLP encoder
   - temporal branch: causal TCN + LSTM or GRU
   - fusion head: classifier over concatenated embeddings
9. Evaluate with accuracy, macro-F1, confusion matrices, and optional fairness analysis.
10. Compare against an XGBoost baseline on static features.

## Architecture

The key model components are:

- `CausalConv1d`: prevents future leakage in temporal convolutions.
- `TCNBlock`: stacked causal convolutions with residual connections.
- `TemporalEncoder`: TCN blocks followed by a forward recurrent layer.
- `StaticEncoder`: MLP for non-temporal features.
- `HybridModel`: late fusion of static and temporal representations.

This design is well aligned with the stated objective of filtering temporal patterns while accumulating information forward through time.

## Strengths

- Clear research objective and coherent hybrid modeling design.
- Automatic schema detection makes it adaptable to similar datasets.
- Useful engineered temporal features add interpretable progression signals.
- Fairness and baseline comparison broaden the evaluation beyond raw accuracy.
- Multiple optimization attempts show serious experimentation.

## Main Problems in the Export

- The file is a notebook history, not a clean script.
- The same classes and functions are redefined many times.
- Several sections depend on variables created in earlier cells.
- Colab-only commands and helpers remain in the export.
- Markdown fence content was accidentally inserted into the Python file.
- Some later experiment cells use weaker evaluation practice, including test-set-driven decisions.

In practice, this means the `.py` file cannot be trusted as a clean top-to-bottom executable artifact.

## What Was Cleaned

A cleaned runnable script was created at:

- [study_pathway_hybrid_clean.py](/D:/codex/study_pathway_hybrid_bundle/study_pathway_hybrid_clean.py)

This cleaned version keeps the notebook's main idea while removing the notebook-specific clutter. It includes:

- schema detection
- minority-class handling
- engineered temporal features
- train/validation/test splitting
- optional random-search hyperparameter tuning
- optional cross-validation on the train+validation pool
- optional `--compare-model-families` sweep across all four hybrid families
- final retraining on combined train+validation data with an internal validation split
- static preprocessing
- temporal tensor construction
- the hybrid neural model
- multiple model-family choices: `hybrid_tcn_lstm`, `ft_transformer_gru_attention`, `xgboost_temporal_gru`, and `deepfm_temporal_tcn`
- training with early stopping and scheduler support
- test evaluation
- optional XGBoost baseline
- optional fairness metrics
- saved reports, plots, metrics, and CSV/Markdown experiment summary tables

If `--output-dir` is omitted, the script now writes outputs into the same folder as the script bundle.

## Recommended Use

Use the cleaned script for repeatable experiments and the original export only as historical research context.

Suggested workflow:

1. Start with the cleaned script on the dataset.
2. Validate the reported metrics on a strict split.
3. Reintroduce only the extra experiments you actually need, such as cross-validation or expanded tuning.
4. Keep test-set decisions separate from model selection.

## Bottom Line

The notebook contains a good research prototype, but the export itself is not maintainable. The cleaned script preserves the useful pipeline and turns it into something that can be run, inspected, and extended more safely.
