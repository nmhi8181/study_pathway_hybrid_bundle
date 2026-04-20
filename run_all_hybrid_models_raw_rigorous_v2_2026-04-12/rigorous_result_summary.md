# Rigorous Hybrid Model Result Summary

## Run Setup

- Root folder: `D:\codex\study_pathway_hybrid_bundle\run_all_hybrid_models_raw_rigorous_v2_2026-04-12`
- Dataset: original `dataset.csv` with fallback encoding support enabled.
- Validity fix: `target_*` helper columns were excluded from the feature set before training.
- Temporal branch status: active for all families using paired bases `CC`, `CR`, and `ENG`, plus engineered change/ratio features.
- Split strategy: hold-out train/validation/test split plus 3-fold stratified cross-validation.
- Mean cross-validation epochs actually run: 8.75

## Main Findings

- Highest test accuracy: `hybrid_tcn_lstm` at `0.5657`.
- Highest test macro-F1: `ft_transformer_gru_attention` at `0.2832`.
- `xgboost_temporal_gru` underperformed strongly, suggesting the probability-fusion variant was not competitive on this dataset under the current setup.
- Accuracy and macro-F1 diverged noticeably, which indicates class imbalance remains a major challenge.

## Comparison Table

| model_family | test_accuracy | test_macro_f1 | cv_mean_val_accuracy | cv_mean_val_macro_f1 | temporal_pairs |
| --- | --- | --- | --- | --- | --- |
| hybrid_tcn_lstm | 0.5657 | 0.1009 | 0.5738 | 0.1167 | CC, CR, ENG |
| ft_transformer_gru_attention | 0.5504 | 0.2832 | 0.5379 | 0.1366 | CC, CR, ENG |
| xgboost_temporal_gru | 0.4287 | 0.0316 | 0.4291 | 0.0321 | CC, CR, ENG |
| deepfm_temporal_tcn | 0.5375 | 0.1352 | 0.5304 | 0.1046 | CC, CR, ENG |

## Output Files

- `model_family_comparison.csv`
- `model_family_comparison.md`
- `model_family_comparison.json`
- `model_family_test_metrics_bar.png`
- `model_family_metrics_heatmap.png`
- `model_family_cv_boxplot.png`
- per-family `hybrid_confusion_matrix.png` and `training_history.png` inside each model subfolder
