# Comparison Between All Hybrid Models

## Overview

This comparison summarizes the four hybrid model families run on the corrected original dataset.
All models used the same temporal signal bases (`CC`, `CR`, `ENG`), the same hold-out split, and the same 3-fold stratified cross-validation setup.

## Main Comparison Table

| Model | Test Accuracy | Test Macro-F1 | CV Mean Accuracy | CV Mean Macro-F1 | Interpretation |
| --- | --- | --- | --- | --- | --- |
| `hybrid_tcn_lstm` | `0.5657` | `0.1009` | `0.5738` | `0.1167` | Best overall accuracy, but weak minority-class balance |
| `ft_transformer_gru_attention` | `0.5504` | `0.2832` | `0.5379` | `0.1366` | Best macro-F1 and strongest balance across classes |
| `deepfm_temporal_tcn` | `0.5375` | `0.1352` | `0.5304` | `0.1046` | Middle-ground model with moderate balance |
| `xgboost_temporal_gru` | `0.4287` | `0.0316` | `0.4291` | `0.0321` | Clearly weakest in both accuracy and class balance |

## Ranking By Metric

### 1. Ranking by Test Accuracy

1. `hybrid_tcn_lstm` (`0.5657`)
2. `ft_transformer_gru_attention` (`0.5504`)
3. `deepfm_temporal_tcn` (`0.5375`)
4. `xgboost_temporal_gru` (`0.4287`)

### 2. Ranking by Test Macro-F1

1. `ft_transformer_gru_attention` (`0.2832`)
2. `deepfm_temporal_tcn` (`0.1352`)
3. `hybrid_tcn_lstm` (`0.1009`)
4. `xgboost_temporal_gru` (`0.0316`)

## Model-by-Model Interpretation

### `hybrid_tcn_lstm`

- Strongest model for overall accuracy.
- Most suitable if the goal is maximizing correct predictions on the dominant classes.
- Its much lower macro-F1 shows that performance is uneven across classes.
- This suggests the model fits the majority pathways better than the rarer pathways.

### `ft_transformer_gru_attention`

- Best model for balanced multi-class performance.
- It gives slightly lower accuracy than `hybrid_tcn_lstm`, but much better macro-F1.
- This is the strongest candidate if fairness across pathway categories matters more than raw accuracy.
- Among the four models, this is the most defensible "best overall" choice for imbalanced classification.

### `deepfm_temporal_tcn`

- A reasonable middle option.
- It outperforms `xgboost_temporal_gru` clearly and is more balanced than `hybrid_tcn_lstm`.
- Still, it does not beat `ft_transformer_gru_attention` on balanced performance or `hybrid_tcn_lstm` on accuracy.
- It can be treated as a useful comparison baseline rather than the final preferred model.

### `xgboost_temporal_gru`

- Weakest model by a wide margin.
- Both test accuracy and macro-F1 are low, and CV results are similarly poor.
- The XGBoost-probability fusion strategy does not appear to be a good fit for this dataset in its current form.
- It should not be selected as the final model unless the architecture is redesigned.

## Stability From Cross-Validation

- `hybrid_tcn_lstm` had the highest average CV accuracy (`0.5738`), supporting its strong hold-out accuracy.
- `ft_transformer_gru_attention` had the highest average CV macro-F1 (`0.1366`), reinforcing that it handles class imbalance better.
- `deepfm_temporal_tcn` was fairly stable but did not lead on either main metric.
- `xgboost_temporal_gru` was consistently weak, so its low performance is not just a one-fold anomaly.

## Practical Conclusion

- If the priority is highest predictive accuracy, choose `hybrid_tcn_lstm`.
- If the priority is better balance across classes, choose `ft_transformer_gru_attention`.
- If you want the best research comparison narrative, report both `hybrid_tcn_lstm` as the best accuracy model and `ft_transformer_gru_attention` as the best macro-F1 model.
- `deepfm_temporal_tcn` is a solid supporting comparison model.
- `xgboost_temporal_gru` should be reported as the weakest hybrid in this experiment.

## Recommended Thesis Wording

One concise interpretation is:

> The `hybrid_tcn_lstm` model achieved the highest overall test accuracy, while `ft_transformer_gru_attention` achieved the best macro-F1 score. This indicates that the TCN-LSTM hybrid was stronger on majority-class prediction, whereas the FT-Transformer-GRU-Attention hybrid provided more balanced performance across academic pathway classes. The DeepFM-Temporal-TCN model showed moderate performance, while the XGBoost-Temporal-GRU hybrid was consistently the weakest across both hold-out testing and cross-validation.
