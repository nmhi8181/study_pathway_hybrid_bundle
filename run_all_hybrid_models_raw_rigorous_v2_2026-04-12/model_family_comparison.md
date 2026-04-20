# Model Family Comparison

Corrected comparison run on the original dataset after excluding target-derived helper columns from the feature set.

| model_family | status | test_accuracy | test_macro_f1 | cv_mean_val_accuracy | cv_mean_val_macro_f1 | cv_std_val_accuracy | cv_std_val_macro_f1 | epochs_last_run | temporal_pair_count | temporal_pairs | removed_classes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid_tcn_lstm | completed | 0.5657 | 0.1009 | 0.5738 | 0.1167 | 0.0159 | 0.0095 | 10 | 3 | CC, CR, ENG | INDUSTRIAL CONTROL AND AUTOMATION ENGINEERING, TEXTILE ENGINEERING |
| ft_transformer_gru_attention | completed | 0.5504 | 0.2832 | 0.5379 | 0.1366 | 0.0061 | 0.0193 | 10 | 3 | CC, CR, ENG | INDUSTRIAL CONTROL AND AUTOMATION ENGINEERING, TEXTILE ENGINEERING |
| xgboost_temporal_gru | completed | 0.4287 | 0.0316 | 0.4291 | 0.0321 | 0.0009 | 0.0008 | 10 | 3 | CC, CR, ENG | INDUSTRIAL CONTROL AND AUTOMATION ENGINEERING, TEXTILE ENGINEERING |
| deepfm_temporal_tcn | completed | 0.5375 | 0.1352 | 0.5304 | 0.1046 | 0.0049 | 0.0075 | 10 | 3 | CC, CR, ENG | INDUSTRIAL CONTROL AND AUTOMATION ENGINEERING, TEXTILE ENGINEERING |
