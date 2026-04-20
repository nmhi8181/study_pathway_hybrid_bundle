# Model Family Comparison

This table compares all requested hybrid model families run under the same pipeline.
Rows with status `skipped` were not executed successfully, usually because an optional dependency was unavailable.

| model_family | status | note | output_dir | test_accuracy | test_macro_f1 | cv_mean_val_accuracy | cv_mean_val_macro_f1 | random_search_best_val_accuracy | random_search_best_val_macro_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| deepfm_temporal_tcn | completed |  | D:\codex\study_pathway_hybrid_bundle\run_all_hybrid_models_2026-04-12\deepfm_temporal_tcn | 0.9367 | 0.2485 | 0.9365 | 0.2484 |  |  |
| ft_transformer_gru_attention | completed |  | D:\codex\study_pathway_hybrid_bundle\run_all_hybrid_models_2026-04-12\ft_transformer_gru_attention | 0.9367 | 0.2485 | 0.9365 | 0.2484 |  |  |
| hybrid_tcn_lstm | completed |  | D:\codex\study_pathway_hybrid_bundle\run_all_hybrid_models_2026-04-12\hybrid_tcn_lstm | 0.9367 | 0.2485 | 0.9365 | 0.2484 |  |  |
| xgboost_temporal_gru | completed |  | D:\codex\study_pathway_hybrid_bundle\run_all_hybrid_models_2026-04-12\xgboost_temporal_gru | 0.9057 | 0.2287 | 0.5481 | 0.0641 |  |  |
