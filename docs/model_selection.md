# Failure-model selection (Phase 4b)

- Repeated stratified CV (5 folds x 3 repeats, identical folds for all models), PR-AUC:
  LightGBM 0.796 +/- 0.042, CatBoost 0.767 +/- 0.039, Random Forest 0.729 +/- 0.041.
- Paired per-fold: LightGBM > Random Forest in 14/15 folds, CatBoost > Random Forest
  in 14/15, LightGBM > CatBoost in 12/15 (mean gap 0.028, std 0.033).
  Folds share training data: descriptive only, not a significance test.
- Decision rule B: maximize F1. LightGBM best out-of-fold threshold 0.725
  (precision 0.833, recall 0.695, F1 0.758). F1 stays within 0.01 of the best from 0.60 to 0.825.
  At the best threshold about 30% of failures are missed.
- Calibration: Brier LightGBM 0.0139, Random Forest 0.0180, CatBoost 0.0242
  (constant-prevalence baseline 0.0327). Scores are risk scores, not calibrated probabilities.
- Latency: Random Forest single row 190 ms with n_jobs=2 vs 24 ms with n_jobs=1.
  For LightGBM, preprocessing about 4.65 ms vs model about 0.93 ms (single laptop).
- Choice: LightGBM (best mean PR-AUC, fastest training, TreeExplainer support).
  LightGBM vs CatBoost is a lean, not an established difference. Hyperparameters untuned.
- Test set was also evaluated once in Phase 4a, so it is not a fresh holdout.
- Data is SYNTHETIC.