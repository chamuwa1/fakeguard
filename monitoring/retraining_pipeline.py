"""
Retraining Pipeline Design
============================

This document outlines the retraining strategy for the
Fake News Detection System when model drift is detected.

## Trigger Conditions
- FAKE ratio in last 1000 predictions > 80% or < 5%  (drift alert)
- Accuracy on FP/FN feedback log drops below 85%
- Manual trigger by ML engineer

## Retraining Steps

1. **Collect new data**
   - Pull from FP/FN log: `backend/logs/fp_fn_log.jsonl`
   - Optionally fetch new labelled samples from annotation tool
   - Merge with original training set

2. **Re-run data pipeline**
   ```bash
   python ml/pipeline/clean.py --input data/raw/new_data.csv --output data/processed/new_clean.csv
   ```

3. **Re-train baseline models**
   ```bash
   python ml/train.py --data ml/data/processed/merged.csv
   ```

4. **Evaluate & compare**
   - New model must achieve ≥ previous model's F1 to be promoted

5. **Bump model version**
   - Update `MODEL_VERSION` in `backend/app/predictor.py`
   - Save new artifact with version in filename, e.g. `logistic_regression_v2.pkl`

6. **Deploy and restart**
   ```bash
   docker-compose restart backend
   ```

7. **Monitor for 24h** after deployment, watch `/metrics` endpoint.

## Automation
- Cron job (daily): check drift snapshot at `/metrics`
- If `alert=true`: send Slack/email notification
- Human approval required before promoting new model to production
"""
