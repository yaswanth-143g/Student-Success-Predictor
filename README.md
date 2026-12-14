# Student Success Predictor (Day-60 Early Warning)

Day-60 student at-risk prediction dashboard built on the Open University Learning Analytics Dataset (OULAD) with `HistGradientBoostingClassifier`, role-based portal login, and live auto-retraining.

## Project Files

- `student_success_predictor.ipynb`: Feature engineering (up to Day 60), model comparison, evaluation, and saving the base model bundle (`models/student_success_hgb_day60.joblib` and `models/student_success_hgb_day60_base.joblib`).
- `app.py`: Streamlit dashboard with Single Student Predictor, Batch Scoring, Threshold Lab, Auto-Retrain & Artifacts, and per-user Prediction History tabs.
- `retrain_helper.py`: Deduplication, held-out test-set leakage filtering, atomic model saving, and auto-retrain/reset helpers.
- `auth.py`: SQLite + PBKDF2-HMAC-SHA256 (600,000 iterations) account registration and login portal.
- `tests/`: Automated `pytest` suite covering authentication, retraining/deduplication, and scoring utilities.

## Setup

1. Create/activate a Python 3.13 environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place the OULAD CSV files inside `dataset/` (or `dataset.zip` in the project root) and run all cells of `student_success_predictor.ipynb` to generate:
   - `data/processed/train_features_day_60.parquet`
   - `data/processed/test_features_day_60.parquet`
   - `models/student_success_hgb_day60.joblib`
   - `models/student_success_hgb_day60_base.joblib`

## Running the Dashboard

```bash
streamlit run app.py
```

### Roles & Administrator Invite Code

- New self-registrations can create `Advisor` or `Instructor` accounts directly.
- Creating an `Administrator` account requires setting the `SSP_ADMIN_INVITE_CODE` environment variable before starting Streamlit and entering that code during registration.
- `Guest` mode can preview single-student predictions and built-in test samples, while submitting verified outcomes, uploading batch files, downloading scored CSVs, and resetting the verified buffer require logging in.

## Running Tests

```bash
pytest
```
