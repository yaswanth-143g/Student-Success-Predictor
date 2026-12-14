from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import app as app_mod

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "student_success_hgb_day60.joblib"
TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "train_features_day_60.parquet"


def test_append_csv_handles_empty_and_whitespace_files(tmp_path: Path):
    csv_path = tmp_path / "submitted_predictions.csv"
    csv_path.write_bytes(b"")
    app_mod.append_csv(csv_path, pd.DataFrame([{"id_student": 1, "score": 0.25}]))
    assert len(pd.read_csv(csv_path)) == 1

    app_mod.append_csv(csv_path, pd.DataFrame([{"id_student": 2, "score": 0.75}]))
    assert len(pd.read_csv(csv_path)) == 2

    ws_path = tmp_path / "whitespace.csv"
    ws_path.write_text("  \n", encoding="utf-8")
    app_mod.append_csv(ws_path, pd.DataFrame([{"id_student": 3}]))
    assert len(pd.read_csv(ws_path)) == 1


def test_compute_threshold_metrics_single_class():
    res_zero = app_mod.compute_threshold_metrics(
        np.array([0, 0, 0]), np.array([0.1, 0.2, 0.1]), 0.35
    )
    assert res_zero["TN"] == 3 and res_zero["TP"] == 0

    res_one = app_mod.compute_threshold_metrics(
        np.array([1, 1, 1]), np.array([0.8, 0.9, 0.7]), 0.35
    )
    assert res_one["TP"] == 3 and res_one["TN"] == 0


def test_sync_and_validate_single_student_features():
    bundle = joblib.load(MODEL_PATH)
    tr = pd.read_parquet(TRAIN_PATH)
    default_row = app_mod.build_default_row(bundle["selected_cols"], tr)

    row = dict(default_row)
    row["vle_total_clicks"] = 0.0
    row["vle_recent_14d_clicks"] = 0.0
    row["vle_active_days"] = 0.0
    row["assess_submitted_count"] = 0.0
    row["assess_missing_due_count"] = 3.0
    synced = app_mod.sync_single_student_features(row, default_row)

    assert synced["vle_mean_daily_clicks"] == 0.0
    assert synced["vle_max_daily_clicks"] == 0.0
    assert all(synced[c] == 0.0 for c in synced if c.startswith("vle_act_"))
    assert synced["assess_completion_rate"] == 0.0
    assert pd.isna(synced["assess_mean_score"])

    errs, _ = app_mod.validate_single_student_inputs(10.0, 25.0, 2.0, "")
    assert len(errs) == 1
    errs_ok, sid = app_mod.validate_single_student_inputs(50.0, 10.0, 5.0, "950100")
    assert errs_ok == [] and sid == 950100


def test_score_df_outputs_expected_columns():
    bundle = joblib.load(MODEL_PATH)
    tr = pd.read_parquet(TRAIN_PATH)
    default_row = app_mod.build_default_row(bundle["selected_cols"], tr)
    df_in = pd.DataFrame([default_row])
    scored = app_mod.score_df(df_in, bundle["pipeline"], bundle["selected_cols"], default_row, 0.35)
    assert "at_risk_probability" in scored.columns
    assert "predicted_at_risk" in scored.columns
    assert "risk_status" in scored.columns
    assert 0.0 <= float(scored["at_risk_probability"].iloc[0]) <= 1.0


def test_streamlit_app_renders_reruns_and_enforces_guest_limits():
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    # Guest mode disables Reset Verified Buffer and does not include Quick Demo Advisor Login
    reset_btns = [b for b in at.button if b.label == "Reset Verified Buffer"]
    assert len(reset_btns) == 1 and reset_btns[0].disabled is True
    assert not any(b.label == "Quick Demo Advisor Login" for b in at.button)

    at.sidebar.slider[0].set_value(0.45).run()
    assert not at.exception


def test_per_user_prediction_history_strict_isolation(tmp_path: Path):
    log_path = tmp_path / "submitted_predictions.csv"
    df_a = pd.DataFrame([{"id_student": 101, "at_risk_probability": 0.2, "predicted_at_risk": 0, "risk_status": "Not At Risk"}])
    df_b = pd.DataFrame([{"id_student": 202, "at_risk_probability": 0.8, "predicted_at_risk": 1, "risk_status": "At Risk"}])
    df_g = pd.DataFrame([{"id_student": 303, "at_risk_probability": 0.5, "predicted_at_risk": 1, "risk_status": "At Risk"}])

    app_mod.log_predictions(df_a, 0.35, submitted_by="alice", path=log_path)
    app_mod.log_predictions(df_b, 0.35, submitted_by="bob", path=log_path)
    app_mod.log_predictions(df_g, 0.35, submitted_by="Guest", path=log_path)

    hist_alice = app_mod.load_prediction_history(log_path, "alice")
    hist_bob = app_mod.load_prediction_history(log_path, "bob")
    hist_guest = app_mod.load_prediction_history(log_path, "Guest")
    hist_admin_all = app_mod.load_prediction_history(log_path, "admin1", include_all=True)

    assert list(hist_alice["id_student"]) == [101]
    assert list(hist_bob["id_student"]) == [202]
    assert hist_guest.empty
    assert len(hist_admin_all) == 3

    # Legacy CSV without submitted_by column must never leak to users
    legacy_path = tmp_path / "legacy.csv"
    df_a.to_csv(legacy_path, index=False)
    assert app_mod.load_prediction_history(legacy_path, "alice").empty


def test_app_end_to_end_user_isolation_and_persistence(tmp_path: Path, monkeypatch):
    import auth

    db_path = tmp_path / "users.db"
    log_path = tmp_path / "submitted_predictions.csv"
    auth.register_account(db_path, "alice", "alicepass123", role="Advisor")
    auth.register_account(db_path, "bob", "bobpass123", role="Advisor")

    monkeypatch.setenv("SSP_USERS_DB_PATH", str(db_path))
    monkeypatch.setenv("SSP_SUBMISSIONS_LOG_PATH", str(log_path))

    # 1. Alice logs in and runs a single-student prediction
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.session_state["session_user"] = {"username": "alice", "role": "Advisor"}
    at.run()
    assert not at.exception

    sid_inputs = [ti for ti in at.text_input if ti.label == "Student ID (Optional)"]
    sid_inputs[0].set_value("777001")
    pred_btns = [b for b in at.button if b.label == "Run Risk Prediction"]
    pred_btns[0].click().run()
    assert not at.exception

    # Alice sees 1 row in Prediction History
    assert len(app_mod.load_prediction_history(log_path, "alice")) == 1
    assert any("Saved Predictions" == m.label and m.value == "1" for m in at.metric)

    # 2. Alice logs out -> Guest cannot see Alice's in-memory result or history
    logout_btns = [b for b in at.button if "Logout" in b.label]
    logout_btns[0].click().run()
    assert not at.exception
    assert "single_result" not in at.session_state
    assert any("Guest users cannot access private user history" in info.value for info in at.info)

    # 3. Bob logs in -> sees zero of Alice's predictions
    at_bob = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at_bob.session_state["session_user"] = {"username": "bob", "role": "Advisor"}
    at_bob.run()
    assert not at_bob.exception
    assert any("No saved predictions found for your account yet." in info.value for info in at_bob.info)
    assert not any(m.label == "Saved Predictions" for m in at_bob.metric)

    # 4. Alice logs back in a brand-new session -> her saved history is loaded from disk
    at_alice_again = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at_alice_again.session_state["session_user"] = {"username": "alice", "role": "Advisor"}
    at_alice_again.run()
    assert not at_alice_again.exception
    assert any(m.label == "Saved Predictions" and m.value == "1" for m in at_alice_again.metric)
