from datetime import datetime, timezone
import os
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from auth import is_admin, is_authenticated, render_sidebar_account_box
from retrain_helper import (
    get_auto_retrain_status,
    record_verified_and_auto_retrain,
    reset_auto_retrain_buffer,
)

MODEL_PATH = BASE_DIR / "models" / "student_success_hgb_day60.joblib"
TRAIN_PATH = BASE_DIR / "data" / "processed" / "train_features_day_60.parquet"
TEST_PATH = BASE_DIR / "data" / "processed" / "test_features_day_60.parquet"
USERS_DB_PATH = BASE_DIR / "data" / "users.db"
SUBMISSIONS_LOG_PATH = BASE_DIR / "data" / "submitted_predictions.csv"
VERIFIED_OUTCOMES_PATH = BASE_DIR / "data" / "verified_outcomes.parquet"

RETRAIN_EVERY_N = 10


@st.cache_resource
def load_model_bundle(path: Path):
    if not path.exists():
        return None
    return joblib.load(path)


@st.cache_data
def load_feature_tables():
    train_df = pd.read_parquet(TRAIN_PATH) if TRAIN_PATH.exists() else None
    test_df = pd.read_parquet(TEST_PATH) if TEST_PATH.exists() else None
    return train_df, test_df


def build_default_row(selected_cols: list[str], ref_df: pd.DataFrame | None) -> dict:
    defaults = {}
    for col in selected_cols:
        if ref_df is not None and col in ref_df.columns:
            s = ref_df[col]
            if pd.api.types.is_numeric_dtype(s):
                defaults[col] = float(s.median()) if s.notna().any() else 0.0
            else:
                modes = s.dropna().mode()
                defaults[col] = str(modes.iloc[0]) if len(modes) > 0 else "Unknown"
        else:
            defaults[col] = 0.0
    return defaults


def score_df(
    df: pd.DataFrame, pipe, selected_cols: list[str], default_row: dict, threshold: float
) -> pd.DataFrame:
    out = df.copy()
    for col in selected_cols:
        if col not in out.columns:
            out[col] = default_row.get(col, np.nan)
    probs = pipe.predict_proba(out[selected_cols])[:, 1]
    out["at_risk_probability"] = np.round(probs, 4)
    out["predicted_at_risk"] = (probs >= threshold).astype(int)
    out["risk_status"] = np.where(probs >= threshold, "At Risk", "Not At Risk")
    return out


def compute_threshold_metrics(y_true: np.ndarray, probs: np.ndarray, thresh: float) -> dict:
    preds = (probs >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "Threshold": round(float(thresh), 2),
        "At-Risk Recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "At-Risk Precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "Accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "TP": int(tp),
        "FN": int(fn),
        "FP": int(fp),
        "TN": int(tn),
    }


def _users_db_path() -> Path:
    return Path(os.environ.get("SSP_USERS_DB_PATH", str(USERS_DB_PATH)))


def _submissions_log_path() -> Path:
    return Path(os.environ.get("SSP_SUBMISSIONS_LOG_PATH", str(SUBMISSIONS_LOG_PATH)))


def append_csv(path: Path, df: pd.DataFrame):
    if df.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        try:
            existing = pd.read_csv(path)
            combined = pd.concat([existing, df], ignore_index=True)
        except pd.errors.EmptyDataError:
            combined = df
    else:
        combined = df
    combined.to_csv(path, index=False)


def log_predictions(
    scored_df: pd.DataFrame,
    threshold: float,
    submitted_by: str = "Guest",
    path: Path | None = None,
):
    """Append scored rows with owner, timestamp, and active threshold to the submissions log."""
    target_path = path or _submissions_log_path()
    log_df = scored_df.copy()
    log_df["submitted_by"] = submitted_by
    log_df["logged_at"] = datetime.now(timezone.utc).isoformat()
    log_df["threshold"] = threshold
    append_csv(target_path, log_df)


def load_prediction_history(
    path: Path,
    username: str,
    include_all: bool = False,
) -> pd.DataFrame:
    """
    Load saved predictions from disk strictly scoped to `username`.
    Guest or empty usernames receive an empty DataFrame; only explicit
    Administrator opt-in (`include_all=True`) returns rows across all users.
    """
    clean_user = (username or "").strip()
    if not include_all and (not clean_user or clean_user.lower() == "guest"):
        return pd.DataFrame()
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()
    if df.empty:
        return df

    if not include_all:
        if "submitted_by" not in df.columns:
            return pd.DataFrame()
        df = df[df["submitted_by"].fillna("").astype(str) == clean_user].copy()

    if "logged_at" in df.columns and not df.empty:
        df = df.sort_values(by="logged_at", ascending=False)
    return df.reset_index(drop=True)


def compute_feature_shifts(
    base_row: dict, pipe, selected_cols: list[str], base_prob: float
) -> pd.DataFrame:
    items = [
        ("assess_completion_rate", "Assessment Completion Rate"),
        ("assess_mean_score", "Mean Assessment Score"),
        ("assess_missing_due_count", "Missing Due Assessments"),
        ("assess_mean_delay", "Mean Submission Delay"),
        ("vle_recent_14d_clicks", "Recent 14d VLE Clicks"),
        ("vle_recent_ratio", "Recent 14d Click Ratio"),
        ("vle_last_active_day", "Last Active VLE Day"),
        ("vle_total_clicks", "Total VLE Clicks"),
        ("vle_active_days", "Active VLE Days"),
    ]
    rows = []
    for col, label in items:
        if col not in base_row:
            continue
        modified = dict(base_row)
        modified[col] = np.nan
        mod_prob = float(pipe.predict_proba(pd.DataFrame([modified])[selected_cols])[:, 1][0])
        val = base_row[col]
        rows.append(
            {
                "Indicator": label,
                "Current Value": round(float(val), 2) if pd.notna(val) else 0.0,
                "Risk Shift vs. Missing": round(base_prob - mod_prob, 4),
            }
        )
    return pd.DataFrame(rows).sort_values(
        by="Risk Shift vs. Missing", key=abs, ascending=False
    )


def sync_single_student_features(row_input: dict, default_row: dict) -> dict:
    """Keep hidden derived VLE and assessment features consistent with user-entered inputs."""
    synced = dict(row_input)

    total_clicks = float(synced.get("vle_total_clicks", 0.0) or 0.0)
    active_days = float(synced.get("vle_active_days", 0.0) or 0.0)
    if total_clicks <= 0.0:
        synced["vle_total_clicks"] = 0.0
        synced["vle_recent_14d_clicks"] = 0.0
        synced["vle_recent_ratio"] = 0.0
        synced["vle_active_days"] = 0.0
        for col in ("vle_mean_daily_clicks", "vle_std_daily_clicks", "vle_max_daily_clicks"):
            if col in synced:
                synced[col] = 0.0
        for col in ("vle_first_active_day", "vle_last_active_day"):
            if col in synced:
                synced[col] = np.nan
        for col in list(synced.keys()):
            if col.startswith("vle_act_"):
                synced[col] = 0.0
    else:
        default_total = float(default_row.get("vle_total_clicks", 0.0) or 0.0)
        click_scale = total_clicks / default_total if default_total > 0 else 0.0
        for col in list(synced.keys()):
            if col.startswith("vle_act_"):
                synced[col] = round(float(default_row.get(col, 0.0) or 0.0) * click_scale, 2)

        safe_days = max(1.0, active_days)
        mean_daily = total_clicks / safe_days
        if "vle_mean_daily_clicks" in synced:
            synced["vle_mean_daily_clicks"] = mean_daily
        if "vle_max_daily_clicks" in synced:
            def_max = float(default_row.get("vle_max_daily_clicks", mean_daily) or mean_daily)
            synced["vle_max_daily_clicks"] = min(total_clicks, max(mean_daily, def_max * click_scale))
        if "vle_std_daily_clicks" in synced:
            def_std = float(default_row.get("vle_std_daily_clicks", 0.0) or 0.0)
            synced["vle_std_daily_clicks"] = (
                0.0 if safe_days <= 1.0 else min(total_clicks, def_std * click_scale)
            )
        if "vle_first_active_day" in synced and "vle_last_active_day" in synced:
            first_day = synced["vle_first_active_day"]
            last_day = synced["vle_last_active_day"]
            if pd.notna(first_day) and pd.notna(last_day) and float(first_day) > float(last_day):
                synced["vle_first_active_day"] = last_day

    submitted = float(synced.get("assess_submitted_count", 0.0) or 0.0)
    missing_due = float(synced.get("assess_missing_due_count", 0.0) or 0.0)
    due_by_cutoff = submitted + missing_due
    if "assess_due_by_cutoff" in synced:
        synced["assess_due_by_cutoff"] = due_by_cutoff
    synced["assess_completion_rate"] = (submitted / due_by_cutoff) if due_by_cutoff > 0 else 1.0

    if submitted <= 0.0:
        for col in ("assess_mean_score", "assess_min_score", "assess_max_score", "assess_mean_delay"):
            if col in synced:
                synced[col] = np.nan
        for col in ("assess_weighted_score_sum", "assess_late_count"):
            if col in synced:
                synced[col] = 0.0
    else:
        mean_score = float(synced.get("assess_mean_score", 0.0) or 0.0)
        if submitted == 1.0:
            if "assess_min_score" in synced:
                synced["assess_min_score"] = mean_score
            if "assess_max_score" in synced:
                synced["assess_max_score"] = mean_score
        else:
            def_mean = float(default_row.get("assess_mean_score", mean_score) or mean_score)
            def_min = float(default_row.get("assess_min_score", mean_score) or mean_score)
            def_max = float(default_row.get("assess_max_score", mean_score) or mean_score)
            delta = mean_score - def_mean
            if "assess_min_score" in synced:
                synced["assess_min_score"] = float(np.clip(def_min + delta, 0.0, mean_score))
            if "assess_max_score" in synced:
                synced["assess_max_score"] = float(np.clip(def_max + delta, mean_score, 100.0))

        if "assess_weighted_score_sum" in synced:
            def_sub = float(default_row.get("assess_submitted_count", 1.0) or 1.0)
            def_wsum = float(default_row.get("assess_weighted_score_sum", 0.0) or 0.0)
            def_mean_safe = float(default_row.get("assess_mean_score", 75.0) or 75.0)
            synced["assess_weighted_score_sum"] = (
                def_wsum * (mean_score / max(def_mean_safe, 1.0)) * (submitted / max(def_sub, 1.0))
            )
        if "assess_late_count" in synced:
            mean_delay = float(synced.get("assess_mean_delay", 0.0) or 0.0)
            synced["assess_late_count"] = submitted if mean_delay > 0 else 0.0

    return synced


def validate_single_student_inputs(
    total_clicks: float,
    recent_14d_clicks: float,
    active_days: float,
    student_id_raw: str,
) -> tuple[list[str], object]:
    """Validate Tab 1 numeric relationships and optional Student ID."""
    errors = []
    if recent_14d_clicks > total_clicks:
        errors.append("Recent 14-Day VLE Clicks cannot exceed Total VLE Clicks.")
    if total_clicks == 0 and active_days > 0:
        errors.append("Active VLE Days must be 0 when Total VLE Clicks is 0.")
    if total_clicks > 0 and active_days == 0:
        errors.append("Active VLE Days must be at least 1 when Total VLE Clicks > 0.")

    student_id_val = pd.NA
    if student_id_raw:
        try:
            student_id_val = int(student_id_raw)
        except ValueError:
            errors.append("Student ID must be a whole number (or leave it blank).")
    return errors, student_id_val


KNOWN_OULAD_MODULES = {"AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"}

def main():
    st.set_page_config(
        page_title="Student Success Predictor",
        page_icon="🎓",
        layout="wide",
    )
    st.title("🎓 Student Success Predictor")
    st.caption(
        "Day-60 early-warning dashboard powered by `student_success_predictor.ipynb` with live auto-retraining via `retrain_helper.py`."
    )

    bundle = load_model_bundle(MODEL_PATH)
    train_df, test_df = load_feature_tables()
    known_modules = (
        set(train_df["code_module"].dropna().astype(str).unique())
        if (train_df is not None and "code_module" in train_df.columns)
        else KNOWN_OULAD_MODULES
    )

    users_db_path = _users_db_path()
    submissions_log_path = _submissions_log_path()

    current_user = render_sidebar_account_box(users_db_path)
    authed = is_authenticated(current_user)
    active_username = current_user.get("username", "Guest")
    if st.session_state.get("_active_username") != active_username:
        for k in ("single_result", "batch_input_df", "batch_feedback", "hist_admin_view_all"):
            st.session_state.pop(k, None)
        st.session_state["_active_username"] = active_username

    default_thresh = float(bundle.get("threshold", 0.35)) if bundle else 0.35
    st.sidebar.header("Risk Threshold")
    threshold = st.sidebar.slider(
        "Decision Threshold",
        min_value=0.10,
        max_value=0.90,
        value=default_thresh,
        step=0.01,
    )
    st.sidebar.markdown(
        f"- **Primary Intervention:** `0.35`\n"
        f"- **Standard Baseline:** `0.50`\n"
        f"- **Active Threshold:** `{threshold:.2f}`"
    )

    retrain_info = get_auto_retrain_status(BASE_DIR, retrain_every_n=RETRAIN_EVERY_N)
    st.sidebar.caption(
        f"Auto-retrain buffer: **{retrain_info['pending_new']}/{retrain_info['retrain_every_n']}** verified rows"
    )

    if bundle is None:
        st.error(
            f"Model artifact not found at `{MODEL_PATH}`. Run `student_success_predictor.ipynb` first to generate it."
        )
        st.stop()

    pipe = bundle["pipeline"]
    selected_cols = bundle["selected_cols"]
    default_row = build_default_row(selected_cols, train_df)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Single Student Predictor",
            "Batch Scoring",
            "Threshold Lab",
            "Auto-Retrain & Artifacts",
            "Prediction History",
        ]
    )

    with tab1:
        st.subheader("Individual Student Risk Assessment")
        c1, c2, c3 = st.columns(3)

        with c1:
            submitted_count = st.number_input(
                "Assessments Submitted",
                min_value=0,
                max_value=20,
                value=int(default_row.get("assess_submitted_count", 2)),
                step=1,
            )
            missing_due = st.number_input(
                "Missing Due Assessments",
                min_value=0,
                max_value=20,
                value=int(default_row.get("assess_missing_due_count", 0)),
                step=1,
            )
            mean_score = st.number_input(
                "Mean Assessment Score (0–100)",
                min_value=0.0,
                max_value=100.0,
                value=float(default_row.get("assess_mean_score", 75.0)),
                step=1.0,
            )
            mean_delay = st.number_input(
                "Mean Submission Delay (days)",
                min_value=-60.0,
                max_value=60.0,
                value=float(default_row.get("assess_mean_delay", 0.0)),
                step=0.5,
            )
            due_total = submitted_count + missing_due
            completion_rate = (submitted_count / due_total) if due_total > 0 else 1.0
            st.metric("Assessment Completion Rate", f"{completion_rate:.0%}")

        with c2:
            total_clicks = st.number_input(
                "Total VLE Clicks (up to Day 60)",
                min_value=0.0,
                max_value=100000.0,
                value=float(default_row.get("vle_total_clicks", 500.0)),
                step=10.0,
            )
            recent_14d_clicks = st.number_input(
                "Recent 14-Day VLE Clicks",
                min_value=0.0,
                max_value=50000.0,
                value=float(default_row.get("vle_recent_14d_clicks", 90.0)),
                step=5.0,
            )
            last_active_day = st.number_input(
                "Last Active VLE Day (<= 60)",
                min_value=-50.0,
                max_value=60.0,
                value=float(default_row.get("vle_last_active_day", 55.0)),
                step=1.0,
            )
            active_days = st.number_input(
                "Active VLE Days",
                min_value=0.0,
                max_value=100.0,
                value=float(default_row.get("vle_active_days", 25.0)),
                step=1.0,
            )

        with c3:
            code_module = (
                st.text_input(
                    "Course Module",
                    value=str(default_row.get("code_module", "FFF")),
                    help="Enter an OULAD module (AAA–GGG) or any custom course code.",
                ).strip()
                or "Unknown"
            )
            if code_module not in known_modules:
                st.warning(
                    f"Module '{code_module}' is outside the trained OULAD modules "
                    f"({', '.join(sorted(known_modules))}); the model will fall back to a generic module baseline."
                )
            highest_edu = st.selectbox(
                "Highest Education",
                options=[
                    "A Level or Equivalent",
                    "Lower Than A Level",
                    "HE Qualification",
                    "Post Graduate Qualification",
                    "No Formal quals",
                    "Unknown",
                ],
                index=0,
            )
            prev_attempts = st.number_input(
                "Previous Attempts",
                min_value=0,
                max_value=10,
                value=int(default_row.get("num_of_prev_attempts", 0)),
                step=1,
            )
            studied_credits = st.number_input(
                "Studied Credits",
                min_value=0,
                max_value=600,
                value=int(default_row.get("studied_credits", 60)),
                step=30,
            )
            verified_label = st.selectbox(
                "Verified Outcome (Optional)",
                options=["Unknown", "Not At Risk (0)", "At Risk (1)"],
                index=0,
                disabled=not authed,
            )
            if not authed:
                st.caption("Log in (Advisor/Instructor/Administrator) to save verified outcomes.")
            student_id_raw = st.text_input(
                "Student ID (Optional)",
                value="",
                key=f"single_student_id_{active_username}",
                help="Optional numeric student ID so verified records do not overwrite other students.",
            ).strip()
            recent_ratio = (
                float(recent_14d_clicks / total_clicks) if total_clicks > 0 else 0.0
            )
            st.metric("Recent 14d Click Ratio", f"{recent_ratio:.2%}")

        if st.button("Run Risk Prediction", type="primary"):
            val_errors, student_id_val = validate_single_student_inputs(
                total_clicks, recent_14d_clicks, active_days, student_id_raw
            )
            if val_errors:
                for err in val_errors:
                    st.error(err)
            else:
                row_input = dict(default_row)
                updates = {
                    "assess_submitted_count": float(submitted_count),
                    "assess_completion_rate": completion_rate,
                    "assess_mean_score": mean_score,
                    "assess_missing_due_count": float(missing_due),
                    "assess_mean_delay": mean_delay,
                    "vle_total_clicks": total_clicks,
                    "vle_recent_14d_clicks": recent_14d_clicks,
                    "vle_last_active_day": last_active_day,
                    "vle_active_days": active_days,
                    "vle_recent_ratio": recent_ratio,
                    "code_module": code_module,
                    "highest_education": highest_edu,
                    "num_of_prev_attempts": prev_attempts,
                    "studied_credits": studied_credits,
                }
                for k, v in updates.items():
                    if k in row_input:
                        row_input[k] = v
                row_input = sync_single_student_features(row_input, default_row)

                scored_one = score_df(
                    pd.DataFrame([row_input]), pipe, selected_cols, default_row, threshold
                )
                prob = float(scored_one["at_risk_probability"].iloc[0])

                log_row = scored_one.copy()
                if not pd.isna(student_id_val):
                    log_row["id_student"] = student_id_val
                log_predictions(log_row, threshold, submitted_by=active_username)

                single_feedback = None
                should_rerun = False
                if verified_label != "Unknown":
                    if not authed:
                        single_feedback = (
                            "warning",
                            "Guest mode cannot record verified outcomes or trigger auto-retraining. Log in first.",
                        )
                    else:
                        ver_df = pd.DataFrame([row_input])
                        ver_df["id_student"] = pd.array([student_id_val], dtype="Int64")
                        ver_df["is_at_risk"] = 1 if verified_label.endswith("(1)") else 0
                        with st.spinner("Saving verified outcome and updating model if needed..."):
                            res = record_verified_and_auto_retrain(
                                BASE_DIR, ver_df, retrain_every_n=RETRAIN_EVERY_N
                            )
                        if res.get("skipped_test_rows", 0) > 0:
                            single_feedback = (
                                "warning",
                                "This Student ID belongs to the held-out test set and was skipped from retraining to prevent data leakage.",
                            )
                        elif res.get("retrained"):
                            st.cache_resource.clear()
                            single_feedback = (
                                "info",
                                f"Model auto-updated using {res['total_verified']} verified outcomes!",
                            )
                            should_rerun = True
                        elif res.get("added", 0) > 0:
                            single_feedback = (
                                "caption",
                                f"Verified outcome saved ({res['pending_new']}/{res['retrain_every_n']} toward next auto-update).",
                            )
                            should_rerun = True
                        else:
                            single_feedback = (
                                "caption",
                                "Updated existing verified outcome for this Student ID.",
                            )

                st.session_state["single_result"] = {
                    "row_input": row_input,
                    "prob": prob,
                    "feedback": single_feedback,
                }
                if should_rerun:
                    st.rerun()

        single_res = st.session_state.get("single_result")
        if single_res is not None:
            s_fb = single_res.get("feedback")
            if s_fb:
                getattr(st, s_fb[0])(s_fb[1])

            row_input = single_res["row_input"]
            prob = float(
                score_df(pd.DataFrame([row_input]), pipe, selected_cols, default_row, threshold)[
                    "at_risk_probability"
                ].iloc[0]
            )
            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("At-Risk Probability", f"{prob:.2%}")
            m2.metric(
                f"Active ({threshold:.2f})",
                "At Risk" if prob >= threshold else "Not At Risk",
            )
            m3.metric("Primary (0.35)", "At Risk" if prob >= 0.35 else "Not At Risk")
            m4.metric("Baseline (0.50)", "At Risk" if prob >= 0.50 else "Not At Risk")

            if prob >= threshold:
                st.warning(f"Flagged **At Risk** (`{prob:.2%}` >= `{threshold:.2f}`).")
            else:
                st.success(f"Classified **Not At Risk** (`{prob:.2%}` < `{threshold:.2f}`).")

            st.markdown("#### Indicator Impact vs. Missing Baseline")
            st.dataframe(
                compute_feature_shifts(row_input, pipe, selected_cols, prob),
                width="stretch",
                hide_index=True,
            )

    with tab2:
        st.subheader("Batch Student Risk Scoring")
        uploaded = st.file_uploader(
            "Upload CSV or Parquet file",
            type=["csv", "parquet"],
            key=f"batch_uploader_{active_username}",
        )

        if uploaded is not None:
            if not authed:
                st.warning(
                    "Guest mode cannot score uploaded files or record verified outcomes. Log in using the sidebar."
                )
            if st.button("Score Uploaded File", type="primary", disabled=not authed):
                uploaded.seek(0)
                raw_df = (
                    pd.read_parquet(uploaded)
                    if uploaded.name.endswith(".parquet")
                    else pd.read_csv(uploaded)
                )
                scored_now = score_df(raw_df, pipe, selected_cols, default_row, threshold)
                log_predictions(scored_now, threshold, submitted_by=active_username)

                feedback = []
                should_rerun = False
                if "is_at_risk" in raw_df.columns or "final_result" in raw_df.columns:
                    with st.spinner("Recording verified outcomes and updating model if needed..."):
                        res = record_verified_and_auto_retrain(
                            BASE_DIR, raw_df, retrain_every_n=RETRAIN_EVERY_N
                        )
                    if res.get("skipped_test_rows", 0) > 0:
                        feedback.append(
                            (
                                "warning",
                                f"Skipped {res['skipped_test_rows']} held-out test-set row(s) from retraining to prevent data leakage.",
                            )
                        )
                    if res.get("retrained"):
                        st.cache_resource.clear()
                        feedback.append(
                            (
                                "success",
                                f"Auto-retrained model with {res['added']} new verified rows (total verified: {res['total_verified']}).",
                            )
                        )
                        should_rerun = True
                    elif res.get("added", 0) > 0:
                        feedback.append(
                            (
                                "info",
                                f"Added {res['added']} verified rows ({res['pending_new']}/{res['retrain_every_n']} until next auto-update).",
                            )
                        )
                        should_rerun = True
                    elif res.get("skipped_test_rows", 0) == 0:
                        feedback.append(
                            (
                                "info",
                                "Verified rows matched existing Student IDs; no new rows added to buffer.",
                            )
                        )

                st.session_state["batch_input_df"] = raw_df
                st.session_state["batch_feedback"] = feedback
                if should_rerun:
                    st.rerun()
        elif test_df is not None:
            n_rows = st.slider(
                "Test Set Sample Size", min_value=20, max_value=500, value=100, step=20
            )
            if st.button("Score Test Sample"):
                sample_df = (
                    test_df.drop(columns=["is_at_risk", "final_result"], errors="ignore")
                    .sample(n=min(n_rows, len(test_df)), random_state=42)
                    .reset_index(drop=True)
                )
                scored_now = score_df(
                    sample_df, pipe, selected_cols, default_row, threshold
                )
                log_predictions(scored_now, threshold, submitted_by=active_username)

                st.session_state["batch_input_df"] = sample_df
                st.session_state["batch_feedback"] = None

        batch_df = st.session_state.get("batch_input_df")
        if batch_df is not None:
            for lvl, msg in st.session_state.get("batch_feedback") or []:
                getattr(st, lvl)(msg)

            scored_batch = score_df(
                batch_df, pipe, selected_cols, default_row, threshold
            )

            flagged = int(scored_batch["predicted_at_risk"].sum())
            st.write(
                f"Scored **{len(scored_batch)}** students | Flagged At Risk @ `{threshold:.2f}`: "
                f"**{flagged}** ({flagged / max(len(scored_batch), 1):.1%})"
            )

            hist_counts, hist_edges = np.histogram(
                scored_batch["at_risk_probability"], bins=10, range=(0.0, 1.0)
            )
            hist_df = pd.DataFrame(
                {
                    "Probability Range": [
                        f"{hist_edges[i]:.1f}–{hist_edges[i+1]:.1f}" for i in range(10)
                    ],
                    "Students": hist_counts,
                }
            ).set_index("Probability Range")
            st.bar_chart(hist_df)

            show_cols = [
                c
                for c in [
                    "id_student",
                    "code_module",
                    "code_presentation",
                    "assess_completion_rate",
                    "assess_mean_score",
                    "assess_missing_due_count",
                    "vle_recent_14d_clicks",
                    "at_risk_probability",
                    "risk_status",
                ]
                if c in scored_batch.columns
            ]
            st.dataframe(scored_batch[show_cols], width="stretch")

            if authed:
                st.download_button(
                    "Download Scored CSV",
                    data=scored_batch.to_csv(index=False).encode("utf-8"),
                    file_name=f"scored_students_day60_{threshold:.2f}.csv",
                    mime="text/csv",
                )
            else:
                st.info("Log in (Advisor, Instructor, or Administrator) to download scored CSV files.")

    with tab3:
        st.subheader("Threshold Comparison on Held-Out Test Set")
        if test_df is not None and (
            "is_at_risk" in test_df.columns or "final_result" in test_df.columns
        ):
            t_df = test_df.copy()
            if "is_at_risk" not in t_df.columns:
                t_df["is_at_risk"] = t_df["final_result"].isin(["Withdrawn", "Fail"]).astype(int)
            scored_t = score_df(t_df, pipe, selected_cols, default_row, threshold)
            y_t = t_df["is_at_risk"].to_numpy()
            p_t = scored_t["at_risk_probability"].to_numpy()

            table_rows = [
                {"Mode": "Primary Intervention", **compute_threshold_metrics(y_t, p_t, 0.35)},
                {"Mode": "Standard Baseline", **compute_threshold_metrics(y_t, p_t, 0.50)},
            ]
            if round(threshold, 2) not in (0.35, 0.50):
                table_rows.append(
                    {
                        "Mode": "Active Slider",
                        **compute_threshold_metrics(y_t, p_t, threshold),
                    }
                )
            st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)
        else:
            st.info(
                "Run `student_success_predictor.ipynb` to generate `data/processed/test_features_day_60.parquet`."
            )

    with tab4:
        st.subheader("Live Auto-Retrain Status & Notebook Artifacts")
        cur_status = get_auto_retrain_status(BASE_DIR, retrain_every_n=RETRAIN_EVERY_N)
        st.write("- **Main Training Notebook:** `student_success_predictor.ipynb`")
        st.write("- **Live Auto-Retrain Helper:** `retrain_helper.py`")
        st.write(
            f"- **Saved Bundle:** `{MODEL_PATH}` ({'Found' if MODEL_PATH.exists() else 'Missing'})"
        )
        st.write(
            f"- **Verified Outcomes Buffer:** `{VERIFIED_OUTCOMES_PATH}` ({cur_status['total_verified']} total rows | {cur_status['pending_new']}/{cur_status['retrain_every_n']} pending)"
        )
        if authed:
            user_hist_count = len(
                load_prediction_history(submissions_log_path, active_username, include_all=False)
            )
            st.write(
                f"- **Your Saved Predictions:** `{user_hist_count}` row(s) saved under `{active_username}`"
            )

        if not authed:
            st.info("Log in (Advisor, Instructor, or Administrator) to reset the verified buffer or restore the base model.")
        if st.button("Reset Verified Buffer", disabled=not authed):
            with st.spinner("Resetting buffer and restoring base Day-60 model..."):
                res = reset_auto_retrain_buffer(BASE_DIR)
            st.cache_resource.clear()
            st.cache_data.clear()
            if res.get("restored_model"):
                st.success(
                    "Cleared verified buffer and restored base Day-60 model without running the notebook."
                )
            else:
                st.success("Cleared verified buffer.")
            st.rerun()

    with tab5:
        st.subheader("Saved Prediction History")
        if not authed:
            st.info(
                "Please log in using the sidebar to view your saved prediction history. "
                "Guest users cannot access private user history."
            )
        else:
            view_all = False
            if is_admin(current_user):
                view_all = st.checkbox(
                    "View all users' predictions (Administrator)",
                    value=False,
                    key="hist_admin_view_all",
                )

            hist_df = load_prediction_history(
                submissions_log_path, active_username, include_all=view_all
            )
            if hist_df.empty:
                st.info("No saved predictions found for your account yet.")
            else:
                total_saved = len(hist_df)
                at_risk_saved = (
                    int(hist_df["predicted_at_risk"].fillna(0).astype(int).sum())
                    if "predicted_at_risk" in hist_df.columns
                    else 0
                )
                latest_ts = (
                    str(hist_df["logged_at"].iloc[0])[:19].replace("T", " ")
                    if "logged_at" in hist_df.columns
                    else "N/A"
                )
                h1, h2, h3 = st.columns(3)
                h1.metric("Saved Predictions", total_saved)
                h2.metric("Flagged At Risk", at_risk_saved)
                h3.metric("Latest Prediction (UTC)", latest_ts)

                preferred_cols = [
                    "submitted_by" if view_all else None,
                    "logged_at",
                    "id_student",
                    "code_module",
                    "code_presentation",
                    "assess_completion_rate",
                    "assess_mean_score",
                    "assess_missing_due_count",
                    "vle_total_clicks",
                    "vle_recent_14d_clicks",
                    "at_risk_probability",
                    "threshold",
                    "risk_status",
                ]
                display_cols = [
                    c for c in preferred_cols if c is not None and c in hist_df.columns
                ]
                if not display_cols:
                    display_cols = list(hist_df.columns)

                st.dataframe(hist_df[display_cols], width="stretch", hide_index=True)
                file_owner = "all_users" if view_all else active_username
                st.download_button(
                    "Download Prediction History CSV",
                    data=hist_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"prediction_history_{file_owner}.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()