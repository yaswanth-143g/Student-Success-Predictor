import os
from pathlib import Path
import shutil
import tempfile
import joblib
import pandas as pd
from sklearn.base import clone


def _atomic_write(target_path: Path, write_fn):
    """Write via a temporary file in the same directory and atomically replace target_path."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent), prefix=f".{target_path.name}.", suffix=".tmp"
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        write_fn(tmp_path)
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _atomic_dump_joblib(obj, target_path: Path):
    _atomic_write(target_path, lambda p: joblib.dump(obj, p))


def _atomic_write_parquet(df: pd.DataFrame, target_path: Path):
    _atomic_write(target_path, lambda p: df.to_parquet(p, index=False))


def _filter_out_test_students(df: pd.DataFrame, test_path: Path) -> tuple[pd.DataFrame, int]:
    """Exclude rows whose id_student belongs to the held-out test set to prevent leakage."""
    if not test_path.exists() or "id_student" not in df.columns:
        return df, 0
    test_ids = set(
        pd.to_numeric(
            pd.read_parquet(test_path, columns=["id_student"])["id_student"],
            errors="coerce",
        )
        .dropna()
        .astype(int)
    )
    if not test_ids:
        return df, 0
    numeric_ids = pd.to_numeric(df["id_student"], errors="coerce")
    is_test_row = numeric_ids.notna() & numeric_ids.astype("Int64").isin(test_ids)
    skipped = int(is_test_row.sum())
    if skipped == 0:
        return df, 0
    return df.loc[~is_test_row].copy(), skipped


def _dedup_by_student_keys(df: pd.DataFrame) -> pd.DataFrame:
    """
    Deduplicate rows on (code_module, code_presentation, id_student) only when all
    three keys are non-null, so records without a real id_student are never collapsed.
    """
    dedup_keys = ["code_module", "code_presentation", "id_student"]
    if not all(k in df.columns for k in dedup_keys):
        return df.reset_index(drop=True)

    has_full_key = df[dedup_keys].notna().all(axis=1)
    if "id_student" in df.columns:
        valid_id = pd.to_numeric(df["id_student"], errors="coerce")
        has_full_key = has_full_key & valid_id.notna()

    keyed_rows = df.loc[has_full_key].drop_duplicates(subset=dedup_keys, keep="last")
    unkeyed_rows = df.loc[~has_full_key]
    return pd.concat([keyed_rows, unkeyed_rows], ignore_index=True)


def get_auto_retrain_status(base_dir: Path, retrain_every_n: int = 10) -> dict:
    verified_path = base_dir / "data" / "verified_outcomes.parquet"
    state_path = base_dir / "data" / "auto_retrain_state.joblib"

    total_verified = (
        len(pd.read_parquet(verified_path)) if verified_path.exists() else 0
    )
    last_trained_total = 0
    if state_path.exists():
        last_trained_total = int(
            joblib.load(state_path).get("last_trained_total", 0)
        )

    pending_new = max(0, total_verified - last_trained_total)
    return {
        "total_verified": total_verified,
        "last_trained_total": last_trained_total,
        "pending_new": pending_new,
        "retrain_every_n": int(retrain_every_n),
    }


def record_verified_and_auto_retrain(
    base_dir: Path,
    new_records_df: pd.DataFrame,
    retrain_every_n: int = 10,
) -> dict:
    """
    Appends verified student outcomes (must include 'is_at_risk' or 'final_result')
    to data/verified_outcomes.parquet and automatically refits the model bundle
    produced by student_success_predictor.ipynb once `retrain_every_n` new
    verified rows accumulate.
    """
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    verified_path = data_dir / "verified_outcomes.parquet"
    state_path = data_dir / "auto_retrain_state.joblib"
    train_path = data_dir / "processed" / "train_features_day_60.parquet"
    test_path = data_dir / "processed" / "test_features_day_60.parquet"
    model_path = base_dir / "models" / "student_success_hgb_day60.joblib"
    base_model_path = base_dir / "models" / "student_success_hgb_day60_base.joblib"

    if not model_path.exists() or not train_path.exists():
        return {
            "added": 0,
            "skipped_test_rows": 0,
            "total_verified": 0,
            "pending_new": 0,
            "retrain_every_n": int(retrain_every_n),
            "retrained": False,
            "reason": "Run student_success_predictor.ipynb first to create base parquet and model artifacts.",
        }

    df = new_records_df.copy()
    if "is_at_risk" not in df.columns:
        if "final_result" in df.columns:
            df["is_at_risk"] = (
                df["final_result"].isin(["Withdrawn", "Fail"]).astype(int)
            )
        else:
            return {
                "added": 0,
                "skipped_test_rows": 0,
                "total_verified": 0,
                "pending_new": 0,
                "retrain_every_n": int(retrain_every_n),
                "retrained": False,
                "reason": "No ground-truth target ('is_at_risk' or 'final_result') provided.",
            }

    df = df.dropna(subset=["is_at_risk"]).copy()
    df["is_at_risk"] = df["is_at_risk"].astype(int)
    if "id_student" in df.columns:
        df["id_student"] = pd.to_numeric(df["id_student"], errors="coerce").astype("Int64")

    df, skipped_test_rows = _filter_out_test_students(df, test_path)
    if len(df) == 0:
        status = get_auto_retrain_status(base_dir, retrain_every_n)
        return {
            **status,
            "added": 0,
            "skipped_test_rows": skipped_test_rows,
            "retrained": False,
        }

    if not base_model_path.exists() and not verified_path.exists():
        _atomic_write(base_model_path, lambda p: shutil.copy2(model_path, p))

    if verified_path.exists():
        existing_ver = pd.read_parquet(verified_path)
        if "id_student" in existing_ver.columns:
            existing_ver["id_student"] = pd.to_numeric(
                existing_ver["id_student"], errors="coerce"
            ).astype("Int64")
        prev_total = len(existing_ver)
        all_ver = pd.concat([existing_ver, df], ignore_index=True)
    else:
        prev_total = 0
        all_ver = df

    if "id_student" in all_ver.columns:
        all_ver["id_student"] = pd.to_numeric(
            all_ver["id_student"], errors="coerce"
        ).astype("Int64")
    all_ver = _dedup_by_student_keys(all_ver)
    _atomic_write_parquet(all_ver, verified_path)
    total_verified = len(all_ver)
    added_count = max(0, total_verified - prev_total)

    last_trained_total = 0
    if state_path.exists():
        last_trained_total = int(
            joblib.load(state_path).get("last_trained_total", 0)
        )

    pending_new = max(0, total_verified - last_trained_total)
    retrained = False

    if pending_new >= max(1, int(retrain_every_n)):
        bundle = joblib.load(model_path)
        selected_cols = bundle["selected_cols"]
        base_pipe = bundle["pipeline"]

        base_train_df = pd.read_parquet(train_path)
        if "is_at_risk" not in base_train_df.columns:
            base_train_df["is_at_risk"] = (
                base_train_df["final_result"].isin(["Withdrawn", "Fail"]).astype(int)
            )
        if "id_student" in base_train_df.columns:
            base_train_df["id_student"] = pd.to_numeric(
                base_train_df["id_student"], errors="coerce"
            ).astype("Int64")

        combined_train = pd.concat([base_train_df, all_ver], ignore_index=True)
        combined_train = _dedup_by_student_keys(combined_train)

        X_train_updated = combined_train.reindex(columns=selected_cols)
        y_train_updated = combined_train["is_at_risk"].astype(int).to_numpy()

        updated_pipe = clone(base_pipe)
        updated_pipe.fit(X_train_updated, y_train_updated)

        bundle["pipeline"] = updated_pipe
        bundle["verified_records_used"] = total_verified
        _atomic_dump_joblib(bundle, model_path)

        _atomic_dump_joblib(
            {"last_trained_total": total_verified, "pending_new": 0}, state_path
        )
        retrained = True
    else:
        _atomic_dump_joblib(
            {"last_trained_total": last_trained_total, "pending_new": pending_new},
            state_path,
        )

    return {
        "added": added_count,
        "skipped_test_rows": skipped_test_rows,
        "total_verified": total_verified,
        "pending_new": 0 if retrained else pending_new,
        "retrain_every_n": int(retrain_every_n),
        "retrained": retrained,
    }


def reset_auto_retrain_buffer(base_dir: Path) -> dict:
    """
    Clears the verified-outcomes buffer and state file, then restores
    models/student_success_hgb_day60.joblib back to the base Day-60
    model instantaneously from student_success_hgb_day60_base.joblib if present,
    or by refitting on train_features_day_60.parquet.
    """
    for rel in ("data/verified_outcomes.parquet", "data/auto_retrain_state.joblib"):
        p = base_dir / rel
        if p.exists():
            p.unlink()

    train_path = base_dir / "data" / "processed" / "train_features_day_60.parquet"
    model_path = base_dir / "models" / "student_success_hgb_day60.joblib"
    base_model_path = base_dir / "models" / "student_success_hgb_day60_base.joblib"
    restored = False

    if base_model_path.exists():
        _atomic_write(model_path, lambda p: shutil.copy2(base_model_path, p))
        restored = True
    elif model_path.exists() and train_path.exists():
        bundle = joblib.load(model_path)
        selected_cols = bundle["selected_cols"]
        base_pipe = bundle["pipeline"]
        threshold = float(bundle.get("threshold", 0.35))

        base_train_df = pd.read_parquet(train_path)
        if "is_at_risk" not in base_train_df.columns and "final_result" in base_train_df.columns:
            base_train_df["is_at_risk"] = (
                base_train_df["final_result"].isin(["Withdrawn", "Fail"]).astype(int)
            )

        X_base = base_train_df.reindex(columns=selected_cols)
        y_base = base_train_df["is_at_risk"].astype(int).to_numpy()

        restored_pipe = clone(base_pipe)
        restored_pipe.fit(X_base, y_base)

        restored_bundle = {
            "pipeline": restored_pipe,
            "selected_cols": selected_cols,
            "threshold": threshold,
            "verified_records_used": 0,
        }
        _atomic_dump_joblib(restored_bundle, base_model_path)
        _atomic_dump_joblib(restored_bundle, model_path)
        restored = True

    return {"restored_model": restored}