from pathlib import Path
import shutil
import pandas as pd
import pytest

import retrain_helper as rh

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_SRC = PROJECT_ROOT / "models" / "student_success_hgb_day60.joblib"
TRAIN_SRC = PROJECT_ROOT / "data" / "processed" / "train_features_day_60.parquet"
TEST_SRC = PROJECT_ROOT / "data" / "processed" / "test_features_day_60.parquet"


def _setup_temp_workspace(tmp_path: Path) -> Path:
    (tmp_path / "data" / "processed").mkdir(parents=True)
    (tmp_path / "models").mkdir(parents=True)
    shutil.copy2(MODEL_SRC, tmp_path / "models" / "student_success_hgb_day60.joblib")
    shutil.copy2(TRAIN_SRC, tmp_path / "data" / "processed" / "train_features_day_60.parquet")
    shutil.copy2(TEST_SRC, tmp_path / "data" / "processed" / "test_features_day_60.parquet")
    return tmp_path


@pytest.mark.skipif(
    not (MODEL_SRC.exists() and TRAIN_SRC.exists() and TEST_SRC.exists()),
    reason="Base model and processed parquet files are required.",
)
def test_dedup_test_filter_retrain_and_reset(tmp_path: Path):
    base = _setup_temp_workspace(tmp_path)
    test_df = pd.read_parquet(TEST_SRC, columns=["id_student"])
    test_id = int(test_df["id_student"].iloc[0])

    # Blank id_student rows on same module/presentation should stay distinct
    r_blank_1 = pd.DataFrame(
        [{"code_module": "FFF", "code_presentation": "2014J", "id_student": pd.NA, "is_at_risk": 0}]
    )
    r_blank_2 = pd.DataFrame(
        [{"code_module": "FFF", "code_presentation": "2014J", "id_student": pd.NA, "is_at_risk": 1}]
    )
    res1 = rh.record_verified_and_auto_retrain(base, r_blank_1, retrain_every_n=5)
    res2 = rh.record_verified_and_auto_retrain(base, r_blank_2, retrain_every_n=5)
    assert res1["total_verified"] == 1
    assert res2["total_verified"] == 2

    # Keyed duplicates should collapse to one row; held-out test ID must be skipped
    mixed = pd.DataFrame(
        [
            {"code_module": "FFF", "code_presentation": "2014J", "id_student": test_id, "is_at_risk": 1},
            {"code_module": "FFF", "code_presentation": "2014J", "id_student": 88888001, "is_at_risk": 0},
            {"code_module": "FFF", "code_presentation": "2014J", "id_student": 88888001, "is_at_risk": 1},
        ]
    )
    res3 = rh.record_verified_and_auto_retrain(base, mixed, retrain_every_n=5)
    assert res3["skipped_test_rows"] == 1
    assert res3["total_verified"] == 3
    assert res3["retrained"] is False

    # Base backup should exist and reset should restore cleanly
    assert (base / "models" / "student_success_hgb_day60_base.joblib").exists()
    reset_res = rh.reset_auto_retrain_buffer(base)
    assert reset_res["restored_model"] is True
    assert not (base / "data" / "verified_outcomes.parquet").exists()
    assert not (base / "data" / "auto_retrain_state.joblib").exists()
