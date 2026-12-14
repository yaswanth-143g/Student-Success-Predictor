import hashlib
from pathlib import Path
import sqlite3

import auth


def test_register_and_verify_advisor(tmp_path: Path):
    db_path = tmp_path / "users.db"
    ok, msg = auth.register_account(db_path, "alice_adv", "strongpass123", role="Advisor")
    assert ok is True, msg

    ok_login, user = auth.verify_login(db_path, "alice_adv", "strongpass123")
    assert ok_login is True
    assert user == {"username": "alice_adv", "role": "Advisor"}

    ok_bad, user_bad = auth.verify_login(db_path, "alice_adv", "wrongpass")
    assert ok_bad is False
    assert user_bad is None


def test_register_validation_and_duplicates(tmp_path: Path):
    db_path = tmp_path / "users.db"
    assert auth.register_account(db_path, "ab", "strongpass123")[0] is False
    assert auth.register_account(db_path, "Guest", "strongpass123")[0] is False
    assert auth.register_account(db_path, "guest", "strongpass123")[0] is False
    assert auth.register_account(db_path, "validuser", "short")[0] is False
    assert auth.register_account(db_path, "validuser", "strongpass123", role="Superuser")[0] is False

    ok1, _ = auth.register_account(db_path, "validuser", "strongpass123")
    ok2, msg2 = auth.register_account(db_path, "validuser", "anotherpass123")
    assert ok1 is True
    assert ok2 is False and "already exists" in msg2.lower()


def test_admin_registration_requires_invite_code(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "users.db"
    monkeypatch.delenv("SSP_ADMIN_INVITE_CODE", raising=False)
    ok_no_env, _ = auth.register_account(db_path, "admin1", "strongpass123", role="Administrator")
    assert ok_no_env is False

    monkeypatch.setenv("SSP_ADMIN_INVITE_CODE", "secret-invite-99")
    ok_wrong, _ = auth.register_account(
        db_path, "admin1", "strongpass123", role="Administrator", admin_invite_code="wrong"
    )
    assert ok_wrong is False

    ok_right, _ = auth.register_account(
        db_path,
        "admin1",
        "strongpass123",
        role="Administrator",
        admin_invite_code="secret-invite-99",
    )
    assert ok_right is True


def test_pbkdf2_600k_and_legacy_100k_hash_compat(tmp_path: Path):
    db_path = tmp_path / "users.db"
    auth.init_users_db(db_path)

    salt_hex, stored_hash = auth._hash_password("mypassword")
    assert stored_hash.startswith("600000$")

    # Insert legacy 100k hash without prefix and verify backwards compatibility
    legacy_salt = b"0123456789abcdef"
    legacy_hash = hashlib.pbkdf2_hmac("sha256", b"legacy_pw", legacy_salt, 100_000).hex()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO users (username, role, salt_hex, hash_hex) VALUES (?, ?, ?, ?)",
            ("legacy_user", "Advisor", legacy_salt.hex(), legacy_hash),
        )
        conn.commit()

    ok, info = auth.verify_login(db_path, "legacy_user", "legacy_pw")
    assert ok is True and info == {"username": "legacy_user", "role": "Advisor"}
