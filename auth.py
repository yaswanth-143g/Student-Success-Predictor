import hashlib
import hmac
import os
from pathlib import Path
import sqlite3
import streamlit as st

PBKDF2_ITERATIONS = 600_000
SELF_REG_ROLES = ("Advisor", "Instructor")
ALL_ROLES = ("Advisor", "Instructor", "Administrator")


def init_users_db(db_path: Path):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                role TEXT NOT NULL DEFAULT 'Advisor',
                salt_hex TEXT NOT NULL,
                hash_hex TEXT NOT NULL
            )
            """
        )
        conn.commit()


def _hash_password(
    password: str,
    salt_hex: str | None = None,
    iterations: int = PBKDF2_ITERATIONS,
) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return salt.hex(), f"{iterations}${digest.hex()}"


def _verify_password_hash(password: str, salt_hex: str, stored_hash: str) -> bool:
    if "$" in stored_hash:
        iter_str, _ = stored_hash.split("$", 1)
        iterations = int(iter_str)
        _, candidate = _hash_password(password, salt_hex=salt_hex, iterations=iterations)
        return hmac.compare_digest(candidate, stored_hash)

    # Backwards-compatible check for legacy 100k-iteration hashes without an iteration prefix.
    salt = bytes.fromhex(salt_hex)
    legacy_digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 100_000).hex()
    return hmac.compare_digest(legacy_digest, stored_hash)


def register_account(
    db_path: Path,
    username: str,
    password: str,
    role: str = "Advisor",
    admin_invite_code: str = "",
) -> tuple[bool, str]:
    init_users_db(db_path)
    clean_user = username.strip()
    if len(clean_user) < 3:
        return False, "Username must be at least 3 characters."
    if clean_user.lower() == "guest":
        return False, "Username 'Guest' is reserved."
    if len(password) < 6:
        return False, "Password must be at least 6 characters."
    if role not in ALL_ROLES:
        return False, "Invalid role selected."

    if role == "Administrator":
        expected_code = os.environ.get("SSP_ADMIN_INVITE_CODE", "").strip()
        provided_code = admin_invite_code.strip()
        if not expected_code or not hmac.compare_digest(provided_code, expected_code):
            return (
                False,
                "Administrator registration requires a valid admin invite code (configure SSP_ADMIN_INVITE_CODE).",
            )

    salt_hex, hash_hex = _hash_password(password)
    try:
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "INSERT INTO users (username, role, salt_hex, hash_hex) VALUES (?, ?, ?, ?)",
                (clean_user, role, salt_hex, hash_hex),
            )
            conn.commit()
        return True, f"Account '{clean_user}' ({role}) created. You can log in now."
    except sqlite3.IntegrityError:
        return False, "Username already exists."


def verify_login(db_path: Path, username: str, password: str) -> tuple[bool, dict | None]:
    init_users_db(db_path)
    clean_user = username.strip()
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            "SELECT username, role, salt_hex, hash_hex FROM users WHERE username = ?",
            (clean_user,),
        )
        row = cur.fetchone()

    if row is None:
        return False, None

    db_user, db_role, salt_hex, expected_hash = row
    if _verify_password_hash(password, salt_hex=salt_hex, stored_hash=expected_hash):
        return True, {"username": db_user, "role": db_role}
    return False, None


def get_current_user() -> dict:
    return st.session_state.get("session_user", {"username": "Guest", "role": "Demo Access"})


def is_authenticated(user: dict | None = None) -> bool:
    u = user or get_current_user()
    return str(u.get("username", "")).lower() != "guest" and u.get("role") in ALL_ROLES


def is_admin(user: dict | None = None) -> bool:
    u = user or get_current_user()
    return is_authenticated(u) and u.get("role") == "Administrator"


def _clear_user_session_artifacts():
    for key in ("single_result", "batch_input_df", "batch_feedback", "hist_admin_view_all"):
        st.session_state.pop(key, None)


def render_sidebar_account_box(db_path: Path) -> dict:
    init_users_db(db_path)
    if "session_user" not in st.session_state:
        st.session_state.session_user = {"username": "Guest", "role": "Demo Access"}

    st.sidebar.divider()
    st.sidebar.subheader("Account / Portal")
    user = st.session_state.session_user
    st.sidebar.caption(f"Current mode: **{user['username']}** ({user['role']})")

    if is_authenticated(user):
        if st.sidebar.button("Logout (Switch to Guest Mode)"):
            _clear_user_session_artifacts()
            st.session_state.session_user = {"username": "Guest", "role": "Demo Access"}
            st.rerun()

    with st.sidebar.expander("Login / Register", expanded=not is_authenticated(user)):
        t_login, t_reg = st.tabs(["Login", "Register"])

        with t_login:
            with st.form("sidebar_login_form"):
                u_in = st.text_input("Username", key="sb_login_user")
                p_in = st.text_input("Password", type="password", key="sb_login_pass")
                do_login = st.form_submit_button("Login", type="primary")
                if do_login:
                    ok, info = verify_login(db_path, u_in, p_in)
                    if ok and info is not None:
                        _clear_user_session_artifacts()
                        st.session_state.session_user = info
                        st.rerun()
                    else:
                        st.error("Invalid credentials.")

        with t_reg:
            with st.form("sidebar_reg_form"):
                ru_in = st.text_input("New Username", key="sb_reg_user")
                rr_in = st.selectbox("Role", list(ALL_ROLES), key="sb_reg_role")
                admin_code_in = st.text_input(
                    "Admin Invite Code (only for Administrator)",
                    type="password",
                    key="sb_reg_admin_code",
                )
                rp_in = st.text_input("Password (6+ chars)", type="password", key="sb_reg_pass")
                rp2_in = st.text_input("Confirm Password", type="password", key="sb_reg_pass2")
                do_reg = st.form_submit_button("Register")
                if do_reg:
                    if rp_in != rp2_in:
                        st.error("Passwords do not match.")
                    else:
                        ok, msg = register_account(
                            db_path,
                            ru_in,
                            rp_in,
                            role=rr_in,
                            admin_invite_code=admin_code_in,
                        )
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)

    return st.session_state.session_user