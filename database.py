# -*- coding: utf-8 -*-
"""
Database management module for the Face Recognition Attendance Web Application.
Uses SQLite (attendance.db) with automatic import from and synchronization to attendance.csv,
plus secure PBKDF2-HMAC-SHA256 admin credential storage.
"""

import csv
import hashlib
import os
import secrets
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
IS_CLOUD = bool(os.environ.get("VERCEL") or os.environ.get("CLOUD_ENV")) or not os.access(
    BASE_DIR, os.W_OK
)
DATA_DIR = Path("/tmp/face_attendance_data") if IS_CLOUD else BASE_DIR
DATA_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA_DIR / "attendance.db"
CSV_PATH = DATA_DIR / "attendance.csv"
SEED_CSV_PATH = BASE_DIR / "attendance.csv"


def get_connection() -> sqlite3.Connection:
    """Create and return a SQLite connection with row factory enabled."""
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _hash_password(password: str, salt: Optional[str] = None) -> Tuple[str, str]:
    """Hash a password with PBKDF2-HMAC-SHA256."""
    if salt is None:
        salt = secrets.token_hex(16)
    pwd_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        120_000,
    ).hex()
    return pwd_hash, salt


def init_db() -> None:
    """Initialize SQLite tables, default admin account, and import existing CSV records."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if IS_CLOUD and not CSV_PATH.exists() and SEED_CSV_PATH.exists():
        try:
            shutil.copy2(SEED_CSV_PATH, CSV_PATH)
        except Exception:
            pass

    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                confidence REAL,
                source TEXT DEFAULT 'camera',
                UNIQUE(name, date)
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS admins (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        # Ensure at least one admin exists. No hard-coded password:
        # use ATTENDANCE_ADMIN_USER / ATTENDANCE_ADMIN_PASSWORD if set,
        # otherwise generate a random password and print it once to the console.
        cursor.execute("SELECT COUNT(*) AS cnt FROM admins")
        if cursor.fetchone()["cnt"] == 0:
            admin_user = os.environ.get("ATTENDANCE_ADMIN_USER", "admin").strip() or "admin"
            admin_pass = os.environ.get("ATTENDANCE_ADMIN_PASSWORD", "")
            generated = not admin_pass
            if generated:
                admin_pass = secrets.token_urlsafe(12)
            pwd_hash, salt = _hash_password(admin_pass)
            cursor.execute(
                """
                INSERT INTO admins (username, password_hash, salt, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (admin_user, pwd_hash, salt, datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            )
            if generated:
                print(
                    f"[attendance] First run: admin user '{admin_user}' created with a random "
                    f"password: {admin_pass}  (shown once; change it in the app, or set "
                    "ATTENDANCE_ADMIN_PASSWORD before the first run)",
                    flush=True,
                )
        conn.commit()

    import_from_csv()
    sync_to_csv()


def import_from_csv() -> int:
    """Import existing attendance rows from attendance.csv if present."""
    if not CSV_PATH.exists():
        return 0

    imported = 0
    try:
        with open(CSV_PATH, mode="r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            with get_connection() as conn:
                cursor = conn.cursor()
                for row in reader:
                    name = (row.get("Name") or "").strip()
                    date_str = (row.get("Date") or "").strip()
                    time_str = (row.get("Time") or "").strip()
                    if name and date_str and time_str:
                        cursor.execute(
                            """
                            INSERT OR IGNORE INTO attendance (name, date, time, confidence, source)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (name, date_str, time_str, None, "csv_import"),
                        )
                        if cursor.rowcount > 0:
                            imported += 1
                conn.commit()
    except Exception as exc:
        print(f"Warning: Could not import attendance.csv: {exc}")

    return imported


def sync_to_csv() -> None:
    """Mirror all SQLite attendance records back to attendance.csv for compatibility."""
    try:
        with get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT name, date, time FROM attendance ORDER BY date ASC, time ASC"
            )
            rows = cursor.fetchall()

        with open(CSV_PATH, mode="w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Date", "Time"])
            for row in rows:
                writer.writerow([row["name"], row["date"], row["time"]])
    except Exception as exc:
        print(f"Warning: Could not sync to attendance.csv: {exc}")


def mark_attendance(
    name: str,
    confidence: Optional[float] = None,
    source: str = "camera",
    target_date: Optional[str] = None,
    target_time: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Record attendance for `name` on `target_date` (defaults to today).
    Returns (is_newly_marked, status_message).
    """
    if not name or name == "Unknown":
        return False, "وجه غير معروف"

    now = datetime.now()
    date_str = target_date or now.strftime("%Y-%m-%d")
    time_str = target_time or now.strftime("%H:%M:%S")
    conf_val = round(float(confidence), 4) if confidence is not None else None

    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT time FROM attendance WHERE name = ? AND date = ?",
            (name, date_str),
        )
        existing = cursor.fetchone()
        if existing:
            return False, f"تم تسجيل حضور {name} مسبقاً اليوم الساعة {existing['time']}"

        cursor.execute(
            """
            INSERT INTO attendance (name, date, time, confidence, source)
            VALUES (?, ?, ?, ?, ?)
            """,
            (name, date_str, time_str, conf_val, source),
        )
        conn.commit()

    sync_to_csv()
    return True, f"تم تسجيل حضور {name} بنجاح الساعة {time_str}"


def get_attendance_df(
    search_name: str = "",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """Query attendance records with optional filters and return a DataFrame."""
    query = """
        SELECT id, name AS Name, date AS Date, time AS Time,
               confidence AS Confidence, source AS Source
        FROM attendance
        WHERE 1=1
    """
    params: List[object] = []

    if search_name.strip():
        query += " AND LOWER(name) LIKE LOWER(?)"
        params.append(f"%{search_name.strip()}%")

    if start_date:
        query += " AND date >= ?"
        params.append(start_date)

    if end_date:
        query += " AND date <= ?"
        params.append(end_date)

    query += " ORDER BY date DESC, time DESC"

    with get_connection() as conn:
        df = pd.read_sql_query(query, conn, params=params)
    return df


def delete_attendance_record(record_id: int) -> bool:
    """Delete a single attendance entry by ID and sync CSV."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM attendance WHERE id = ?", (record_id,))
        deleted = cursor.rowcount > 0
        conn.commit()
    if deleted:
        sync_to_csv()
    return deleted


def delete_attendance_by_date(target_date: str) -> int:
    """Delete all attendance records for a specific date and sync CSV."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM attendance WHERE date = ?", (target_date,))
        count = cursor.rowcount
        conn.commit()
    if count > 0:
        sync_to_csv()
    return count


def get_today_stats(registered_names: List[str]) -> Dict[str, object]:
    """Compute today's attendance summary metrics against registered people."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name, time, confidence, source FROM attendance WHERE date = ? ORDER BY time ASC",
            (today_str,),
        )
        today_rows = [dict(r) for r in cursor.fetchall()]

    present_set = {r["name"] for r in today_rows}
    registered_set = set(registered_names)

    # Include only registered people when computing absent list, while still counting extra present records
    absent_list = sorted(registered_set - present_set)
    present_registered = registered_set & present_set

    total_registered = len(registered_set)
    present_count = len(present_set)
    attendance_rate = (
        round((len(present_registered) / total_registered) * 100, 1)
        if total_registered > 0
        else 0.0
    )

    return {
        "today": today_str,
        "total_registered": total_registered,
        "present_count": present_count,
        "absent_count": len(absent_list),
        "attendance_rate": attendance_rate,
        "present_records": today_rows,
        "absent_names": absent_list,
    }


def verify_admin(username: str, password: str) -> bool:
    """Verify admin username and password."""
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT password_hash, salt FROM admins WHERE username = ?",
            (username.strip(),),
        )
        row = cursor.fetchone()
        if not row:
            return False
        computed_hash, _ = _hash_password(password, row["salt"])
        return secrets.compare_digest(computed_hash, row["password_hash"])


def update_admin_credentials(
    current_username: str,
    current_password: str,
    new_username: str,
    new_password: str,
) -> Tuple[bool, str]:
    """Verify current credentials and update admin username/password."""
    if not verify_admin(current_username, current_password):
        return False, "كلمة المرور الحالية غير صحيحة."

    new_username = new_username.strip()
    if len(new_username) < 3:
        return False, "اسم المستخدم الجديد يجب أن يكون 3 أحرف على الأقل."
    if len(new_password) < 6:
        return False, "كلمة المرور الجديدة يجب أن تكون 6 أحرف على الأقل."

    new_hash, new_salt = _hash_password(new_password)
    with get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE admins
            SET username = ?, password_hash = ?, salt = ?
            WHERE username = ?
            """,
            (new_username, new_hash, new_salt, current_username.strip()),
        )
        conn.commit()
    return True, "تم تحديث بيانات المشرف بنجاح."
