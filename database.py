import sqlite3
import csv
import re
import hashlib
import secrets
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "database" / "surveillance.db"
CSV_PATH = BASE_DIR / "logs" / "detection_log.csv"


@contextmanager
def db_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout = 30000")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def normalize(record_type, identity):
    identity = (identity or "").strip()
    if record_type == "Vehicle":
        return re.sub(r"[^A-Z0-9]", "", identity.upper())
    return identity.casefold()


def init_db():
    with db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'Admin',
                created_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS registered_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_type TEXT NOT NULL,
                identity TEXT NOT NULL,
                details TEXT,
                created_at TEXT,
                UNIQUE(record_type, identity)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detected_at TEXT,
                detection_type TEXT,
                identity TEXT,
                confidence REAL,
                record_exists INTEGER DEFAULT 0,
                registered INTEGER DEFAULT 0,
                image_path TEXT,
                details TEXT
            )
        """)
        detection_columns = {row["name"] for row in conn.execute("PRAGMA table_info(detections)")}
        required = {
            "detected_at": "TEXT", "detection_type": "TEXT", "identity": "TEXT",
            "confidence": "REAL", "record_exists": "INTEGER DEFAULT 0",
            "registered": "INTEGER DEFAULT 0", "image_path": "TEXT", "details": "TEXT"
        }
        for name, sql_type in required.items():
            if name not in detection_columns:
                conn.execute(f"ALTER TABLE detections ADD COLUMN {name} {sql_type}")
        reg_columns = {row["name"] for row in conn.execute("PRAGMA table_info(registered_records)")}
        for name, sql_type in {
            "record_type": "TEXT", "identity": "TEXT", "details": "TEXT", "created_at": "TEXT"
        }.items():
            if name not in reg_columns:
                conn.execute(f"ALTER TABLE registered_records ADD COLUMN {name} {sql_type}")


def register_record(record_type, identity, details=""):
    record_type = (record_type or "").strip().title()
    identity = (identity or "").strip()
    if record_type not in ("Face", "Vehicle"):
        return False, "Invalid record type."
    if not identity:
        return False, "Identity cannot be empty."
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with db_connection() as conn:
            conn.execute("""
                INSERT INTO registered_records(record_type, identity, details, created_at)
                VALUES (?, ?, ?, ?)
            """, (record_type, identity, details, now))
        return True, "Record registered successfully."
    except sqlite3.IntegrityError:
        return False, "This record is already registered."


def is_registered_record(record_type, identity):
    if not identity or identity in ("Unknown", "Plate not readable"):
        return False
    target = normalize(record_type, identity)
    with db_connection() as conn:
        rows = conn.execute(
            "SELECT identity FROM registered_records WHERE record_type = ?",
            (record_type,)
        ).fetchall()
    return any(normalize(record_type, row["identity"]) == target for row in rows)


def check_previous_record(detection_type, identity):
    with db_connection() as conn:
        row = conn.execute(
            "SELECT id FROM detections WHERE detection_type=? AND identity=? LIMIT 1",
            (detection_type, identity)
        ).fetchone()
    return row is not None


def get_registered_records():
    with db_connection() as conn:
        rows = conn.execute("SELECT * FROM registered_records ORDER BY id DESC").fetchall()
    return [dict(row) for row in rows]


def add_detection(detection_type, identity, confidence=None, image_path=None,
                  details="", registered=False):
    identity = (identity or "Unknown").strip()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with db_connection() as conn:
        previous = conn.execute(
            "SELECT id FROM detections WHERE detection_type=? AND identity=? LIMIT 1",
            (detection_type, identity)
        ).fetchone()
        previous_exists = previous is not None
        conn.execute("""
            INSERT INTO detections(
                detected_at, detection_type, identity, confidence,
                record_exists, registered, image_path, details
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (now, detection_type, identity, confidence, int(previous_exists),
              int(bool(registered)), image_path, details))

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0
    with CSV_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if write_header:
            writer.writerow([
                "Date", "Detection Type", "Identity", "Confidence",
                "Previous Record", "Registered", "Image Path", "Details"
            ])
        writer.writerow([
            now, detection_type, identity, confidence, previous_exists,
            bool(registered), image_path, details
        ])
    return previous_exists


def get_detections(limit=500):
    with db_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM detections ORDER BY id DESC LIMIT ?", (int(limit),)
        ).fetchall()
    return [dict(row) for row in rows]


def get_counts():
    with db_connection() as conn:
        total = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        faces = conn.execute(
            "SELECT COUNT(*) FROM detections WHERE detection_type='Face'"
        ).fetchone()[0]
        vehicles = conn.execute(
            "SELECT COUNT(*) FROM detections WHERE detection_type='Vehicle'"
        ).fetchone()[0]
        plates = conn.execute(
            "SELECT COUNT(*) FROM detections WHERE detection_type='Number Plate'"
        ).fetchone()[0]
    return {"total": total, "faces": faces, "vehicles": vehicles, "plates": plates}


def search_records(term):
    term = f"%{(term or '').strip()}%"
    with db_connection() as conn:
        rows = conn.execute("""
            SELECT * FROM detections
            WHERE identity LIKE ? OR details LIKE ?
            ORDER BY id DESC LIMIT 300
        """, (term, term)).fetchall()
    return [dict(row) for row in rows]


def get_latest_face_detection():
    """Return the latest saved, named face detection (excluding Unknown)."""
    with db_connection() as conn:
        row = conn.execute("""
            SELECT * FROM detections
            WHERE detection_type = 'Face'
              AND identity IS NOT NULL
              AND TRIM(identity) <> ''
              AND LOWER(TRIM(identity)) <> 'unknown'
            ORDER BY id DESC
            LIMIT 1
        """).fetchone()
    return dict(row) if row else None


def get_person_history(person_name, limit=100):
    """Return face-detection history for one recognised person."""
    person_name = (person_name or "").strip()
    if not person_name:
        return []
    with db_connection() as conn:
        rows = conn.execute("""
            SELECT * FROM detections
            WHERE detection_type = 'Face'
              AND LOWER(TRIM(identity)) = LOWER(TRIM(?))
            ORDER BY id DESC
            LIMIT ?
        """, (person_name, int(limit))).fetchall()
    return [dict(row) for row in rows]


# ---------------- USER AUTHENTICATION ----------------

def _hash_password(password, salt=None):
    """Hash passwords with PBKDF2-HMAC-SHA256; never store plain text."""
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, 310_000
    )
    return salt.hex(), digest.hex()


def create_user(username, password, role="Admin"):
    username = (username or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,30}", username):
        return False, "Username must be 3–30 characters (letters, numbers, ., _ or -)."
    if len(password or "") < 8:
        return False, "Password must contain at least 8 characters."

    salt, password_hash = _hash_password(password)
    try:
        with db_connection() as conn:
            conn.execute(
                """INSERT INTO users(username, password_hash, salt, role, created_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (username.casefold(), password_hash, salt, role,
                 datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            )
        return True, "Account created successfully. You can now log in."
    except sqlite3.IntegrityError:
        return False, "That username already exists."


def authenticate_user(username, password):
    username = (username or "").strip().casefold()
    with db_connection() as conn:
        row = conn.execute(
            "SELECT username, password_hash, salt, role FROM users WHERE username=?",
            (username,)
        ).fetchone()

    if not row:
        return None

    _, candidate_hash = _hash_password(password or "", bytes.fromhex(row["salt"]))
    if secrets.compare_digest(candidate_hash, row["password_hash"]):
        return {"username": row["username"], "role": row["role"]}
    return None


def has_users():
    with db_connection() as conn:
        return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] > 0
