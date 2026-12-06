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

        # Existing detection-table migrations
        detection_columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(detections)")
        }

        required_detection_columns = {
            "detected_at": "TEXT",
            "detection_type": "TEXT",
            "identity": "TEXT",
            "confidence": "REAL",
            "record_exists": "INTEGER DEFAULT 0",
            "registered": "INTEGER DEFAULT 0",
            "image_path": "TEXT",
            "details": "TEXT",
            "verification_status": "TEXT DEFAULT 'not_required'",
            "predicted_identity": "TEXT",
            "confirmed_identity": "TEXT",
            "candidate_matches": "TEXT",
            "verified_by": "TEXT",
            "verified_at": "TEXT",
        }

        for name, sql_type in required_detection_columns.items():
            if name not in detection_columns:
                conn.execute(
                    f"ALTER TABLE detections ADD COLUMN {name} {sql_type}"
                )

        # Existing registered-record table migrations
        registered_columns = {
            row["name"]
            for row in conn.execute(
                "PRAGMA table_info(registered_records)"
            )
        }

        for name, sql_type in {
            "record_type": "TEXT",
            "identity": "TEXT",
            "details": "TEXT",
            "created_at": "TEXT",
        }.items():
            if name not in registered_columns:
                conn.execute(
                    f"ALTER TABLE registered_records ADD COLUMN {name} {sql_type}"
                )

        # Admin-managed criminal records
        conn.execute("""
            CREATE TABLE IF NOT EXISTS criminal_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_name TEXT NOT NULL,
                case_number TEXT NOT NULL,
                offence_details TEXT NOT NULL,
                case_status TEXT NOT NULL,
                record_date TEXT,
                source_note TEXT,
                entered_by TEXT,
                created_at TEXT
            )
        """)


# ---------------- REGISTERED PEOPLE AND VEHICLES ----------------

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
                INSERT INTO registered_records(
                    record_type, identity, details, created_at
                )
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
        rows = conn.execute("""
            SELECT identity
            FROM registered_records
            WHERE record_type = ?
        """, (record_type,)).fetchall()

    return any(
        normalize(record_type, row["identity"]) == target
        for row in rows
    )


def get_registered_records():
    with db_connection() as conn:
        rows = conn.execute("""
            SELECT *
            FROM registered_records
            ORDER BY id DESC
        """).fetchall()

    return [dict(row) for row in rows]


# ---------------- DETECTION MANAGEMENT ----------------

def check_previous_record(detection_type, identity):
    with db_connection() as conn:
        row = conn.execute("""
            SELECT id
            FROM detections
            WHERE detection_type = ? AND identity = ?
            LIMIT 1
        """, (detection_type, identity)).fetchone()

    return row is not None


def add_detection(
    detection_type,
    identity,
    confidence=None,
    image_path=None,
    details="",
    registered=False,
    verification_status="not_required",
    predicted_identity=None,
    candidate_matches=None,
):
    identity = (identity or "Unknown").strip()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with db_connection() as conn:
        previous = conn.execute("""
            SELECT id
            FROM detections
            WHERE detection_type = ? AND identity = ?
            LIMIT 1
        """, (detection_type, identity)).fetchone()

        previous_exists = previous is not None

        conn.execute("""
            INSERT INTO detections(
                detected_at,
                detection_type,
                identity,
                confidence,
                record_exists,
                registered,
                image_path,
                details,
                verification_status,
                predicted_identity,
                candidate_matches
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            now,
            detection_type,
            identity,
            confidence,
            int(previous_exists),
            int(bool(registered)),
            image_path,
            details,
            verification_status,
            predicted_identity,
            candidate_matches,
        ))

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    write_header = (
        not CSV_PATH.exists()
        or CSV_PATH.stat().st_size == 0
    )

    with CSV_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if write_header:
            writer.writerow([
                "Date",
                "Detection Type",
                "Identity",
                "Confidence",
                "Previous Record",
                "Registered",
                "Image Path",
                "Details",
            ])

        writer.writerow([
            now,
            detection_type,
            identity,
            confidence,
            previous_exists,
            bool(registered),
            image_path,
            details,
        ])

    return previous_exists


def get_detections(limit=500):
    with db_connection() as conn:
        rows = conn.execute("""
            SELECT *
            FROM detections
            ORDER BY id DESC
            LIMIT ?
        """, (int(limit),)).fetchall()

    return [dict(row) for row in rows]


def get_counts():
    with db_connection() as conn:
        total = conn.execute(
            "SELECT COUNT(*) FROM detections"
        ).fetchone()[0]

        faces = conn.execute("""
            SELECT COUNT(*)
            FROM detections
            WHERE detection_type = 'Face'
        """).fetchone()[0]

        vehicles = conn.execute("""
            SELECT COUNT(*)
            FROM detections
            WHERE detection_type = 'Vehicle'
        """).fetchone()[0]

        plates = conn.execute("""
            SELECT COUNT(*)
            FROM detections
            WHERE detection_type = 'Number Plate'
        """).fetchone()[0]

    return {
        "total": total,
        "faces": faces,
        "vehicles": vehicles,
        "plates": plates,
    }


def search_records(term):
    term = f"%{(term or '').strip()}%"

    with db_connection() as conn:
        rows = conn.execute("""
            SELECT *
            FROM detections
            WHERE identity LIKE ? OR details LIKE ?
            ORDER BY id DESC
            LIMIT 300
        """, (term, term)).fetchall()

    return [dict(row) for row in rows]


def get_latest_face_detection():
    """Return the latest named face detection that is not pending verification."""

    with db_connection() as conn:
        row = conn.execute("""
            SELECT *
            FROM detections
            WHERE detection_type = 'Face'
              AND identity IS NOT NULL
              AND TRIM(identity) <> ''
              AND LOWER(TRIM(identity)) NOT IN (
                  'unknown',
                  'verification required'
              )
              AND COALESCE(verification_status, 'not_required') != 'pending'
            ORDER BY id DESC
            LIMIT 1
        """).fetchone()

    return dict(row) if row else None


def get_person_history(person_name, limit=100):
    person_name = (person_name or "").strip()

    if not person_name:
        return []

    with db_connection() as conn:
        rows = conn.execute("""
            SELECT *
            FROM detections
            WHERE detection_type = 'Face'
              AND LOWER(TRIM(identity)) = LOWER(TRIM(?))
            ORDER BY id DESC
            LIMIT ?
        """, (person_name, int(limit))).fetchall()

    return [dict(row) for row in rows]


# ---------------- SIMILAR FACE VERIFICATION ----------------

def get_pending_face_verifications(limit=100):
    with db_connection() as conn:
        rows = conn.execute("""
            SELECT *
            FROM detections
            WHERE detection_type = 'Face'
              AND verification_status = 'pending'
            ORDER BY id DESC
            LIMIT ?
        """, (int(limit),)).fetchall()

    return [dict(row) for row in rows]


def verify_face_detection(
    detection_id,
    confirmed_identity,
    verified_by="admin",
):
    confirmed_identity = (confirmed_identity or "Unknown").strip()

    if not confirmed_identity:
        confirmed_identity = "Unknown"

    registered = int(
        confirmed_identity != "Unknown"
        and is_registered_record("Face", confirmed_identity)
    )

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with db_connection() as conn:
        cursor = conn.execute("""
            UPDATE detections
            SET identity = ?,
                confirmed_identity = ?,
                verification_status = 'verified',
                registered = ?,
                verified_by = ?,
                verified_at = ?,
                details = COALESCE(details, '') || ?
            WHERE id = ?
              AND detection_type = 'Face'
              AND verification_status = 'pending'
        """, (
            confirmed_identity,
            confirmed_identity,
            registered,
            verified_by,
            now,
            f" | Admin confirmed: {confirmed_identity}",
            int(detection_id),
        ))

        return cursor.rowcount > 0


# ---------------- ADMIN-MANAGED CRIMINAL RECORDS ----------------

CRIMINAL_CASE_STATUSES = {
    "Under investigation",
    "Pending",
    "Convicted",
    "Acquitted",
    "Dismissed / Closed",
    "Allegation - Not established",
}


def add_criminal_record(
    person_name,
    case_number,
    offence_details,
    case_status,
    record_date="",
    source_note="",
    entered_by="admin",
):
    person_name = (person_name or "").strip()
    case_number = (case_number or "").strip()
    offence_details = (offence_details or "").strip()
    case_status = (case_status or "").strip()
    record_date = (record_date or "").strip()
    source_note = (source_note or "").strip()

    if not person_name:
        return False, "Enter the person's exact registered name."

    if not case_number:
        return False, "Enter the case number."

    if not offence_details:
        return False, "Enter the case details."

    if case_status not in CRIMINAL_CASE_STATUSES:
        return False, "Select a valid case status."

    if record_date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", record_date):
        return False, "Record date must use YYYY-MM-DD format."

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with db_connection() as conn:
        conn.execute("""
            INSERT INTO criminal_records(
                person_name,
                case_number,
                offence_details,
                case_status,
                record_date,
                source_note,
                entered_by,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            person_name,
            case_number,
            offence_details,
            case_status,
            record_date,
            source_note,
            entered_by,
            now,
        ))

    return True, "Record saved successfully."


def get_criminal_records():
    with db_connection() as conn:
        rows = conn.execute("""
            SELECT *
            FROM criminal_records
            ORDER BY id DESC
        """).fetchall()

    return [dict(row) for row in rows]


def get_criminal_records_for_person(person_name):
    """Exact case-insensitive name lookup. No face-similarity matching."""

    person_name = (person_name or "").strip()

    if not person_name:
        return []

    with db_connection() as conn:
        rows = conn.execute("""
            SELECT *
            FROM criminal_records
            WHERE LOWER(TRIM(person_name)) = LOWER(TRIM(?))
            ORDER BY id DESC
        """, (person_name,)).fetchall()

    return [dict(row) for row in rows]


# ---------------- USER AUTHENTICATION ----------------

def _hash_password(password, salt=None):
    """Hash passwords with PBKDF2-HMAC-SHA256."""

    salt = salt or secrets.token_bytes(16)

    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        310_000,
    )

    return salt.hex(), digest.hex()


def create_user(username, password, role="Admin"):
    username = (username or "").strip()

    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,30}", username):
        return (
            False,
            "Username must be 3–30 characters "
            "(letters, numbers, ., _ or -).",
        )

    if len(password or "") < 8:
        return False, "Password must contain at least 8 characters."

    salt, password_hash = _hash_password(password)

    try:
        with db_connection() as conn:
            conn.execute("""
                INSERT INTO users(
                    username,
                    password_hash,
                    salt,
                    role,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?)
            """, (
                username.casefold(),
                password_hash,
                salt,
                role,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ))

        return True, "Account created successfully. You can now log in."

    except sqlite3.IntegrityError:
        return False, "That username already exists."


def authenticate_user(username, password):
    username = (username or "").strip().casefold()

    with db_connection() as conn:
        row = conn.execute("""
            SELECT username, password_hash, salt, role
            FROM users
            WHERE username = ?
        """, (username,)).fetchone()

    if not row:
        return None

    _, candidate_hash = _hash_password(
        password or "",
        bytes.fromhex(row["salt"]),
    )

    if secrets.compare_digest(candidate_hash, row["password_hash"]):
        return {
            "username": row["username"],
            "role": row["role"],
        }

    return None


def has_users():
    with db_connection() as conn:
        return (
            conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] > 0
        )