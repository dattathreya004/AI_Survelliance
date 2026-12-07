import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from av import VideoFrame
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

from database import (
    init_db,
    get_counts,
    get_detections,
    search_records,
    register_record,
    get_registered_records,
    get_latest_face_detection,
    get_person_history,
    create_user,
    authenticate_user,
    has_users,
    get_pending_face_verifications,
    verify_face_detection,
    add_criminal_record,
    get_criminal_records,
    get_criminal_records_for_person,
)

from face_manager import train_faces, reset_person_models
from detector import SurveillanceProcessor


BASE_DIR = Path(__file__).resolve().parent
FACES_DIR = BASE_DIR / "known_faces"
CAPTURE_DIR = BASE_DIR / "captured"

PROCESSOR_LOCK = threading.Lock()


st.set_page_config(
    page_title="AI Intelligent Surveillance",
    page_icon="📹",
    layout="wide",
)

init_db()


# ---------------- CACHED AI MODEL INITIALIZATION ----------------

@st.cache_resource(show_spinner=False)
def get_surveillance_processor():
    """
    Load YOLO, EasyOCR and face-recognition models once.

    This function is called before the WebRTC worker starts so the
    worker does not have to load the models within its startup timeout.
    """
    return SurveillanceProcessor()


# ---------------- AUTHENTICATION ----------------

def show_authentication():
    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(
            135deg,
            #071426 0%,
            #102b4e 55%,
            #071426 100%
        );
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    </style>
    """, unsafe_allow_html=True)

    _, center, _ = st.columns([1, 1.6, 1])

    with center:
        st.markdown(
            "<div style='text-align:center;font-size:48px'>🛡️</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            "<h2 style='text-align:center;color:white'>"
            "AI SMART SURVEILLANCE</h2>",
            unsafe_allow_html=True,
        )

        st.markdown(
            "<p style='text-align:center;color:#cbd5e1'>"
            "INTELLIGENT SECURITY MONITORING SYSTEM</p>",
            unsafe_allow_html=True,
        )

        if not has_users():
            st.info(
                "First-time setup: create the administrator account."
            )

            with st.form("initial_admin_setup"):
                username = st.text_input("Create admin username")
                password = st.text_input(
                    "Create password",
                    type="password",
                )
                confirm = st.text_input(
                    "Confirm password",
                    type="password",
                )

                submitted = st.form_submit_button(
                    "Create Admin Account",
                    use_container_width=True,
                )

            if submitted:
                if password != confirm:
                    st.error("The passwords do not match.")
                else:
                    ok, message = create_user(
                        username,
                        password,
                        "Admin",
                    )

                    if ok:
                        st.success(message)
                        st.rerun()
                    else:
                        st.error(message)

        else:
            st.subheader("Welcome Back")
            st.caption(
                "Sign in to access your surveillance dashboard."
            )

            with st.form("surveillance_login"):
                username = st.text_input(
                    "Username",
                    placeholder="Enter your username",
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password",
                )

                submitted = st.form_submit_button(
                    "LOGIN",
                    use_container_width=True,
                )

            if submitted:
                user = authenticate_user(username, password)

                if user:
                    st.session_state["auth_user"] = user
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

            st.caption("Secure access • Authorized users only")


if "auth_user" not in st.session_state:
    show_authentication()
    st.stop()


user = st.session_state["auth_user"]
is_admin = user.get("role", "").lower() == "admin"


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.success(f"Logged in: {user['username']}")
    st.caption(f"Role: {user.get('role', 'User')}")

    page = st.radio(
        "Navigation",
        [
            "Home Dashboard",
            "Live Camera Surveillance",
            "Similar Face Verification",
            "Detection History",
            "Search Records",
            "Register Faces",
            "Register Vehicle",
            "Registered Records",
            "Criminal Records Management",
            "Reports & Analytics",
            "About Project",
        ],
    )

    if st.button("Logout", use_container_width=True):
        st.session_state.pop("auth_user", None)
        st.rerun()


# ---------------- DISPLAY HELPERS ----------------

def show_detection_table(rows):
    if not rows:
        st.info("No detection records found yet.")
        return

    df = pd.DataFrame(rows)

    preferred = [
        "id",
        "detected_at",
        "detection_type",
        "identity",
        "predicted_identity",
        "confirmed_identity",
        "verification_status",
        "registered",
        "confidence",
        "details",
    ]

    columns = [column for column in preferred if column in df.columns]

    if columns:
        st.dataframe(
            df[columns],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
        )


def show_image_from_record(row):
    rel = row.get("image_path")

    if not rel:
        return

    path = (BASE_DIR / rel).resolve()

    try:
        path.relative_to(BASE_DIR.resolve())
    except ValueError:
        return

    if path.exists():
        st.image(
            str(path),
            caption=f"Detection #{row.get('id', '')}",
            width=260,
        )


def show_criminal_record_match(person_name):
    """
    Search the admin-managed database by exact name.

    This is a record lookup, not an identity or guilt determination.
    """

    records = get_criminal_records_for_person(person_name)

    st.subheader("Criminal Record Lookup")

    st.caption(
        "Exact name lookup against administrator-entered project "
        "records. Any match requires independent manual review."
    )

    if not records:
        st.success(
            "No matching entry was found in the project database."
        )
        return

    st.warning(
        f"{len(records)} matching record(s) found. "
        "This is not proof of identity or guilt."
    )

    for record in records:
        with st.container(border=True):
            st.write(f"**Person:** {record['person_name']}")
            st.write(f"**Case number:** {record['case_number']}")
            st.write(f"**Case details:** {record['offence_details']}")
            st.write(f"**Case status:** {record['case_status']}")

            st.write(
                f"**Record date:** "
                f"{record.get('record_date') or 'Not provided'}"
            )

            st.write(
                f"**Source note:** "
                f"{record.get('source_note') or 'Not provided'}"
            )

            st.caption(
                f"Entered by: {record.get('entered_by') or 'Unknown'} "
                f"• Created: {record.get('created_at') or 'Unknown'}"
            )


# ---------------- CAMERA PROCESSOR ----------------

class CameraProcessor(VideoProcessorBase):

    def __init__(self):
        # Uses the already cached model instance.
        self.processor = get_surveillance_processor()

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")

        with PROCESSOR_LOCK:
            output = self.processor.process(image)

        return VideoFrame.from_ndarray(
            output,
            format="bgr24",
        )


# ---------------- MAIN TITLE ----------------

st.title("AI-Based Intelligent Surveillance System")

st.markdown(
    "**Face Recognition | Similar Face Verification | "
    "Vehicle Detection | Number Plate Recognition | "
    "Criminal Record Lookup**"
)


# ============================================================
# HOME DASHBOARD
# ============================================================

if page == "Home Dashboard":

    st.subheader("System Overview")

    counts = get_counts()

    a, b, c, d = st.columns(4)

    a.metric("Total detections", counts.get("total", 0))
    b.metric("Faces", counts.get("faces", 0))
    c.metric("Vehicles", counts.get("vehicles", 0))
    d.metric("Number plates", counts.get("plates", 0))

    pending = get_pending_face_verifications()

    if pending:
        st.warning(
            f"{len(pending)} face verification(s) "
            "are waiting for admin review."
        )
    else:
        st.success("No pending face verifications.")

    # Always show recent detection history.
    st.subheader("Recent Detection History")

    show_detection_table(get_detections(10))

    st.caption(
        "Start Live Camera Surveillance to create new detection records."
    )


# ============================================================
# LIVE CAMERA SURVEILLANCE
# ============================================================

elif page == "Live Camera Surveillance":

    st.subheader("Live Camera Surveillance")

    st.info(
        "Allow browser camera permission when prompted. "
        "Face and vehicle detection run in the same video processor."
    )

    # Load the models before the WebRTC worker starts.
    if not st.session_state.get("surveillance_models_ready", False):

        try:
            with st.spinner(
                "Loading YOLO, EasyOCR and face-recognition models..."
            ):
                get_surveillance_processor()

            st.session_state["surveillance_models_ready"] = True

            st.success("AI models initialized successfully.")

        except Exception as exc:
            st.error(f"Detector initialization failed: {exc}")
            st.stop()

    webrtc_streamer(
        key="ai-surveillance-camera",
        video_processor_factory=CameraProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False,
        },
        async_processing=True,
    )

    st.subheader("Live Detection History")

    @st.fragment(run_every="3s")
    def live_detection_panel():
        recent_rows = get_detections(15)
        show_detection_table(recent_rows)

        st.divider()
        st.subheader("Recently Identified Person")

        latest = get_latest_face_detection()

        if not latest:
            st.info(
                "No confirmed, named face detection is available yet. "
                "Unknown and pending-verification faces are not used "
                "for personal-history or criminal-record lookup."
            )
            return

        person_name = (latest.get("identity") or "").strip()

        st.write(f"**Identity:** {person_name}")
        st.write(f"**Detected at:** {latest.get('detected_at') or 'Unknown'}")
        st.write(
            f"**Verification status:** "
            f"{latest.get('verification_status') or 'not_required'}"
        )

        st.markdown("#### Previous Detection History")
        history = get_person_history(person_name, 10)
        show_detection_table(history)

        st.divider()
        show_criminal_record_match(person_name)

    live_detection_panel()


# ============================================================
# SIMILAR FACE VERIFICATION
# ============================================================

elif page == "Similar Face Verification":

    st.subheader("Similar Face Verification")

    st.write(
        "When two or more registered identities have close LBPH "
        "distances, the system asks an administrator to confirm "
        "instead of automatically choosing a name."
    )

    if not is_admin:
        st.warning(
            "Only an administrator can confirm pending identities."
        )

    pending = get_pending_face_verifications(100)

    if not pending:
        st.success("There are no pending face verifications.")

    for row in pending:

        with st.container(border=True):

            left, right = st.columns([1, 2])

            with left:
                show_image_from_record(row)

            with right:

                st.markdown(
                    f"**Detection #{row['id']} — "
                    f"{row.get('detected_at', '')}**"
                )

                st.write("Status: Verification Required")

                st.write(
                    "Top candidate:",
                    row.get("predicted_identity") or "Not available",
                )

                try:
                    candidates = json.loads(
                        row.get("candidate_matches") or "[]"
                    )
                except (TypeError, json.JSONDecodeError):
                    candidates = []

                if candidates:
                    candidate_df = pd.DataFrame(candidates)

                    st.dataframe(
                        candidate_df,
                        use_container_width=True,
                        hide_index=True,
                    )

                    names = [
                        str(item.get("name"))
                        for item in candidates
                        if item.get("name")
                    ]
                else:
                    names = []

                choices = list(
                    dict.fromkeys(names + ["Unknown"])
                )

                if is_admin:

                    selected = st.selectbox(
                        "Confirm the correct identity",
                        choices,
                        key=f"verify_choice_{row['id']}",
                    )

                    if st.button(
                        "Confirm identity",
                        key=f"verify_btn_{row['id']}",
                    ):

                        ok = verify_face_detection(
                            row["id"],
                            selected,
                            verified_by=user["username"],
                        )

                        if ok:
                            st.success(
                                f"Detection #{row['id']} "
                                f"verified as {selected}."
                            )
                            st.rerun()
                        else:
                            st.error(
                                "This detection is no longer pending. "
                                "Refresh the page."
                            )


# ============================================================
# DETECTION HISTORY
# ============================================================

elif page == "Detection History":

    st.subheader("Detection History")

    limit = st.selectbox(
        "Records to display",
        [50, 100, 250, 500],
        index=1,
    )

    rows = get_detections(limit)

    show_detection_table(rows)

    if rows:

        with st.expander("View captured detection images"):

            for row in rows[:30]:

                if row.get("image_path"):
                    show_image_from_record(row)

    latest = get_latest_face_detection()

    if latest:

        st.divider()

        st.subheader("Latest recognised person")

        st.write(
            f"**Identity:** {latest.get('identity')}"
        )

        st.write(
            f"**Detected at:** {latest.get('detected_at')}"
        )

        history = get_person_history(
            latest.get("identity"),
            20,
        )

        st.write("Previous detections of this person:")

        show_detection_table(history)

        st.divider()

        show_criminal_record_match(
            latest.get("identity")
        )


# ============================================================
# SEARCH RECORDS
# ============================================================

elif page == "Search Records":

    st.subheader("Search Previous Records")

    term = st.text_input(
        "Enter a person's name, vehicle number plate, or keyword"
    )

    if term:
        show_detection_table(search_records(term))
    else:
        st.caption(
            "Enter a search term to find matching detection records."
        )


# ============================================================
# REGISTER FACES
# ============================================================

elif page == "Register Faces":

    st.subheader("Register a Person")

    st.write(
        "Create a separate folder for each person. "
        "Upload clear, real photographs; avoid collages and group photos."
    )

    with st.form(
        "register_face_form",
        clear_on_submit=True,
    ):

        person_name = st.text_input("Person name")

        details = st.text_input(
            "Additional details (optional)"
        )

        uploads = st.file_uploader(
            "Upload face photographs",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )

        submitted = st.form_submit_button(
            "Register Person and Train Model"
        )

    if submitted:

        clean_name = person_name.strip()

        if not clean_name:
            st.error("Enter a person's name.")

        elif not uploads:
            st.error("Upload at least one face photograph.")

        else:

            person_dir = FACES_DIR / clean_name
            person_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            saved = 0

            for index, uploaded in enumerate(
                uploads,
                start=1,
            ):

                suffix = (
                    Path(uploaded.name).suffix.lower()
                    or ".jpg"
                )

                destination = (
                    person_dir
                    / f"{clean_name}_{index}{suffix}"
                )

                destination.write_bytes(
                    uploaded.getbuffer()
                )

                saved += 1

            ok, message = register_record(
                "Face",
                clean_name,
                details,
            )

            if not ok and "already registered" not in message.lower():
                st.error(message)

            try:

                with st.spinner(
                    "Training face model. This may take a moment..."
                ):

                    result = train_faces()
                    reset_person_models()

                    # Reload the cached detector's face model.
                    if "surveillance_models_ready" in st.session_state:
                        try:
                            processor = get_surveillance_processor()
                            processor.reload_face_model()
                        except Exception:
                            pass

                st.success(
                    f"Saved {saved} image(s). "
                    f"Face model trained using {result[2]} "
                    "usable image(s)."
                )

                if result[3]:

                    with st.expander("Training notes"):
                        st.write(result[3])

            except Exception as exc:

                st.error(
                    f"Photos were saved, but model training failed: {exc}"
                )

                st.info(
                    "Check that each person has a few clear face images "
                    "and OpenCV contrib is installed."
                )


# ============================================================
# REGISTER VEHICLE
# ============================================================

elif page == "Register Vehicle":

    st.subheader("Register a Vehicle")

    with st.form(
        "register_vehicle_form",
        clear_on_submit=True,
    ):

        plate = st.text_input(
            "Vehicle number plate",
            placeholder="e.g. TS09AB1234",
        )

        details = st.text_input(
            "Vehicle details (optional)"
        )

        submitted = st.form_submit_button(
            "Register Vehicle"
        )

    if submitted:

        ok, message = register_record(
            "Vehicle",
            plate,
            details,
        )

        if ok:
            st.success(message)
        else:
            st.error(message)


# ============================================================
# REGISTERED RECORDS
# ============================================================

elif page == "Registered Records":

    st.subheader("Registered People and Vehicles")

    records = get_registered_records()

    show_detection_table(records)


# ============================================================
# CRIMINAL RECORDS MANAGEMENT
# ============================================================

elif page == "Criminal Records Management":

    st.subheader("Criminal Records Management")

    st.warning(
        "This is an administrator-managed project database. "
        "Only enter information you are authorized to store and "
        "have a reliable source for. A record entry or face match "
        "does not establish guilt."
    )

    if not is_admin:

        st.error(
            "Only administrators can access criminal-record management."
        )

    else:

        st.markdown("### Add a Record")

        with st.form(
            "criminal_record_form",
            clear_on_submit=True,
        ):

            person_name = st.text_input(
                "Person's exact registered name",
                placeholder="Enter the same name used in face registration",
            )

            case_number = st.text_input(
                "Case number"
            )

            offence_details = st.text_area(
                "Offence / case details"
            )

            case_status = st.selectbox(
                "Case status",
                [
                    "Under investigation",
                    "Pending",
                    "Convicted",
                    "Acquitted",
                    "Dismissed / Closed",
                    "Allegation - Not established",
                ],
            )

            record_date = st.text_input(
                "Record date",
                placeholder="YYYY-MM-DD",
            )

            source_note = st.text_area(
                "Source / verification note",
                placeholder=(
                    "Describe the authorized source of this information"
                ),
            )

            submitted = st.form_submit_button(
                "Save Criminal Record"
            )

        if submitted:

            ok, message = add_criminal_record(
                person_name=person_name,
                case_number=case_number,
                offence_details=offence_details,
                case_status=case_status,
                record_date=record_date,
                source_note=source_note,
                entered_by=user["username"],
            )

            if ok:
                st.success(message)
            else:
                st.error(message)

        st.divider()

        st.markdown("### Saved Records")

        records = get_criminal_records()

        if records:

            st.dataframe(
                pd.DataFrame(records),
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info(
                "No criminal records have been entered."
            )


# ============================================================
# REPORTS AND ANALYTICS
# ============================================================

elif page == "Reports & Analytics":

    st.subheader("Reports and Analytics")

    counts = get_counts()

    labels = [
        "Faces",
        "Vehicles",
        "Number plates",
    ]

    values = [
        counts.get("faces", 0),
        counts.get("vehicles", 0),
        counts.get("plates", 0),
    ]

    chart_df = pd.DataFrame({
        "Detection type": labels,
        "Count": values,
    }).set_index("Detection type")

    st.bar_chart(chart_df)

    rows = get_detections(1000)

    if rows:

        report = pd.DataFrame(rows)

        st.download_button(
            "Download detection report (CSV)",
            report.to_csv(index=False).encode("utf-8"),
            file_name="surveillance_detection_report.csv",
            mime="text/csv",
        )

    else:

        st.info(
            "No detection data is available to export."
        )


# ============================================================
# ABOUT PROJECT
# ============================================================

elif page == "About Project":

    st.subheader("About the Project")

    st.write(
        "The AI-Based Intelligent Surveillance System combines "
        "face recognition, similar-face verification, vehicle detection, "
        "number plate OCR, database-backed detection history, and "
        "an administrator-managed record lookup in a Streamlit dashboard."
    )

    st.markdown("""
    **Main technologies**

    - Python and Streamlit
    - OpenCV and LBPH face recognition
    - YOLO vehicle detection
    - EasyOCR number plate reading
    - SQLite database
    - Streamlit-WebRTC camera streaming
    """)

    st.warning(
        "LBPH candidate distances are dissimilarity scores, not "
        "calibrated identity probabilities. Similar-face results "
        "require careful testing and administrator review. Criminal "
        "record lookup is based only on manually entered records "
        "and is not proof of identity or guilt."
    )import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from av import VideoFrame
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

from database import (
    init_db,
    get_counts,
    get_detections,
    search_records,
    register_record,
    get_registered_records,
    get_latest_face_detection,
    get_person_history,
    create_user,
    authenticate_user,
    has_users,
    get_pending_face_verifications,
    verify_face_detection,
    add_criminal_record,
    get_criminal_records,
    get_criminal_records_for_person,
)

from face_manager import train_faces, reset_person_models
from detector import SurveillanceProcessor


BASE_DIR = Path(__file__).resolve().parent
FACES_DIR = BASE_DIR / "known_faces"
CAPTURE_DIR = BASE_DIR / "captured"

PROCESSOR_LOCK = threading.Lock()


st.set_page_config(
    page_title="AI Intelligent Surveillance",
    page_icon="📹",
    layout="wide",
)

init_db()


# ---------------- CACHED AI MODEL INITIALIZATION ----------------

@st.cache_resource(show_spinner=False)
def get_surveillance_processor():
    """
    Load YOLO, EasyOCR and face-recognition models once.

    This function is called before the WebRTC worker starts so the
    worker does not have to load the models within its startup timeout.
    """
    return SurveillanceProcessor()


# ---------------- AUTHENTICATION ----------------

def show_authentication():
    st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(
            135deg,
            #071426 0%,
            #102b4e 55%,
            #071426 100%
        );
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    </style>
    """, unsafe_allow_html=True)

    _, center, _ = st.columns([1, 1.6, 1])

    with center:
        st.markdown(
            "<div style='text-align:center;font-size:48px'>🛡️</div>",
            unsafe_allow_html=True,
        )

        st.markdown(
            "<h2 style='text-align:center;color:white'>"
            "AI SMART SURVEILLANCE</h2>",
            unsafe_allow_html=True,
        )

        st.markdown(
            "<p style='text-align:center;color:#cbd5e1'>"
            "INTELLIGENT SECURITY MONITORING SYSTEM</p>",
            unsafe_allow_html=True,
        )

        if not has_users():
            st.info(
                "First-time setup: create the administrator account."
            )

            with st.form("initial_admin_setup"):
                username = st.text_input("Create admin username")
                password = st.text_input(
                    "Create password",
                    type="password",
                )
                confirm = st.text_input(
                    "Confirm password",
                    type="password",
                )

                submitted = st.form_submit_button(
                    "Create Admin Account",
                    use_container_width=True,
                )

            if submitted:
                if password != confirm:
                    st.error("The passwords do not match.")
                else:
                    ok, message = create_user(
                        username,
                        password,
                        "Admin",
                    )

                    if ok:
                        st.success(message)
                        st.rerun()
                    else:
                        st.error(message)

        else:
            st.subheader("Welcome Back")
            st.caption(
                "Sign in to access your surveillance dashboard."
            )

            with st.form("surveillance_login"):
                username = st.text_input(
                    "Username",
                    placeholder="Enter your username",
                )

                password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password",
                )

                submitted = st.form_submit_button(
                    "LOGIN",
                    use_container_width=True,
                )

            if submitted:
                user = authenticate_user(username, password)

                if user:
                    st.session_state["auth_user"] = user
                    st.rerun()
                else:
                    st.error("Invalid username or password.")

            st.caption("Secure access • Authorized users only")


if "auth_user" not in st.session_state:
    show_authentication()
    st.stop()


user = st.session_state["auth_user"]
is_admin = user.get("role", "").lower() == "admin"


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.success(f"Logged in: {user['username']}")
    st.caption(f"Role: {user.get('role', 'User')}")

    page = st.radio(
        "Navigation",
        [
            "Home Dashboard",
            "Live Camera Surveillance",
            "Similar Face Verification",
            "Detection History",
            "Search Records",
            "Register Faces",
            "Register Vehicle",
            "Registered Records",
            "Criminal Records Management",
            "Reports & Analytics",
            "About Project",
        ],
    )

    if st.button("Logout", use_container_width=True):
        st.session_state.pop("auth_user", None)
        st.rerun()


# ---------------- DISPLAY HELPERS ----------------

def show_detection_table(rows):
    if not rows:
        st.info("No detection records found yet.")
        return

    df = pd.DataFrame(rows)

    preferred = [
        "id",
        "detected_at",
        "detection_type",
        "identity",
        "predicted_identity",
        "confirmed_identity",
        "verification_status",
        "registered",
        "confidence",
        "details",
    ]

    columns = [column for column in preferred if column in df.columns]

    if columns:
        st.dataframe(
            df[columns],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
        )


def show_image_from_record(row):
    rel = row.get("image_path")

    if not rel:
        return

    path = (BASE_DIR / rel).resolve()

    try:
        path.relative_to(BASE_DIR.resolve())
    except ValueError:
        return

    if path.exists():
        st.image(
            str(path),
            caption=f"Detection #{row.get('id', '')}",
            width=260,
        )


def show_criminal_record_match(person_name):
    """
    Search the admin-managed database by exact name.

    This is a record lookup, not an identity or guilt determination.
    """

    records = get_criminal_records_for_person(person_name)

    st.subheader("Criminal Record Lookup")

    st.caption(
        "Exact name lookup against administrator-entered project "
        "records. Any match requires independent manual review."
    )

    if not records:
        st.success(
            "No matching entry was found in the project database."
        )
        return

    st.warning(
        f"{len(records)} matching record(s) found. "
        "This is not proof of identity or guilt."
    )

    for record in records:
        with st.container(border=True):
            st.write(f"**Person:** {record['person_name']}")
            st.write(f"**Case number:** {record['case_number']}")
            st.write(f"**Case details:** {record['offence_details']}")
            st.write(f"**Case status:** {record['case_status']}")

            st.write(
                f"**Record date:** "
                f"{record.get('record_date') or 'Not provided'}"
            )

            st.write(
                f"**Source note:** "
                f"{record.get('source_note') or 'Not provided'}"
            )

            st.caption(
                f"Entered by: {record.get('entered_by') or 'Unknown'} "
                f"• Created: {record.get('created_at') or 'Unknown'}"
            )


# ---------------- CAMERA PROCESSOR ----------------

class CameraProcessor(VideoProcessorBase):

    def __init__(self):
        # Uses the already cached model instance.
        self.processor = get_surveillance_processor()

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")

        with PROCESSOR_LOCK:
            output = self.processor.process(image)

        return VideoFrame.from_ndarray(
            output,
            format="bgr24",
        )


# ---------------- MAIN TITLE ----------------

st.title("AI-Based Intelligent Surveillance System")

st.markdown(
    "**Face Recognition | Similar Face Verification | "
    "Vehicle Detection | Number Plate Recognition | "
    "Criminal Record Lookup**"
)


# ============================================================
# HOME DASHBOARD
# ============================================================

if page == "Home Dashboard":

    st.subheader("System Overview")

    counts = get_counts()

    a, b, c, d = st.columns(4)

    a.metric("Total detections", counts.get("total", 0))
    b.metric("Faces", counts.get("faces", 0))
    c.metric("Vehicles", counts.get("vehicles", 0))
    d.metric("Number plates", counts.get("plates", 0))

    pending = get_pending_face_verifications()

    if pending:
        st.warning(
            f"{len(pending)} face verification(s) "
            "are waiting for admin review."
        )
    else:
        st.success("No pending face verifications.")

    # Always show recent detection history.
    st.subheader("Recent Detection History")

    show_detection_table(get_detections(10))

    st.caption(
        "Start Live Camera Surveillance to create new detection records."
    )


# ============================================================
# LIVE CAMERA SURVEILLANCE
# ============================================================

elif page == "Live Camera Surveillance":

    st.subheader("Live Camera Surveillance")

    st.info(
        "Allow browser camera permission when prompted. "
        "Face and vehicle detection run in the same video processor."
    )

    # Load the models before the WebRTC worker starts.
    if not st.session_state.get("surveillance_models_ready", False):

        try:
            with st.spinner(
                "Loading YOLO, EasyOCR and face-recognition models..."
            ):
                get_surveillance_processor()

            st.session_state["surveillance_models_ready"] = True

            st.success("AI models initialized successfully.")

        except Exception as exc:
            st.error(f"Detector initialization failed: {exc}")
            st.stop()

    webrtc_streamer(
        key="ai-surveillance-camera",
        video_processor_factory=CameraProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False,
        },
        async_processing=True,
    )

    st.subheader("Latest detections")

    if st.button("Refresh detection history"):
        st.rerun()

    show_detection_table(get_detections(15))


# ============================================================
# SIMILAR FACE VERIFICATION
# ============================================================

elif page == "Similar Face Verification":

    st.subheader("Similar Face Verification")

    st.write(
        "When two or more registered identities have close LBPH "
        "distances, the system asks an administrator to confirm "
        "instead of automatically choosing a name."
    )

    if not is_admin:
        st.warning(
            "Only an administrator can confirm pending identities."
        )

    pending = get_pending_face_verifications(100)

    if not pending:
        st.success("There are no pending face verifications.")

    for row in pending:

        with st.container(border=True):

            left, right = st.columns([1, 2])

            with left:
                show_image_from_record(row)

            with right:

                st.markdown(
                    f"**Detection #{row['id']} — "
                    f"{row.get('detected_at', '')}**"
                )

                st.write("Status: Verification Required")

                st.write(
                    "Top candidate:",
                    row.get("predicted_identity") or "Not available",
                )

                try:
                    candidates = json.loads(
                        row.get("candidate_matches") or "[]"
                    )
                except (TypeError, json.JSONDecodeError):
                    candidates = []

                if candidates:
                    candidate_df = pd.DataFrame(candidates)

                    st.dataframe(
                        candidate_df,
                        use_container_width=True,
                        hide_index=True,
                    )

                    names = [
                        str(item.get("name"))
                        for item in candidates
                        if item.get("name")
                    ]
                else:
                    names = []

                choices = list(
                    dict.fromkeys(names + ["Unknown"])
                )

                if is_admin:

                    selected = st.selectbox(
                        "Confirm the correct identity",
                        choices,
                        key=f"verify_choice_{row['id']}",
                    )

                    if st.button(
                        "Confirm identity",
                        key=f"verify_btn_{row['id']}",
                    ):

                        ok = verify_face_detection(
                            row["id"],
                            selected,
                            verified_by=user["username"],
                        )

                        if ok:
                            st.success(
                                f"Detection #{row['id']} "
                                f"verified as {selected}."
                            )
                            st.rerun()
                        else:
                            st.error(
                                "This detection is no longer pending. "
                                "Refresh the page."
                            )


# ============================================================
# DETECTION HISTORY
# ============================================================

elif page == "Detection History":

    st.subheader("Detection History")

    limit = st.selectbox(
        "Records to display",
        [50, 100, 250, 500],
        index=1,
    )

    rows = get_detections(limit)

    show_detection_table(rows)

    if rows:

        with st.expander("View captured detection images"):

            for row in rows[:30]:

                if row.get("image_path"):
                    show_image_from_record(row)

    latest = get_latest_face_detection()

    if latest:

        st.divider()

        st.subheader("Latest recognised person")

        st.write(
            f"**Identity:** {latest.get('identity')}"
        )

        st.write(
            f"**Detected at:** {latest.get('detected_at')}"
        )

        history = get_person_history(
            latest.get("identity"),
            20,
        )

        st.write("Previous detections of this person:")

        show_detection_table(history)

        st.divider()

        show_criminal_record_match(
            latest.get("identity")
        )


# ============================================================
# SEARCH RECORDS
# ============================================================

elif page == "Search Records":

    st.subheader("Search Previous Records")

    term = st.text_input(
        "Enter a person's name, vehicle number plate, or keyword"
    )

    if term:
        show_detection_table(search_records(term))
    else:
        st.caption(
            "Enter a search term to find matching detection records."
        )


# ============================================================
# REGISTER FACES
# ============================================================

elif page == "Register Faces":

    st.subheader("Register a Person")

    st.write(
        "Create a separate folder for each person. "
        "Upload clear, real photographs; avoid collages and group photos."
    )

    with st.form(
        "register_face_form",
        clear_on_submit=True,
    ):

        person_name = st.text_input("Person name")

        details = st.text_input(
            "Additional details (optional)"
        )

        uploads = st.file_uploader(
            "Upload face photographs",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
        )

        submitted = st.form_submit_button(
            "Register Person and Train Model"
        )

    if submitted:

        clean_name = person_name.strip()

        if not clean_name:
            st.error("Enter a person's name.")

        elif not uploads:
            st.error("Upload at least one face photograph.")

        else:

            person_dir = FACES_DIR / clean_name
            person_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            saved = 0

            for index, uploaded in enumerate(
                uploads,
                start=1,
            ):

                suffix = (
                    Path(uploaded.name).suffix.lower()
                    or ".jpg"
                )

                destination = (
                    person_dir
                    / f"{clean_name}_{index}{suffix}"
                )

                destination.write_bytes(
                    uploaded.getbuffer()
                )

                saved += 1

            ok, message = register_record(
                "Face",
                clean_name,
                details,
            )

            if not ok and "already registered" not in message.lower():
                st.error(message)

            try:

                with st.spinner(
                    "Training face model. This may take a moment..."
                ):

                    result = train_faces()
                    reset_person_models()

                    # Reload the cached detector's face model.
                    if "surveillance_models_ready" in st.session_state:
                        try:
                            processor = get_surveillance_processor()
                            processor.reload_face_model()
                        except Exception:
                            pass

                st.success(
                    f"Saved {saved} image(s). "
                    f"Face model trained using {result[2]} "
                    "usable image(s)."
                )

                if result[3]:

                    with st.expander("Training notes"):
                        st.write(result[3])

            except Exception as exc:

                st.error(
                    f"Photos were saved, but model training failed: {exc}"
                )

                st.info(
                    "Check that each person has a few clear face images "
                    "and OpenCV contrib is installed."
                )


# ============================================================
# REGISTER VEHICLE
# ============================================================

elif page == "Register Vehicle":

    st.subheader("Register a Vehicle")

    with st.form(
        "register_vehicle_form",
        clear_on_submit=True,
    ):

        plate = st.text_input(
            "Vehicle number plate",
            placeholder="e.g. TS09AB1234",
        )

        details = st.text_input(
            "Vehicle details (optional)"
        )

        submitted = st.form_submit_button(
            "Register Vehicle"
        )

    if submitted:

        ok, message = register_record(
            "Vehicle",
            plate,
            details,
        )

        if ok:
            st.success(message)
        else:
            st.error(message)


# ============================================================
# REGISTERED RECORDS
# ============================================================

elif page == "Registered Records":

    st.subheader("Registered People and Vehicles")

    records = get_registered_records()

    show_detection_table(records)


# ============================================================
# CRIMINAL RECORDS MANAGEMENT
# ============================================================

elif page == "Criminal Records Management":

    st.subheader("Criminal Records Management")

    st.warning(
        "This is an administrator-managed project database. "
        "Only enter information you are authorized to store and "
        "have a reliable source for. A record entry or face match "
        "does not establish guilt."
    )

    if not is_admin:

        st.error(
            "Only administrators can access criminal-record management."
        )

    else:

        st.markdown("### Add a Record")

        with st.form(
            "criminal_record_form",
            clear_on_submit=True,
        ):

            person_name = st.text_input(
                "Person's exact registered name",
                placeholder="Enter the same name used in face registration",
            )

            case_number = st.text_input(
                "Case number"
            )

            offence_details = st.text_area(
                "Offence / case details"
            )

            case_status = st.selectbox(
                "Case status",
                [
                    "Under investigation",
                    "Pending",
                    "Convicted",
                    "Acquitted",
                    "Dismissed / Closed",
                    "Allegation - Not established",
                ],
            )

            record_date = st.text_input(
                "Record date",
                placeholder="YYYY-MM-DD",
            )

            source_note = st.text_area(
                "Source / verification note",
                placeholder=(
                    "Describe the authorized source of this information"
                ),
            )

            submitted = st.form_submit_button(
                "Save Criminal Record"
            )

        if submitted:

            ok, message = add_criminal_record(
                person_name=person_name,
                case_number=case_number,
                offence_details=offence_details,
                case_status=case_status,
                record_date=record_date,
                source_note=source_note,
                entered_by=user["username"],
            )

            if ok:
                st.success(message)
            else:
                st.error(message)

        st.divider()

        st.markdown("### Saved Records")

        records = get_criminal_records()

        if records:

            st.dataframe(
                pd.DataFrame(records),
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info(
                "No criminal records have been entered."
            )


# ============================================================
# REPORTS AND ANALYTICS
# ============================================================

elif page == "Reports & Analytics":

    st.subheader("Reports and Analytics")

    counts = get_counts()

    labels = [
        "Faces",
        "Vehicles",
        "Number plates",
    ]

    values = [
        counts.get("faces", 0),
        counts.get("vehicles", 0),
        counts.get("plates", 0),
    ]

    chart_df = pd.DataFrame({
        "Detection type": labels,
        "Count": values,
    }).set_index("Detection type")

    st.bar_chart(chart_df)

    rows = get_detections(1000)

    if rows:

        report = pd.DataFrame(rows)

        st.download_button(
            "Download detection report (CSV)",
            report.to_csv(index=False).encode("utf-8"),
            file_name="surveillance_detection_report.csv",
            mime="text/csv",
        )

    else:

        st.info(
            "No detection data is available to export."
        )


# ============================================================
# ABOUT PROJECT
# ============================================================

elif page == "About Project":

    st.subheader("About the Project")

    st.write(
        "The AI-Based Intelligent Surveillance System combines "
        "face recognition, similar-face verification, vehicle detection, "
        "number plate OCR, database-backed detection history, and "
        "an administrator-managed record lookup in a Streamlit dashboard."
    )

    st.markdown("""
    **Main technologies**

    - Python and Streamlit
    - OpenCV and LBPH face recognition
    - YOLO vehicle detection
    - EasyOCR number plate reading
    - SQLite database
    - Streamlit-WebRTC camera streaming
    """)

    st.warning(
        "LBPH candidate distances are dissimilarity scores, not "
        "calibrated identity probabilities. Similar-face results "
        "require careful testing and administrator review. Criminal "
        "record lookup is based only on manually entered records "
        "and is not proof of identity or guilt."
    )