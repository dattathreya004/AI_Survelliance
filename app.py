import re
import threading
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
from av import VideoFrame
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

from database import (
    init_db, get_counts, get_detections, search_records,
    register_record, get_registered_records,
    get_latest_face_detection, get_person_history,
    create_user, authenticate_user, has_users
)
from face_manager import train_faces
from detector import SurveillanceProcessor

BASE_DIR = Path(__file__).resolve().parent
PROCESSOR_LOCK = threading.Lock()

st.set_page_config(page_title="AI Intelligent Surveillance", page_icon="📹", layout="wide")
init_db()


def show_authentication():
    """Show first-run administrator setup or the login screen."""
    st.markdown("""
        <style>
        .stApp { background: linear-gradient(135deg, #071426 0%, #102b4e 55%, #071426 100%); }
        [data-testid="stHeader"] { background: transparent; }
        </style>
    """, unsafe_allow_html=True)

    _, center, _ = st.columns([1, 2, 1])
    with center:
        st.markdown("<div style='text-align:center;font-size:48px'>🛡️</div>",
                    unsafe_allow_html=True)
        st.markdown("<h2 style='text-align:center;color:white'>AI SMART SURVEILLANCE</h2>",
                    unsafe_allow_html=True)
        st.markdown("<p style='text-align:center;color:#cbd5e1'>INTELLIGENT SECURITY MONITORING SYSTEM</p>",
                    unsafe_allow_html=True)

        if not has_users():
            st.info("First-time setup: create the administrator account.")
            with st.form("initial_admin_setup"):
                username = st.text_input("Create admin username")
                password = st.text_input("Create password", type="password")
                confirm = st.text_input("Confirm password", type="password")
                submitted = st.form_submit_button("Create Admin Account", use_container_width=True)
            if submitted:
                if password != confirm:
                    st.error("The passwords do not match.")
                else:
                    ok, message = create_user(username, password, "Admin")
                    if ok:
                        st.success(message)
                        st.rerun()
                    else:
                        st.error(message)
        else:
            st.subheader("Welcome Back")
            st.caption("Sign in to access your surveillance dashboard.")
            with st.form("surveillance_login"):
                username = st.text_input("Username", placeholder="Enter your username")
                password = st.text_input("Password", type="password",
                                         placeholder="Enter your password")
                submitted = st.form_submit_button("LOGIN", use_container_width=True)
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

with st.sidebar:
    st.success(f"Logged in: {st.session_state['auth_user']['username']}")
    if st.button("Logout", use_container_width=True):
        st.session_state.pop("auth_user", None)
        st.rerun()


st.title("AI-Based Intelligent Surveillance System")
st.markdown("**Face Recognition | Vehicle Detection | Number Plate Recognition**")
st.caption("One live camera feed performs face and vehicle detection together.")


@st.cache_resource
def get_processor():
    return SurveillanceProcessor(confidence=0.35, face_threshold=65, cooldown_seconds=8)


class VideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.processor = get_processor()
        self.lock = PROCESSOR_LOCK

    def recv(self, video_frame):
        frame = video_frame.to_ndarray(format="bgr24")
        original_h, original_w = frame.shape[:2]
        max_width = 640
        if original_w > max_width:
            scale = max_width / original_w
            frame = cv2.resize(frame, (max_width, max(1, int(original_h * scale))))
        with self.lock:
            processed = self.processor.process(frame)
        if processed.shape[1] != original_w or processed.shape[0] != original_h:
            processed = cv2.resize(processed, (original_w, original_h))
        return VideoFrame.from_ndarray(processed, format="bgr24")


@st.fragment(run_every="2s")
def show_detection_statistics():
    counts = get_counts()
    st.subheader("Detection Statistics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Detections", counts["total"])
    c2.metric("Face Events", counts["faces"])
    c3.metric("Vehicle Events", counts["vehicles"])
    c4.metric("Number Plate Events", counts["plates"])


@st.fragment(run_every="2s")
def show_latest_person_history():
    """Show the history for the most recently recognised (non-Unknown) face."""
    st.subheader("Previous History of Recognised Person")
    latest = get_latest_face_detection()

    if not latest:
        st.info("No recognised person has been recorded yet. Keep the camera running.")
        return

    person_name = latest.get("identity", "")
    history = get_person_history(person_name, limit=100)

    st.markdown(f"**Recognised Person:** {person_name}")
    st.caption(
        f"Most recent saved detection: {latest.get('detected_at', 'Not available')} "
        f"| Status: {'Registered' if latest.get('registered') else 'Recognised, not registered'}"
    )

    if not history:
        st.info("No previous history found for this person.")
        return

    st.metric("Total recorded detections", len(history))
    history_df = pd.DataFrame(history)
    visible_columns = [
        column for column in
        ["detected_at", "detection_type", "identity", "confidence",
         "registered", "details", "image_path"]
        if column in history_df.columns
    ]
    st.dataframe(history_df[visible_columns], use_container_width=True, hide_index=True)

    image_rows = [row for row in history if row.get("image_path")]
    if image_rows:
        st.markdown("**Previously captured images**")
        image_cols = st.columns(min(3, len(image_rows[:6])))
        for index, row in enumerate(image_rows[:6]):
            image_path = Path(row["image_path"])
            if not image_path.is_absolute():
                image_path = BASE_DIR / image_path
            with image_cols[index % len(image_cols)]:
                if image_path.exists():
                    st.image(
                        str(image_path),
                        caption=row.get("detected_at", "Previous capture"),
                        use_container_width=True
                    )
                else:
                    st.caption(f"Image file not found: {row['image_path']}")


@st.fragment(run_every="2s")
def show_detection_history():
    records = get_detections(1000)
    if records:
        df = pd.DataFrame(records)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Detection History", df.to_csv(index=False).encode("utf-8"),
            "detection_history.csv", "text/csv", key="download_detection_history"
        )
    else:
        st.info("No detection records available yet.")


page = st.sidebar.radio(
    "Select Module",
    ["Live Dashboard", "Detection History", "Search Previous Records",
     "Register Faces", "Registered Records", "About Project"]
)
st.sidebar.title("Navigation")
st.sidebar.caption("AI Intelligent Surveillance System")


if page == "Live Dashboard":
    st.header("Live Surveillance Dashboard")
    tab_person, tab_vehicle = st.tabs(["Register Person", "Register Vehicle"])

    with tab_person:
        with st.form("person_registration"):
            person_name = st.text_input("Person Name")
            face_image = st.file_uploader("Upload one clear face photograph",
                                          type=["jpg", "jpeg", "png"])
            person_details = st.text_input("Additional Details")
            submit_person = st.form_submit_button("Register New Person")
            if submit_person:
                name = person_name.strip()
                if not name or face_image is None:
                    st.error("Enter a name and upload a photograph.")
                elif not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                    st.error("Use letters, numbers, underscore or hyphen only.")
                else:
                    folder = BASE_DIR / "known_faces" / name
                    folder.mkdir(parents=True, exist_ok=True)
                    target = folder / Path(face_image.name).name
                    target.write_bytes(face_image.getbuffer())
                    success, message = register_record("Face", name, person_details)
                    try:
                        with st.spinner("Training face model..."):
                            _, names, count, warnings = train_faces()
                        get_processor.clear()
                        st.success(f"Training completed with {count} usable face image(s).")
                        st.write("Model identities:", list(names.values()))
                        if warnings:
                            st.warning("\n".join(warnings[:15]))
                        st.success(message) if success else st.info(message)
                    except Exception as exc:
                        st.error(f"Photo saved, but training failed: {exc}")

    with tab_vehicle:
        with st.form("vehicle_registration"):
            vehicle_number = st.text_input("Vehicle Registration Number")
            vehicle_type = st.selectbox("Vehicle Type", ["Car", "Motorcycle", "Bus", "Truck"])
            vehicle_details = st.text_input("Additional Details")
            submit_vehicle = st.form_submit_button("Register New Vehicle")
            if submit_vehicle:
                plate = re.sub(r"[^A-Z0-9]", "", vehicle_number.upper())
                if not plate:
                    st.error("Enter a vehicle registration number.")
                else:
                    success, message = register_record(
                        "Vehicle", plate, f"{vehicle_type} - {vehicle_details}"
                    )
                    st.success(message) if success else st.warning(message)

    show_detection_statistics()
    st.divider()
    st.subheader("Live Camera Surveillance")
    st.info("Allow browser camera access. For DroidCam, start the Android app and Windows client.")
    try:
        get_processor()
        st.success("AI models loaded.")
    except Exception as exc:
        st.error(f"AI model loading failed: {exc}")
        st.stop()

    webrtc_streamer(
        key="ai-surveillance-camera",
        video_processor_factory=VideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True
    )
    st.caption("Face and vehicle detections are processed together. Events are logged with an 8-second cooldown.")

    st.divider()
    show_latest_person_history()

elif page == "Detection History":
    st.header("Detection History")
    st.caption("Refreshes automatically every 2 seconds.")
    show_detection_history()

elif page == "Search Previous Records":
    st.header("Search Previous Records")
    term = st.text_input("Enter Person Name or Vehicle Number")
    if term:
        records = search_records(term)
        if records:
            st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)
        else:
            st.warning("No matching detection history found.")

elif page == "Register Faces":
    st.header("Face Recognition Training")
    st.write("Use separate folders: known_faces/PersonName/photo1.jpg, photo2.jpg, etc.")
    if st.button("Train / Update Face Model"):
        try:
            with st.spinner("Training face recognition..."):
                _, names, count, warnings = train_faces()
            get_processor.clear()
            st.success(f"Training completed using {count} usable images.")
            st.write("Registered identities:", list(names.values()))
            if warnings:
                st.warning("\n".join(warnings[:20]))
        except Exception as exc:
            st.error(str(exc))

elif page == "Registered Records":
    st.header("Registered People and Vehicles")
    records = get_registered_records()
    if records:
        st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)
    else:
        st.info("No registered records available.")

elif page == "About Project":
    st.header("AI-Based Intelligent Surveillance System")
    st.markdown("""
    **Technologies:** Python, Streamlit, OpenCV, LBPH, YOLOv8, EasyOCR, SQLite, WebRTC.

    **Features:** simultaneous face detection and recognition, vehicle detection,
    number-plate text reading, person/vehicle registration, event snapshots,
    searchable history, and CSV export.

    **Number-plate note:** For dependable plate localization, place a trained
    YOLO number-plate model at `models/license_plate_detector.pt`. Without it,
    OCR is attempted on the vehicle crop and may not read plates reliably.
    """)
