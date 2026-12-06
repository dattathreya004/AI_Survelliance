import cv2
import easyocr
import re
import json

from pathlib import Path
from datetime import datetime

from ultralytics import YOLO

from database import add_detection, is_registered_record

from face_manager import (
    face_detector,
    load_face_model,
    identify_face_candidates,
)


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
CAPTURE_DIR = BASE_DIR / "captured"

VEHICLE_CLASSES = {
    "car",
    "motorcycle",
    "bus",
    "truck",
}

PLATE_MODEL_PATH = MODEL_DIR / "license_plate_detector.pt"


class SurveillanceProcessor:
    """
    Runs face recognition, vehicle detection,
    and number-plate recognition on the same frame.
    """

    def __init__(
        self,
        confidence=0.35,
        face_threshold=65,
        cooldown_seconds=8,
    ):

        MODEL_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        CAPTURE_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        # ---------------- YOLO VEHICLE MODEL ----------------

        yolo_path = MODEL_DIR / "yolov8n.pt"

        self.vehicle_model = (
            YOLO(str(yolo_path))
            if yolo_path.exists()
            else YOLO("yolov8n.pt")
        )

        # ---------------- NUMBER PLATE MODEL ----------------

        self.plate_model = (
            YOLO(str(PLATE_MODEL_PATH))
            if PLATE_MODEL_PATH.exists()
            else None
        )

        # ---------------- OCR MODEL ----------------

        self.reader = easyocr.Reader(
            ["en"],
            gpu=False,
        )

        # ---------------- FACE MODEL ----------------

        self.face_cascade = face_detector()

        self.face_model, self.face_names = load_face_model()

        # ---------------- SETTINGS ----------------

        self.confidence = confidence
        self.face_threshold = face_threshold
        self.cooldown_seconds = cooldown_seconds

        self.last_logged = {}

        self.frame_count = 0

        self.cached_faces = []
        self.cached_vehicles = []

        # Reduce CPU usage.
        self.face_interval = 2
        self.vehicle_interval = 6
        self.ocr_interval = 30

    # --------------------------------------------------------
    # RELOAD FACE MODEL
    # --------------------------------------------------------

    def reload_face_model(self):

        self.face_model, self.face_names = load_face_model()

    # --------------------------------------------------------
    # DETECTION COOLDOWN
    # --------------------------------------------------------

    def allowed_to_log(self, key):

        now = datetime.now().timestamp()

        previous = self.last_logged.get(key, 0)

        if now - previous >= self.cooldown_seconds:

            self.last_logged[key] = now

            return True

        return False

    # --------------------------------------------------------
    # SAVE DETECTION IMAGE
    # --------------------------------------------------------

    def save_crop(self, crop, prefix):

        if crop is None or crop.size == 0:
            return None

        stamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        path = CAPTURE_DIR / f"{prefix}_{stamp}.jpg"

        if cv2.imwrite(str(path), crop):

            return str(path.relative_to(BASE_DIR))

        return None

    # --------------------------------------------------------
    # NUMBER PLATE OCR
    # --------------------------------------------------------

    def read_plate(self, vehicle_crop):

        if vehicle_crop is None or vehicle_crop.size == 0:
            return None

        plate_crops = []

        # Try custom number plate detection model.
        if self.plate_model is not None:

            try:

                result = self.plate_model.predict(
                    vehicle_crop,
                    conf=0.25,
                    imgsz=640,
                    verbose=False,
                    device="cpu",
                )[0]

                if result.boxes is not None:

                    for box in result.boxes:

                        x1, y1, x2, y2 = map(
                            int,
                            box.xyxy[0].tolist(),
                        )

                        height, width = vehicle_crop.shape[:2]

                        x1 = max(0, x1)
                        y1 = max(0, y1)

                        x2 = min(width, x2)
                        y2 = min(height, y2)

                        if x2 > x1 and y2 > y1:

                            plate_crops.append(
                                vehicle_crop[y1:y2, x1:x2]
                            )

            except Exception:

                plate_crops = []

        # OCR fallback on complete vehicle crop.
        if not plate_crops:

            plate_crops = [vehicle_crop]

        # Common Indian vehicle registration formats.
        pattern = re.compile(
            r"^[A-Z]{2}[0-9]{1,2}[A-Z]{0,3}[0-9]{3,4}$"
        )

        candidates = []

        for crop in plate_crops:

            if crop is None or crop.size == 0:
                continue

            height, width = crop.shape[:2]

            if width > 1000:

                new_height = max(
                    1,
                    int(height * 1000 / width),
                )

                crop = cv2.resize(
                    crop,
                    (1000, new_height),
                )

            try:

                results = self.reader.readtext(
                    crop,
                    detail=1,
                    paragraph=False,
                )

            except Exception:

                continue

            for _, text, score in results:

                cleaned = re.sub(
                    r"[^A-Z0-9]",
                    "",
                    text.upper(),
                )

                if (
                    pattern.fullmatch(cleaned)
                    and float(score) >= 0.20
                ):

                    candidates.append(
                        (cleaned, float(score))
                    )

        if candidates:

            return max(
                candidates,
                key=lambda item: item[1],
            )

        return None

    # --------------------------------------------------------
    # FACE DETECTION AND RECOGNITION
    # --------------------------------------------------------

    def _update_faces(self, frame):

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY,
        )

        gray = cv2.equalizeHist(gray)

        found = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=5,
            minSize=(45, 45),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        updated = []

        for (x, y, w, h) in found:

            face_crop = gray[
                y:y + h,
                x:x + w,
            ]

            result = identify_face_candidates(
                face_crop,
                threshold=self.face_threshold,
                ambiguity_margin=8.0,
            )

            status = result["status"]

            name = result["identity"]

            distance = result["distance"]

            candidates = result["candidates"]

            registered = (
                status == "matched"
                and is_registered_record("Face", name)
            )

            # ---------------- MATCHED FACE ----------------

            if status == "matched":

                label = (
                    f"{name} - "
                    f"{'REGISTERED' if registered else 'NOT REGISTERED'}"
                )

                color = (0, 255, 0)

                log_identity = name

                verification_status = "not_required"

            # ---------------- AMBIGUOUS FACE ----------------

            elif status == "ambiguous":

                candidate_names = ", ".join(
                    item["name"]
                    for item in candidates[:2]
                )

                label = (
                    f"VERIFY IDENTITY: {candidate_names}"
                )

                color = (0, 165, 255)

                log_identity = "Verification Required"

                verification_status = "pending"

            # ---------------- UNKNOWN FACE ----------------

            else:

                label = "Unknown Face"

                color = (0, 0, 255)

                log_identity = "Unknown"

                verification_status = "not_required"

            updated.append(
                (
                    x,
                    y,
                    w,
                    h,
                    label,
                    color,
                )
            )

            candidate_text = "; ".join(
                (
                    f"{item['name']} "
                    f"(LBPH distance {item['distance']:.1f})"
                )
                for item in candidates
            )

            cooldown_key = (
                f"Face:{log_identity}:"
                f"{candidate_text if status == 'ambiguous' else ''}"
            )

            if self.allowed_to_log(cooldown_key):

                image_path = self.save_crop(
                    frame[y:y + h, x:x + w],
                    "face",
                )

                add_detection(
                    "Face",
                    log_identity,
                    distance,
                    image_path,
                    details=(
                        f"LBPH candidate comparison; {candidate_text}"
                        if candidate_text
                        else f"LBPH result status={status}"
                    ),
                    registered=registered,
                    verification_status=verification_status,
                    predicted_identity=(
                        candidates[0]["name"]
                        if candidates
                        else None
                    ),
                    candidate_matches=json.dumps(candidates),
                )

        self.cached_faces = updated

    # --------------------------------------------------------
    # VEHICLE DETECTION AND NUMBER PLATE RECOGNITION
    # --------------------------------------------------------

    def _update_vehicles(self, frame, run_ocr):

        result = self.vehicle_model.predict(
            frame,
            conf=self.confidence,
            imgsz=416,
            verbose=False,
            device="cpu",
        )[0]

        updated = []

        if result.boxes is None:

            self.cached_vehicles = updated

            return

        for box in result.boxes:

            class_id = int(box.cls[0])

            class_name = self.vehicle_model.names[class_id]

            if class_name not in VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist(),
            )

            x1 = max(0, x1)
            y1 = max(0, y1)

            x2 = min(frame.shape[1], x2)
            y2 = min(frame.shape[0], y2)

            if x2 <= x1 or y2 <= y1:
                continue

            vehicle_crop = frame[
                y1:y2,
                x1:x2,
            ]

            if vehicle_crop.size == 0:
                continue

            # Run OCR only at the selected interval.
            plate_result = (
                self.read_plate(vehicle_crop)
                if run_ocr
                else None
            )

            plate = (
                plate_result[0]
                if plate_result
                else "Plate not readable"
            )

            vehicle_registered = (
                plate != "Plate not readable"
                and is_registered_record("Vehicle", plate)
            )

            # ---------------- VEHICLE LABEL ----------------

            if vehicle_registered:

                label = (
                    f"{class_name} | {plate} | REGISTERED"
                )

                color = (0, 200, 0)

            elif plate != "Plate not readable":

                label = (
                    f"{class_name} | {plate} | NEW"
                )

                color = (0, 0, 255)

            else:

                label = (
                    f"{class_name} | PLATE NOT READABLE"
                )

                color = (0, 165, 255)

            updated.append(
                (
                    x1,
                    y1,
                    x2,
                    y2,
                    label,
                    color,
                )
            )

            identity = (
                plate
                if plate != "Plate not readable"
                else class_name
            )

            # ---------------- SAVE VEHICLE DETECTION ----------------

            if self.allowed_to_log(
                f"Vehicle:{class_name}:{identity}"
            ):

                image_path = self.save_crop(
                    vehicle_crop,
                    "vehicle",
                )

                add_detection(
                    "Vehicle",
                    identity,
                    float(box.conf[0]),
                    image_path,
                    details=(
                        f"Vehicle type={class_name}; "
                        f"plate={plate}"
                    ),
                    registered=vehicle_registered,
                )

                # Save number plate as a separate detection.
                if plate != "Plate not readable":

                    add_detection(
                        "Number Plate",
                        plate,
                        plate_result[1],
                        image_path,
                        details=f"Vehicle type={class_name}",
                        registered=vehicle_registered,
                    )

        self.cached_vehicles = updated

    # --------------------------------------------------------
    # PROCESS FRAME
    # --------------------------------------------------------

    def process(self, frame):
        """
        Process one BGR frame and return it with
        face and vehicle detection overlays.
        """

        if (
            frame is None
            or not hasattr(frame, "shape")
            or frame.size == 0
        ):

            return frame

        output = frame.copy()

        self.frame_count += 1

        # Face detection.
        if self.frame_count % self.face_interval == 0:

            self._update_faces(frame)

        # Vehicle detection.
        if self.frame_count % self.vehicle_interval == 0:

            run_ocr = (
                self.frame_count % self.ocr_interval == 0
            )

            self._update_vehicles(
                frame,
                run_ocr,
            )

        # ---------------- DRAW FACE BOXES ----------------

        for (
            x,
            y,
            w,
            h,
            label,
            color,
        ) in self.cached_faces:

            cv2.rectangle(
                output,
                (x, y),
                (x + w, y + h),
                color,
                2,
            )

            cv2.putText(
                output,
                label,
                (x, max(22, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

        # ---------------- DRAW VEHICLE BOXES ----------------

        for (
            x1,
            y1,
            x2,
            y2,
            label,
            color,
        ) in self.cached_vehicles:

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                color,
                2,
            )

            cv2.putText(
                output,
                label,
                (x1, max(22, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                color,
                2,
            )

        return output