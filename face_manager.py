"""Face training and conservative identity verification for AI Surveillance.

Expected folder structure:
    known_faces/
        Dattathreya/photo1.jpg
        Dattathreya/photo2.jpg
        SaiSiddarth/photo1.jpg

Uses OpenCV's LBPH recognizer. LBPH distances are similarity scores, not
probabilities. Similar/uncertain matches should be manually verified.
"""

from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
FACES_DIR = BASE_DIR / "known_faces"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "face_lbph.yml"
MAP_PATH = MODEL_DIR / "face_lbph.txt"

_PERSON_MODELS = None
_CASCADE = None
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def face_detector():
    """Load and return OpenCV's Haar frontal-face detector."""
    global _CASCADE
    if _CASCADE is None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _CASCADE = cv2.CascadeClassifier(cascade_path)
        if _CASCADE.empty():
            raise RuntimeError("Could not load OpenCV Haar face detector.")
    return _CASCADE


def detect_faces(image, cascade=None):
    """Return detected (x, y, w, h) boxes and the grayscale image."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return [], None
    if len(image.shape) == 2:
        gray = image.copy()
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    detector = cascade if cascade is not None else face_detector()
    boxes = detector.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=5,
        minSize=(45, 45),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    return list(boxes), gray


def preprocess_face(face_image):
    """Normalize a face crop to the fixed grayscale size used by LBPH."""
    if face_image is None or not isinstance(face_image, np.ndarray) or face_image.size == 0:
        return None
    if len(face_image.shape) == 3:
        face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
    face_image = cv2.resize(face_image, (200, 200), interpolation=cv2.INTER_AREA)
    face_image = cv2.equalizeHist(face_image)
    return face_image


def _require_lbph():
    if not hasattr(cv2, "face") or not hasattr(cv2.face, "LBPHFaceRecognizer_create"):
        raise RuntimeError(
            "OpenCV face module is unavailable. Install opencv-contrib-python "
            "in the active virtual environment."
        )


def train_faces(faces_dir=None):
    """Train the shared LBPH model from person subfolders.

    Returns:
        recognizer, id_to_name, number_of_training_faces, skipped_warnings
    """
    _require_lbph()
    root = Path(faces_dir) if faces_dir else FACES_DIR
    if not root.exists():
        raise FileNotFoundError(f"Face training folder does not exist: {root}")

    cascade = face_detector()
    training_faces = []
    labels = []
    id_to_name = {}
    skipped = []
    person_dirs = sorted(path for path in root.iterdir() if path.is_dir())

    if not person_dirs:
        raise ValueError(
            f"No person folders found in {root}. Create one folder per person, "
            "for example known_faces/Dattathreya/."
        )

    for label_id, person_dir in enumerate(person_dirs):
        id_to_name[label_id] = person_dir.name
        valid_count = 0
        for image_path in sorted(person_dir.rglob("*")):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                skipped.append(f"Could not read image: {image_path.name}")
                continue
            boxes, gray = detect_faces(image, cascade)
            if not boxes:
                skipped.append(f"No face detected in: {image_path.name}")
                continue
            # Use the largest face in each training image.
            x, y, w, h = max(boxes, key=lambda box: box[2] * box[3])
            face = preprocess_face(gray[y:y + h, x:x + w])
            if face is not None:
                training_faces.append(face)
                labels.append(label_id)
                valid_count += 1
        if valid_count == 0:
            skipped.append(f"No usable face images found for {person_dir.name}")

    if not training_faces:
        raise ValueError(
            "No usable training faces found. Add clear, individual face photos "
            "inside each person's folder."
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1, neighbors=8, grid_x=8, grid_y=8
    )
    recognizer.train(training_faces, np.asarray(labels, dtype=np.int32))
    recognizer.write(str(MODEL_PATH))
    MAP_PATH.write_text(
        "\n".join(f"{key}={value}" for key, value in sorted(id_to_name.items())),
        encoding="utf-8",
    )
    reset_person_models()
    return recognizer, id_to_name, len(training_faces), skipped


def _build_person_models():
    """Build one LBPH recognizer per identity for candidate comparison."""
    global _PERSON_MODELS
    if _PERSON_MODELS is not None:
        return _PERSON_MODELS

    _PERSON_MODELS = {}
    if not hasattr(cv2, "face") or not FACES_DIR.exists():
        return _PERSON_MODELS

    cascade = face_detector()
    for person_dir in sorted(path for path in FACES_DIR.iterdir() if path.is_dir()):
        samples = []
        for image_path in sorted(person_dir.rglob("*")):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                continue
            boxes, gray = detect_faces(image, cascade)
            if not boxes:
                continue
            x, y, w, h = max(boxes, key=lambda box: box[2] * box[3])
            face = preprocess_face(gray[y:y + h, x:x + w])
            if face is not None:
                samples.append(face)

        if samples:
            model = cv2.face.LBPHFaceRecognizer_create(
                radius=1, neighbors=8, grid_x=8, grid_y=8
            )
            model.train(samples, np.zeros(len(samples), dtype=np.int32))
            _PERSON_MODELS[person_dir.name] = model

    return _PERSON_MODELS


def reset_person_models():
    """Clear candidate models after new face photos are registered/trained."""
    global _PERSON_MODELS
    _PERSON_MODELS = None


def load_face_model():
    """Load the saved shared recognizer and identity map."""
    if not MODEL_PATH.exists() or not MAP_PATH.exists():
        return None, {}
    _require_lbph()
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_PATH))
    names = {}
    for line in MAP_PATH.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            names[int(key)] = value
    reset_person_models()
    _build_person_models()
    return recognizer, names


def identify_face(face_image, recognizer, names, threshold=65):
    """Return (identity, LBPH distance); lower distance means closer match."""
    if recognizer is None or face_image is None or face_image.size == 0:
        return "Unknown", None
    face = preprocess_face(face_image)
    if face is None:
        return "Unknown", None
    try:
        label_id, distance = recognizer.predict(face)
    except cv2.error:
        return "Unknown", None
    distance = float(distance)
    if label_id in names and distance <= float(threshold):
        return names[label_id], distance
    return "Unknown", distance


def identify_face_candidates(
    face_image, threshold=65, ambiguity_margin=8.0, max_candidates=3
):
    """Return a match, unknown result, or verification-required candidates.

    Candidate distances are LBPH dissimilarity scores, not percentages.
    A close top-two result is deliberately marked ambiguous.
    """
    if face_image is None or not isinstance(face_image, np.ndarray) or face_image.size == 0:
        return {"status": "unknown", "identity": "Unknown", "distance": None, "candidates": []}

    face = preprocess_face(face_image)
    if face is None:
        return {"status": "unknown", "identity": "Unknown", "distance": None, "candidates": []}

    models = _build_person_models()
    if not models:
        return {"status": "unknown", "identity": "Unknown", "distance": None, "candidates": []}

    ranked = []
    for person_name, model in models.items():
        try:
            _, distance = model.predict(face)
            ranked.append({"name": person_name, "distance": float(distance)})
        except cv2.error:
            continue

    ranked.sort(key=lambda item: item["distance"])
    ranked = ranked[:max(1, int(max_candidates))]

    if not ranked or ranked[0]["distance"] > float(threshold):
        return {
            "status": "unknown",
            "identity": "Unknown",
            "distance": ranked[0]["distance"] if ranked else None,
            "candidates": ranked,
        }

    ambiguous = (
        len(ranked) > 1
        and (ranked[1]["distance"] - ranked[0]["distance"]) <= float(ambiguity_margin)
    )
    if ambiguous:
        return {
            "status": "ambiguous",
            "identity": "Verification Required",
            "distance": ranked[0]["distance"],
            "candidates": ranked,
        }

    return {
        "status": "matched",
        "identity": ranked[0]["name"],
        "distance": ranked[0]["distance"],
        "candidates": ranked,
    }
