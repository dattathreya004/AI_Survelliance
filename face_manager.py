import cv2
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
FACES_DIR = BASE_DIR / "known_faces"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "face_lbph.yml"
MAP_PATH = MODEL_DIR / "face_lbph.txt"

CASCADE_PATH = str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
FACE_SIZE = (200, 200)


def face_detector():
    cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if cascade.empty():
        raise RuntimeError("Could not load Haar face cascade. Check OpenCV installation.")
    return cascade


def preprocess_face(gray_face):
    """Use the same preprocessing for training and live recognition."""
    if gray_face is None or gray_face.size == 0:
        return None
    if len(gray_face.shape) == 3:
        gray_face = cv2.cvtColor(gray_face, cv2.COLOR_BGR2GRAY)
    gray_face = cv2.resize(gray_face, FACE_SIZE, interpolation=cv2.INTER_CUBIC)
    gray_face = cv2.equalizeHist(gray_face)
    return gray_face


def detect_faces(image, cascade=None):
    if image is None or image.size == 0:
        return [], None
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    gray = cv2.equalizeHist(gray)
    detector = cascade if cascade is not None else face_detector()
    boxes = detector.detectMultiScale(
        gray, scaleFactor=1.08, minNeighbors=5,
        minSize=(45, 45), flags=cv2.CASCADE_SCALE_IMAGE
    )
    return list(boxes), gray


def train_faces():
    FACES_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "OpenCV face module is missing. Install opencv-contrib-python "
            "and remove conflicting opencv-python packages from this environment."
        )

    cascade = face_detector()
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    person_dirs = sorted(p for p in FACES_DIR.iterdir() if p.is_dir())
    if not person_dirs:
        raise RuntimeError(
            "No person folders found. Create known_faces/PersonName/photo1.jpg "
            "for each person. Do not put all photos directly inside known_faces."
        )

    training_faces, labels = [], []
    id_to_name = {}
    skipped = []
    next_id = 0

    for person_dir in person_dirs:
        person_name = person_dir.name.strip()
        person_images = [
            p for p in sorted(person_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in image_extensions
        ]
        if not person_images:
            continue

        person_id = next_id
        next_id += 1
        id_to_name[person_id] = person_name
        accepted_for_person = 0

        for image_path in person_images:
            image = cv2.imread(str(image_path))
            if image is None:
                skipped.append(f"{image_path.name}: unreadable")
                continue
            boxes, gray = detect_faces(image, cascade)
            if not boxes:
                skipped.append(f"{image_path.name}: no face found")
                continue

            # Use the largest face in a single-person training photograph.
            x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
            face = preprocess_face(gray[y:y+h, x:x+w])
            if face is None:
                continue
            training_faces.append(face)
            labels.append(person_id)
            accepted_for_person += 1

        if accepted_for_person == 0:
            id_to_name.pop(person_id, None)
        elif accepted_for_person < 3:
            skipped.append(
                f"{person_name}: only {accepted_for_person} usable image(s); "
                "3 or more clear photos are recommended"
            )

    if not training_faces or not id_to_name:
        raise RuntimeError(
            "No usable training faces were found. Use separate, clear, "
            "front-facing photos in each person's folder."
        )

    # Remove gaps in IDs if any person's folder contained no usable image.
    used_ids = sorted(set(labels))
    remap = {old: new for new, old in enumerate(used_ids)}
    labels = [remap[value] for value in labels]
    id_to_name = {remap[old]: id_to_name[old] for old in used_ids}

    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1, neighbors=8, grid_x=8, grid_y=8
    )
    recognizer.train(training_faces, np.asarray(labels, dtype=np.int32))
    recognizer.write(str(MODEL_PATH))
    MAP_PATH.write_text(
        "\n".join(f"{key}={value}" for key, value in sorted(id_to_name.items())),
        encoding="utf-8"
    )
    return recognizer, id_to_name, len(training_faces), skipped


def load_face_model():
    if not MODEL_PATH.exists() or not MAP_PATH.exists():
        return None, {}
    if not hasattr(cv2, "face"):
        raise RuntimeError("OpenCV face module missing. Install opencv-contrib-python.")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_PATH))
    names = {}
    for line in MAP_PATH.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            names[int(key)] = value
    return recognizer, names


def identify_face(face_image, recognizer, names, threshold=65):
    if recognizer is None or face_image is None or face_image.size == 0:
        return "Unknown", None
    face = preprocess_face(face_image)
    if face is None:
        return "Unknown", None
    label_id, distance = recognizer.predict(face)
    distance = float(distance)
    # LBPH distance is a dissimilarity score: lower is a closer match.
    if label_id in names and distance <= float(threshold):
        return names[label_id], distance
    return "Unknown", distance
