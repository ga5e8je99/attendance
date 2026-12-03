# -*- coding: utf-8 -*-
"""
Face Detection & Recognition Engine powered by OpenCV Zoo (YuNet + SFace).
Compatible with existing `faces/<PersonName>/*.jpg` directory layout, supports
Unicode/Arabic names on annotated frames, caches face embeddings for instant startup,
and works cross-platform on Linux and Windows.
"""

import io
import json
import os
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
IS_CLOUD = bool(os.environ.get("VERCEL") or os.environ.get("CLOUD_ENV")) or not os.access(
    BASE_DIR, os.W_OK
)
DATA_DIR = Path("/tmp/face_attendance_data") if IS_CLOUD else BASE_DIR
SEED_FACES_DIR = BASE_DIR / "faces"
BUNDLED_MODELS_DIR = BASE_DIR / "models"

FACES_DIR = (DATA_DIR / "faces") if IS_CLOUD else SEED_FACES_DIR
MODELS_DIR = (
    BUNDLED_MODELS_DIR
    if (
        (BUNDLED_MODELS_DIR / "face_detection_yunet_2023mar.onnx").exists()
        and (BUNDLED_MODELS_DIR / "face_recognition_sface_2021dec.onnx").exists()
    )
    else ((DATA_DIR / "models") if IS_CLOUD else BUNDLED_MODELS_DIR)
)
CACHE_PATH = (
    (DATA_DIR / "models" / "known_embeddings.npz")
    if IS_CLOUD
    else (MODELS_DIR / "known_embeddings.npz")
)

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
SFACE_FILENAME = "face_recognition_sface_2021dec.onnx"

MODEL_SPECS = {
    YUNET_FILENAME: {
        "min_bytes": 150_000,
        "urls": [
            "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ],
    },
    SFACE_FILENAME: {
        "min_bytes": 35_000_000,
        "urls": [
            "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx",
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        ],
    },
}

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _download_with_resume(urls: List[str], dest_path: Path, min_bytes: int) -> None:
    """Download a model file with HTTP Range resume support across fallback URLs."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size >= min_bytes:
        return

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    last_error: Optional[Exception] = None

    for url in urls:
        for attempt in range(25):
            try:
                existing_bytes = part_path.stat().st_size if part_path.exists() else 0
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Mozilla/5.0 FaceAttendanceApp/1.0"},
                )
                if existing_bytes > 0:
                    req.add_header("Range", f"bytes={existing_bytes}-")

                with urllib.request.urlopen(req, timeout=10) as resp:
                    status = getattr(resp, "status", 200)
                    mode = "ab" if (existing_bytes > 0 and status == 206) else "wb"
                    with open(part_path, mode) as out_f:
                        while True:
                            chunk = resp.read(256 * 1024)
                            if not chunk:
                                break
                            out_f.write(chunk)

                if part_path.exists() and part_path.stat().st_size >= min_bytes:
                    part_path.replace(dest_path)
                    return
                # If file ended smaller than expected (e.g., LFS pointer), reset and try next URL
                if part_path.exists() and part_path.stat().st_size < 10_000:
                    part_path.unlink(missing_ok=True)
                    break
            except Exception as exc:
                last_error = exc
                time.sleep(0.5)
                continue

    raise RuntimeError(
        f"تعذر تحميل ملف النموذج {dest_path.name}. تفاصيل الخطأ: {last_error}"
    )


def ensure_models() -> Tuple[Path, Path]:
    """Ensure YuNet and SFace ONNX models exist locally and return their paths."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FACES_DIR.mkdir(parents=True, exist_ok=True)

    yunet_path = MODELS_DIR / YUNET_FILENAME
    sface_path = MODELS_DIR / SFACE_FILENAME

    for fname, spec in MODEL_SPECS.items():
        _download_with_resume(
            urls=spec["urls"],
            dest_path=MODELS_DIR / fname,
            min_bytes=spec["min_bytes"],
        )

    return yunet_path, sface_path


def _find_font(size: int = 20) -> ImageFont.FreeTypeFont:
    """Locate a clean system TrueType font for rendering labels on frames."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/tahoma.ttf",
    ]
    for font_path in candidates:
        if os.path.exists(font_path):
            try:
                return ImageFont.truetype(font_path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def sanitize_person_name(name: str) -> str:
    """Clean person folder name while allowing English, Arabic, digits, spaces, and hyphens."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if cleaned in {"", ".", ".."}:
        return ""
    return cleaned


def open_camera(camera_index: int = 0) -> cv2.VideoCapture:
    """Cross-platform camera opener (V4L2 on Linux, DirectShow on Windows, fallback to default)."""
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
    elif sys.platform.startswith("linux"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_V4L2)
        if cap.isOpened():
            return cap
    return cv2.VideoCapture(camera_index)


def decode_image_bytes(image_bytes: bytes) -> Optional[np.ndarray]:
    """Decode uploaded/captured image bytes into a BGR OpenCV numpy array."""
    try:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None:
            return bgr
    except Exception:
        pass

    try:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def load_image_unicode(path: Path) -> Optional[np.ndarray]:
    """Load an image safely even if its path contains Arabic/Unicode characters."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None


class FaceEngine:
    """High-speed YuNet + SFace face detection and recognition engine."""

    # Official SFace cosine threshold is 0.363; 0.38 reduces false positives nicely
    DEFAULT_SIMILARITY_THRESHOLD = 0.38

    def __init__(self) -> None:
        if IS_CLOUD and not FACES_DIR.exists() and SEED_FACES_DIR.exists():
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copytree(SEED_FACES_DIR, FACES_DIR, dirs_exist_ok=True)
            bundled_cache = BUNDLED_MODELS_DIR / "known_embeddings.npz"
            if bundled_cache.exists() and not CACHE_PATH.exists():
                CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(bundled_cache, CACHE_PATH)

        FACES_DIR.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        yunet_path, sface_path = ensure_models()

        self.detector = cv2.FaceDetectorYN.create(
            str(yunet_path),
            "",
            (320, 320),
            0.65,  # score_threshold
            0.3,   # nms_threshold
            5000,  # top_k
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
        self.known_embeddings: np.ndarray = np.empty((0, 128), dtype=np.float32)
        self.known_names: List[str] = []
        self._font = _find_font(18)
        self.load_known_faces(force_reload=False)

    def _compute_faces_signature(self) -> str:
        """Build a deterministic signature of all images inside faces/ to validate cache."""
        entries = []
        if FACES_DIR.exists():
            for person_dir in sorted(FACES_DIR.iterdir()):
                if person_dir.is_dir():
                    for img_file in sorted(person_dir.iterdir()):
                        if img_file.is_file() and img_file.suffix.lower() in VALID_IMAGE_EXTS:
                            stat = img_file.stat()
                            rel = f"{person_dir.name}/{img_file.name}:{stat.st_size}:{stat.st_mtime_ns}"
                            entries.append(rel)
        return json.dumps(entries, ensure_ascii=False)

    def _detect_faces_raw(self, bgr_image: np.ndarray, max_dim: int = 960) -> np.ndarray:
        """Detect faces in a BGR image, scaling down large images for speed and rescaling coordinates."""
        h, w = bgr_image.shape[:2]
        scale = 1.0
        if max(h, w) > max_dim:
            scale = max_dim / float(max(h, w))
            resized = cv2.resize(bgr_image, (int(w * scale), int(h * scale)))
        else:
            resized = bgr_image

        rh, rw = resized.shape[:2]
        self.detector.setInputSize((rw, rh))
        _, faces = self.detector.detect(resized)

        if faces is None or len(faces) == 0:
            return np.empty((0, 15), dtype=np.float32)

        faces = faces.astype(np.float32)
        if scale != 1.0:
            # First 14 values are x, y, w, h and 5 landmark (x, y) pairs; index 14 is confidence score
            faces[:, :14] /= scale
        return faces

    def extract_primary_embedding(self, bgr_image: np.ndarray) -> Optional[np.ndarray]:
        """Detect the largest/most prominent face in an image and return its 128-D normalized feature."""
        faces = self._detect_faces_raw(bgr_image, max_dim=1024)
        if len(faces) == 0:
            return None

        # Pick face with largest bounding-box area * confidence
        areas = faces[:, 2] * faces[:, 3] * faces[:, 14]
        best_idx = int(np.argmax(areas))
        best_face = faces[best_idx]

        aligned = self.recognizer.alignCrop(bgr_image, best_face)
        feat = self.recognizer.feature(aligned)
        feat = feat.flatten().astype(np.float32)
        norm = np.linalg.norm(feat)
        if norm > 0:
            feat = feat / norm
        return feat

    def load_known_faces(self, force_reload: bool = False) -> Tuple[int, int]:
        """
        Load or compute embeddings for all images in `faces/<Person>/`.
        Returns (num_people, num_embeddings).
        """
        current_sig = self._compute_faces_signature()

        if not force_reload and CACHE_PATH.exists():
            try:
                cached = np.load(str(CACHE_PATH), allow_pickle=False)
                cached_sig = str(cached["signature"].item())
                if cached_sig == current_sig:
                    self.known_embeddings = cached["embeddings"].astype(np.float32)
                    self.known_names = [str(x) for x in cached["names"].tolist()]
                    return len(set(self.known_names)), len(self.known_names)
            except Exception:
                pass

        embeddings_list: List[np.ndarray] = []
        names_list: List[str] = []

        if FACES_DIR.exists():
            for person_dir in sorted(FACES_DIR.iterdir()):
                if not person_dir.is_dir():
                    continue
                person_name = person_dir.name
                for img_file in sorted(person_dir.iterdir()):
                    if not img_file.is_file() or img_file.suffix.lower() not in VALID_IMAGE_EXTS:
                        continue
                    bgr = load_image_unicode(img_file)
                    if bgr is None:
                        continue
                    emb = self.extract_primary_embedding(bgr)
                    if emb is not None:
                        embeddings_list.append(emb)
                        names_list.append(person_name)

        if embeddings_list:
            self.known_embeddings = np.vstack(embeddings_list).astype(np.float32)
        else:
            self.known_embeddings = np.empty((0, 128), dtype=np.float32)
        self.known_names = names_list

        try:
            np.savez(
                str(CACHE_PATH),
                embeddings=self.known_embeddings,
                names=np.array(self.known_names, dtype=str),
                signature=np.array(current_sig),
            )
        except Exception:
            pass

        return len(set(self.known_names)), len(self.known_names)

    def recognize_frame(
        self,
        bgr_frame: np.ndarray,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        draw_annotations: bool = True,
    ) -> Tuple[np.ndarray, List[Dict[str, object]]]:
        """
        Detect and recognize all faces in `bgr_frame`.
        Returns (annotated_bgr_frame, list_of_detections).
        Each detection dict contains: name, similarity, bbox (x, y, w, h), det_score.
        """
        annotated = bgr_frame.copy() if draw_annotations else bgr_frame
        faces = self._detect_faces_raw(bgr_frame, max_dim=960)
        results: List[Dict[str, object]] = []

        if len(faces) == 0:
            return annotated, results

        h_img, w_img = bgr_frame.shape[:2]

        for face in faces:
            x, y, w, h = [int(round(v)) for v in face[:4]]
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w_img - 1, x + w)
            y2 = min(h_img - 1, y + h)
            det_score = float(face[14])

            aligned = self.recognizer.alignCrop(bgr_frame, face)
            feat = self.recognizer.feature(aligned).flatten().astype(np.float32)
            norm = np.linalg.norm(feat)
            if norm > 0:
                feat = feat / norm

            matched_name = "Unknown"
            best_sim = 0.0

            if len(self.known_embeddings) > 0:
                # Cosine similarity via dot product on L2-normalized embeddings
                sims = np.dot(self.known_embeddings, feat)
                best_idx = int(np.argmax(sims))
                best_sim = float(sims[best_idx])
                if best_sim >= similarity_threshold:
                    matched_name = self.known_names[best_idx]

            results.append(
                {
                    "name": matched_name,
                    "similarity": round(best_sim, 4),
                    "confidence_pct": round(min(max(best_sim, 0.0), 1.0) * 100, 1),
                    "bbox": (x1, y1, x2 - x1, y2 - y1),
                    "det_score": round(det_score, 3),
                }
            )

            if draw_annotations:
                is_known = matched_name != "Unknown"
                box_bgr = (94, 197, 34) if is_known else (68, 68, 239)  # Emerald green / Coral red
                cv2.rectangle(annotated, (x1, y1), (x2, y2), box_bgr, 2)

                # Corner accents
                corner = max(10, min(22, (x2 - x1) // 5))
                cv2.line(annotated, (x1, y1), (x1 + corner, y1), box_bgr, 4)
                cv2.line(annotated, (x1, y1), (x1, y1 + corner), box_bgr, 4)
                cv2.line(annotated, (x2, y1), (x2 - corner, y1), box_bgr, 4)
                cv2.line(annotated, (x2, y1), (x2, y1 + corner), box_bgr, 4)

        if draw_annotations and results:
            # Draw Unicode-safe pill labels using Pillow
            rgb_pil = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(rgb_pil)
            for det in results:
                x1, y1, bw, bh = det["bbox"]
                is_known = det["name"] != "Unknown"
                fill_rgb = (22, 163, 74) if is_known else (220, 38, 38)
                label = (
                    f"{det['name']} ({det['confidence_pct']:.0f}%)"
                    if is_known
                    else "Unknown"
                )
                try:
                    bbox_txt = draw.textbbox((0, 0), label, font=self._font)
                    tw = bbox_txt[2] - bbox_txt[0]
                    th = bbox_txt[3] - bbox_txt[1]
                except Exception:
                    tw, th = len(label) * 9, 18

                label_y1 = max(0, y1 - th - 12)
                label_y2 = label_y1 + th + 10
                draw.rounded_rectangle(
                    [x1, label_y1, x1 + tw + 16, label_y2],
                    radius=6,
                    fill=fill_rgb,
                )
                draw.text(
                    (x1 + 8, label_y1 + 4),
                    label,
                    fill=(255, 255, 255),
                    font=self._font,
                )
            annotated = cv2.cvtColor(np.array(rgb_pil), cv2.COLOR_RGB2BGR)

        return annotated, results

    def get_registered_people(self) -> List[Dict[str, object]]:
        """List all registered people in `faces/` along with their image paths."""
        people: List[Dict[str, object]] = []
        if not FACES_DIR.exists():
            return people

        encoded_counts: Dict[str, int] = {}
        for nm in self.known_names:
            encoded_counts[nm] = encoded_counts.get(nm, 0) + 1

        for person_dir in sorted(FACES_DIR.iterdir()):
            if not person_dir.is_dir():
                continue
            photos = [
                p
                for p in sorted(person_dir.iterdir())
                if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTS
            ]
            people.append(
                {
                    "name": person_dir.name,
                    "photo_count": len(photos),
                    "encoded_count": encoded_counts.get(person_dir.name, 0),
                    "photos": photos,
                }
            )
        return people

    def add_person_images(
        self, person_name: str, images_payload: List[Tuple[str, bytes]]
    ) -> Tuple[int, List[str]]:
        """
        Save validated face photos for `person_name` and reload face embeddings.
        `images_payload` is a list of (filename, raw_bytes).
        Returns (saved_count, messages).
        """
        clean_name = sanitize_person_name(person_name)
        if not clean_name:
            return 0, ["الرجاء إدخال اسم صحيح للشخص."]

        person_dir = (FACES_DIR / clean_name).resolve()
        if FACES_DIR.resolve() not in person_dir.parents:
            return 0, ["اسم المجلد غير صالح."]

        person_dir.mkdir(parents=True, exist_ok=True)
        saved_count = 0
        messages: List[str] = []

        for orig_name, raw_bytes in images_payload:
            bgr = decode_image_bytes(raw_bytes)
            if bgr is None:
                messages.append(f"⚠️ تعذر قراءة الصورة: {orig_name}")
                continue

            emb = self.extract_primary_embedding(bgr)
            if emb is None:
                messages.append(
                    f"⚠️ لم يتم العثور على وجه واضح في الصورة ({orig_name}) — لم يتم حفظها."
                )
                continue

            timestamp = int(time.time() * 1000)
            target_file = person_dir / f"{clean_name}_{timestamp}_{saved_count + 1}.jpg"
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if ok:
                target_file.write_bytes(buf.tobytes())
                saved_count += 1
                messages.append(f"✅ تم قبول وحفظ الصورة ({orig_name}) بنجاح.")
            else:
                messages.append(f"⚠️ فشل حفظ الصورة: {orig_name}")

        # Remove directory if newly created and 0 valid images were saved
        if saved_count == 0 and person_dir.exists() and not any(person_dir.iterdir()):
            person_dir.rmdir()
        elif saved_count > 0:
            self.load_known_faces(force_reload=True)

        return saved_count, messages

    def delete_person(self, person_name: str) -> bool:
        """Delete a registered person's folder and refresh embeddings."""
        clean_name = sanitize_person_name(person_name)
        if not clean_name:
            return False
        person_dir = (FACES_DIR / clean_name).resolve()
        if FACES_DIR.resolve() not in person_dir.parents or not person_dir.exists():
            return False
        shutil.rmtree(person_dir)
        self.load_known_faces(force_reload=True)
        return True

    def delete_person_photo(self, person_name: str, filename: str) -> bool:
        """Delete a single photo for a person; remove folder if empty, then refresh embeddings."""
        clean_name = sanitize_person_name(person_name)
        if not clean_name:
            return False
        photo_path = (FACES_DIR / clean_name / Path(filename).name).resolve()
        person_dir = (FACES_DIR / clean_name).resolve()
        if person_dir not in photo_path.parents or not photo_path.exists():
            return False
        photo_path.unlink()
        if person_dir.exists() and not any(person_dir.iterdir()):
            person_dir.rmdir()
        self.load_known_faces(force_reload=True)
        return True
