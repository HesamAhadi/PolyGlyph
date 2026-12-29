"""
Geometric Face-Landmark & Contour Guidance Engine:
  - Primary: MediaPipe Tasks FaceLandmarker (478 3D points incl. left/right iris rings)
  - Secondary: Legacy MediaPipe FaceMesh (if installed)
  - Universal Fallback (works on ANY image or extreme angle):
      OpenCV Multi-Pose Haar + Hough Circle / Pupil detector + XDoG + Structure Tensor
Outputs both the enhanced structural image AND exact geometric primitives
(iris circles + anatomical facial polylines) for scale-adaptive character modeling!
"""

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
from typing import List, Optional, Tuple
import urllib.request

import cv2
import numpy as np

# Exact MediaPipe 478-landmark anatomical curve index lists
MP_CURVES: List[Tuple[str, List[int], float, bool]] = [
    # (name, landmark_indices, strength_weight, is_closed)
    ("left_eye_upper",  [33, 246, 161, 160, 159, 158, 157, 173, 133], 1.00, False),
    ("left_eye_lower",  [33, 7, 163, 144, 145, 153, 154, 155, 133],   0.92, False),
    ("right_eye_upper", [362, 398, 384, 385, 386, 387, 388, 466, 263], 1.00, False),
    ("right_eye_lower", [362, 382, 381, 380, 374, 373, 390, 249, 263], 0.92, False),
    ("left_brow",       [70, 63, 105, 66, 107],                       0.85, False),
    ("right_brow",      [300, 293, 334, 296, 336],                    0.85, False),
    ("nose_bridge",     [168, 6, 197, 195, 5, 4],                     0.78, False),
    ("nose_base",       [48, 115, 220, 45, 4, 275, 440, 344, 278],    0.88, False),
    ("lip_upper",       [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291], 0.95, False),
    ("lip_lower",       [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291], 0.92, False),
    ("mouth_crease",    [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308], 0.96, False),
    ("face_oval",       [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109], 0.80, True),
]

MODEL_URLS = [
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task",
]


@dataclass
class CirclePrimitive:
    cx: float       # Pixel X center in source image
    cy: float       # Pixel Y center in source image
    radius: float   # Pixel radius in source image
    weight: float = 1.0
    label: str = "iris"


@dataclass
class CurvePrimitive:
    points: np.ndarray  # (K, 2) float32 pixel (x, y) coordinates
    weight: float = 0.85
    closed: bool = False
    label: str = "contour"


@dataclass
class FaceGuidanceResult:
    structural_gray: np.ndarray     # (H, W) uint8 face-enhanced structural luminance
    importance_map: np.ndarray      # (H, W) float32 in [0, 1]
    xdog_lines: np.ndarray          # (H, W) float32 in [0, 1]
    face_region_mask: np.ndarray    # (H, W) float32 in [0, 1] (for SYM concentration near face)
    circles: List[CirclePrimitive] = field(default_factory=list)
    curves: List[CurvePrimitive] = field(default_factory=list)
    face_detected: bool = False
    num_faces: int = 0
    detector_info: str = ""


def _ensure_landmarker_model() -> Optional[Path]:
    """Ensure the 3.6 MB MediaPipe face_landmarker.task model is cached locally."""
    repo_root = Path(__file__).resolve().parents[2]
    model_path = repo_root / "models" / "face_landmarker.task"
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    for url in MODEL_URLS:
        try:
            print(f"      Downloading MediaPipe 478-point model ({url.split('/')[2]})...")
            req = urllib.request.Request(url, headers={"User-Agent": "PolyGlyph/4.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
            if len(data) > 100_000:
                model_path.write_bytes(data)
                return model_path
        except Exception:
            continue
    return None


def _compute_structure_tensor_coherence(gray_f: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 1.6)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), 1.6)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), 1.6)
    trace = jxx + jyy + 1e-6
    diff = jxx - jyy
    coherence = np.sqrt(np.maximum(0.0, diff * diff + 4.0 * jxy * jxy)) / trace
    mag = np.sqrt(gx * gx + gy * gy)
    mag_norm = np.clip(mag / (float(np.percentile(mag, 98.5)) + 1e-6), 0.0, 1.0)
    score = cv2.GaussianBlur(coherence * np.sqrt(mag_norm), (0, 0), 1.2)
    return np.clip(score / (float(np.percentile(score, 99.0)) + 1e-6), 0.0, 1.0).astype(np.float32)


def _compute_xdog_contours(gray_f: np.ndarray) -> np.ndarray:
    smooth = cv2.bilateralFilter((gray_f * 255.0).astype(np.uint8), d=7, sigmaColor=28, sigmaSpace=28)
    s_f = smooth.astype(np.float32) / 255.0
    dog_fine = cv2.GaussianBlur(s_f, (0, 0), 0.9) - 0.96 * cv2.GaussianBlur(s_f, (0, 0), 1.8)
    dog_broad = cv2.GaussianBlur(s_f, (0, 0), 1.8) - 0.97 * cv2.GaussianBlur(s_f, (0, 0), 3.6)
    dog = 0.65 * dog_fine + 0.35 * dog_broad
    dark_lines = np.clip(-dog * 16.0, 0.0, 1.0)
    bright_ridges = np.clip(dog * 10.0, 0.0, 1.0)
    return np.clip(0.75 * dark_lines + 0.35 * bright_ridges, 0.0, 1.0).astype(np.float32)


def _extract_primitives_from_landmarks(
    faces_pts: List[np.ndarray], h: int, w: int
) -> Tuple[np.ndarray, np.ndarray, List[CirclePrimitive], List[CurvePrimitive]]:
    """Convert MediaPipe 478-point landmark sets into exact masks, iris circles & facial curves."""
    imp_mask = np.zeros((h, w), dtype=np.float32)
    face_region = np.zeros((h, w), dtype=np.float32)
    circles: List[CirclePrimitive] = []
    curves: List[CurvePrimitive] = []
    line_t = max(2, int(min(h, w) * 0.009))

    for pts in faces_pts:
        n_pts = len(pts)
        layer = np.zeros((h, w), dtype=np.float32)

        # Face oval mask for SYM spatial weighting
        oval_idx = MP_CURVES[-1][1]
        oval_pts = pts[oval_idx].astype(np.int32)
        hull = cv2.convexHull(oval_pts)
        cv2.fillConvexPoly(layer, hull, 0.48)
        cv2.fillConvexPoly(face_region, hull, 1.0)

        # Extract all anatomical polylines
        for cname, idx_list, weight, is_closed in MP_CURVES:
            if max(idx_list) >= n_pts:
                continue
            poly = pts[idx_list].astype(np.float32)
            curves.append(CurvePrimitive(points=poly, weight=weight, closed=is_closed, label=cname))
            cv2.polylines(layer, [poly.astype(np.int32)], is_closed, weight, line_t)

        # Extract exact LEFT & RIGHT iris circles (landmarks 468..477)
        if n_pts >= 478:
            for side_name, c_idx, ring_idx in (
                ("left_iris", 468, [469, 470, 471, 472]),
                ("right_iris", 473, [474, 475, 476, 477]),
            ):
                center = pts[c_idx]
                ring = pts[ring_idx]
                dists = np.linalg.norm(ring - center[None, :], axis=1)
                radius = float(np.mean(dists))
                if radius >= 2.0:
                    circles.append(CirclePrimitive(
                        cx=float(center[0]), cy=float(center[1]),
                        radius=radius, weight=1.0, label=side_name,
                    ))
                    cv2.circle(layer, (int(round(center[0])), int(round(center[1]))), max(2, int(round(radius * 1.4))), 1.0, -1)
        else:
            # Estimate iris center/radius from eye contour corners if only 468 pts
            for side_name, eye_idx in (("left_iris", [33, 133, 159, 145]), ("right_iris", [362, 263, 386, 374])):
                ep = pts[eye_idx]
                cx = float(ep[:, 0].mean())
                cy = float(ep[:, 1].mean())
                ew = float(np.linalg.norm(ep[0] - ep[1]))
                eh = float(np.linalg.norm(ep[2] - ep[3]))
                r = max(2.0, min(ew * 0.24, max(eh * 0.52, ew * 0.14)))
                circles.append(CirclePrimitive(cx=cx, cy=cy, radius=r, weight=0.95, label=side_name))

        imp_mask = np.maximum(imp_mask, layer)

    blur_k = max(3, int(min(h, w) * 0.024) | 1)
    imp_mask = cv2.GaussianBlur(imp_mask, (blur_k, blur_k), 0)
    reg_k = max(5, int(min(h, w) * 0.055) | 1)
    face_region = cv2.GaussianBlur(face_region, (reg_k, reg_k), 0)
    return np.clip(imp_mask, 0.0, 1.0), np.clip(face_region, 0.0, 1.0), circles, curves


def _try_mediapipe_landmarker(rgb: np.ndarray) -> Tuple[List[np.ndarray], str]:
    """Try MediaPipe Tasks FaceLandmarker (modern 2025/2026 API), then legacy FaceMesh."""
    h, w = rgb.shape[:2]

    # 1) Modern MediaPipe Tasks API (478 landmarks incl. irises)
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        model_path = _ensure_landmarker_model()
        if model_path is not None:
            model_bytes = model_path.read_bytes()
            base_opt = mp_python.BaseOptions(model_asset_buffer=model_bytes)
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=base_opt,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=4,
                min_face_detection_confidence=0.28,
                min_face_presence_confidence=0.28,
            )
            with mp_vision.FaceLandmarker.create_from_options(opts) as detector:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                res = detector.detect(mp_img)

                # Retry on contrast-enhanced image if first pass found 0 faces (handles dark/artistic lighting)
                if not res.face_landmarks:
                    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
                    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
                    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
                    rgb_eq = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
                    mp_img2 = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_eq))
                    res = detector.detect(mp_img2)

                if res.face_landmarks:
                    faces = [
                        np.array([(lm.x * w, lm.y * h) for lm in fl], dtype=np.float32)
                        for fl in res.face_landmarks
                    ]
                    return faces, f"MediaPipe FaceLandmarker (478 pts, {len(faces)} face{'s' if len(faces)>1 else ''})"
    except Exception:
        pass

    # 2) Legacy MediaPipe FaceMesh fallback
    try:
        import mediapipe as mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            with mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, max_num_faces=4, refine_landmarks=True, min_detection_confidence=0.30
            ) as mesh:
                res = mesh.process(rgb)
                if res.multi_face_landmarks:
                    faces = [
                        np.array([(lm.x * w, lm.y * h) for lm in fl.landmark], dtype=np.float32)
                        for fl in res.multi_face_landmarks
                    ]
                    return faces, f"MediaPipe FaceMesh ({len(faces[0])} pts, {len(faces)} face{'s' if len(faces)>1 else ''})"
    except Exception:
        pass

    return [], ""


def _opencv_fallback_geometry(gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[CirclePrimitive], List[CurvePrimitive], bool, str]:
    """OpenCV multi-pose Haar + Hough iris/circle fallback for offline or non-face images."""
    h, w = gray.shape
    mask = np.zeros((h, w), dtype=np.float32)
    face_region = np.zeros((h, w), dtype=np.float32)
    circles: List[CirclePrimitive] = []
    curves: List[CurvePrimitive] = []

    cascade_dir = getattr(cv2.data, "haarcascades", "")
    eq = cv2.equalizeHist(gray)
    min_sz = (max(24, min(h, w) // 14), max(24, min(h, w) // 14))
    boxes: List[Tuple[int, int, int, int]] = []

    if cascade_dir and os.path.isdir(cascade_dir):
        for xml_name in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"):
            xp = os.path.join(cascade_dir, xml_name)
            if os.path.isfile(xp):
                found = cv2.CascadeClassifier(xp).detectMultiScale(eq, 1.08, 4, minSize=min_sz)
                if len(found) > 0:
                    boxes.extend([(int(x), int(y), int(bw), int(bh)) for (x, y, bw, bh) in found])
                    break

        prof_path = os.path.join(cascade_dir, "haarcascade_profileface.xml")
        if os.path.isfile(prof_path):
            prof = cv2.CascadeClassifier(prof_path)
            for (x, y, bw, bh) in prof.detectMultiScale(eq, 1.08, 4, minSize=min_sz):
                boxes.append((int(x), int(y), int(bw), int(bh)))
            for (x, y, bw, bh) in prof.detectMultiScale(cv2.flip(eq, 1), 1.08, 4, minSize=min_sz):
                boxes.append((w - int(x) - int(bw), int(y), int(bw), int(bh)))

    eye_clf = None
    eye_path = os.path.join(cascade_dir, "haarcascade_eye.xml") if cascade_dir else ""
    if eye_path and os.path.isfile(eye_path):
        eye_clf = cv2.CascadeClassifier(eye_path)

    if boxes:
        for (x, y, bw, bh) in boxes:
            cx, cy = x + bw // 2, y + bh // 2
            cv2.ellipse(mask, (cx, cy), (int(bw * 0.50), int(bh * 0.58)), 0, 0, 360, 0.58, -1)
            cv2.ellipse(face_region, (cx, cy), (int(bw * 0.54), int(bh * 0.62)), 0, 0, 360, 1.0, -1)
            # Elliptical jawline approximation curve
            ang = np.linspace(0, 2 * math.pi, 48, endpoint=False)
            oval = np.stack([cx + bw * 0.46 * np.cos(ang), cy + bh * 0.54 * np.sin(ang)], axis=1).astype(np.float32)
            curves.append(CurvePrimitive(points=oval, weight=0.65, closed=True, label="face_oval"))

            if eye_clf is not None:
                ry0, ry1 = max(0, y), min(h, y + int(bh * 0.60))
                rx0, rx1 = max(0, x), min(w, x + bw)
                roi = eq[ry0:ry1, rx0:rx1]
                if roi.size > 0:
                    eyes = eye_clf.detectMultiScale(roi, 1.08, 5, minSize=(max(10, bw // 10), max(10, bh // 10)))
                    for (ex, ey, ew, eh) in eyes[:2]:
                        ecx = rx0 + ex + ew * 0.5
                        ecy = ry0 + ey + eh * 0.5
                        er = max(2.5, min(ew, eh) * 0.28)
                        circles.append(CirclePrimitive(cx=float(ecx), cy=float(ecy), radius=float(er), weight=0.95, label="iris"))
                        cv2.circle(mask, (int(ecx), int(ecy)), int(er * 2), 1.0, -1)

        bk = max(5, int(min(h, w) * 0.045) | 1)
        return (
            np.clip(cv2.GaussianBlur(mask, (bk, bk), 0), 0.0, 1.0),
            np.clip(cv2.GaussianBlur(face_region, (bk, bk), 0), 0.0, 1.0),
            circles, curves, True, f"OpenCV Multi-Pose ({len(boxes)} ROI) + XDoG",
        )

    return mask, face_region, circles, curves, False, "Universal XDoG + Structure Tensor"


def analyze_face_structure(rgb: np.ndarray) -> FaceGuidanceResult:
    """Full geometric face & contour analysis (MediaPipe 478 -> OpenCV -> Universal)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lo, hi = np.percentile(gray, (1.0, 99.2))
    base = np.clip((gray.astype(np.float32) - lo) * (255.0 / max(1.0, hi - lo)), 0, 255).astype(np.uint8) if (hi - lo > 18) else gray
    gray_f = base.astype(np.float32) / 255.0

    coherence = _compute_structure_tensor_coherence(gray_f)
    xdog = _compute_xdog_contours(gray_f)
    universal_map = np.clip(0.55 * coherence + 0.55 * xdog, 0.0, 1.0)

    h, w = gray.shape
    faces_pts, mp_info = _try_mediapipe_landmarker(rgb)
    if faces_pts:
        face_mask, face_region, circles, curves = _extract_primitives_from_landmarks(faces_pts, h, w)
        face_detected = True
        num_faces = len(faces_pts)
        detector_info = mp_info
    else:
        face_mask, face_region, circles, curves, face_detected, detector_info = _opencv_fallback_geometry(base)
        num_faces = 1 if face_detected else 0

    if face_detected:
        importance = np.clip(0.36 * universal_map + 0.52 * face_mask + 0.36 * (face_mask * xdog), 0.0, 1.0)
    else:
        importance = universal_map

    # Adaptive contrast & gentle contour engraving
    clahe = cv2.createCLAHE(clipLimit=2.3, tileGridSize=(8, 8))
    cl = clahe.apply(base).astype(np.float32)
    bilateral = cv2.bilateralFilter(base, d=5, sigmaColor=24, sigmaSpace=24).astype(np.float32)
    local_detail = 0.52 * base.astype(np.float32) + 0.48 * cl
    crisp = np.clip(1.42 * local_detail - 0.42 * cv2.GaussianBlur(local_detail, (0, 0), 1.0), 0.0, 255.0)
    blend_w = np.clip(0.35 + 0.65 * importance, 0.0, 1.0)
    enhanced = bilateral * (1.0 - blend_w) + crisp * blend_w
    enhanced = np.clip(enhanced - (importance * xdog) * 14.0, 0.0, 255.0).astype(np.uint8)

    return FaceGuidanceResult(
        structural_gray=enhanced,
        importance_map=importance.astype(np.float32),
        xdog_lines=xdog,
        face_region_mask=face_region.astype(np.float32),
        circles=circles,
        curves=curves,
        face_detected=face_detected,
        num_faces=num_faces,
        detector_info=detector_info,
    )