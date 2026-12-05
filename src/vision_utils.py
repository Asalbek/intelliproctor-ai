import cv2
import numpy as np
import torch
from PIL import Image

from src.data_pipeline import get_eval_transforms

# Pure OpenCV Haar cascades for frontal faces, side profiles, and eye sockets
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_profileface.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

_eval_transforms = get_eval_transforms(128)


def crop_aspect_preserved(img, bx1: int, by1: int, bx2: int, by2: int, scale: float = 1.4):
    """Square-padded crop preventing geometry distortion at varying distances."""
    h, w, _ = img.shape
    cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
    size = int(max(bx2 - bx1, by2 - by1) * scale)
    x1, y1 = cx - size // 2, cy - int(size * 0.45)
    x2, y2 = x1 + size, y1 + size

    pad_top = max(0, -y1)
    pad_bottom = max(0, y2 - h)
    pad_left = max(0, -x1)
    pad_right = max(0, x2 - w)

    crop = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
        crop = cv2.copyMakeBorder(
            crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=[0, 0, 0]
        )
    return crop, (max(0, x1), max(0, y1), min(w, x2), min(h, y2))


def predict_crop(crop_bgr, model, device: torch.device):
    """Run pure PyTorch inference on ProctoringCNNv2 and return (p_cheat, p_focused)."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    tensor = _eval_transforms(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
    return probs[0].item(), probs[1].item()


def estimate_pupil_gaze(gray_img, fx: int, fy: int, fw: int, fh: int) -> str:
    """
    Mathematical Pupil Centroid Tracker (Zero external ML models).
    Uses Haar eye cascades + smoothed dark-mass centroid moments (robust to blinks/glare).
    """
    face_roi = gray_img[fy + int(fh * 0.18):fy + int(fh * 0.55), fx:fx + fw]
    detected_eyes = eye_cascade.detectMultiScale(face_roi, scaleFactor=1.12, minNeighbors=4, minSize=(22, 22))

    ratios = []
    if len(detected_eyes) >= 2:
        sorted_eyes = sorted(detected_eyes, key=lambda e: e[0])[:2]
        for (ex, ey, ew, eh) in sorted_eyes:
            strip = face_roi[ey + int(eh * 0.35):ey + int(eh * 0.72), ex + int(ew * 0.15):ex + int(ew * 0.85)]
            if strip.shape[0] > 4 and strip.shape[1] > 8:
                blur = cv2.GaussianBlur(strip, (5, 5), 0)
                th = np.percentile(blur, 20)
                _, thresh = cv2.threshold(blur, th, 255, cv2.THRESH_BINARY_INV)
                m = cv2.moments(thresh)
                if m["m00"] > 0:
                    ratios.append((m["m10"] / m["m00"]) / strip.shape[1])

    if len(ratios) < 2:
        ratios = []
        ey1, ey2 = fy + int(fh * 0.34), fy + int(fh * 0.45)
        sockets = [
            (fx + int(fw * 0.20), fx + int(fw * 0.40)),
            (fx + int(fw * 0.60), fx + int(fw * 0.80)),
        ]
        for (x1, x2) in sockets:
            socket_roi = gray_img[ey1:ey2, x1:x2]
            if socket_roi.shape[0] > 4 and socket_roi.shape[1] > 8:
                blur = cv2.GaussianBlur(socket_roi, (5, 5), 0)
                th = np.percentile(blur, 18)
                _, thresh = cv2.threshold(blur, th, 255, cv2.THRESH_BINARY_INV)
                m = cv2.moments(thresh)
                if m["m00"] > 0:
                    ratios.append((m["m10"] / m["m00"]) / socket_roi.shape[1])

    if len(ratios) == 2:
        avg_ratio = (ratios[0] + ratios[1]) / 2.0
        if avg_ratio < 0.38 and max(ratios) < 0.48:
            return "LOOKING LEFT"
        if avg_ratio > 0.62 and min(ratios) > 0.52:
            return "LOOKING RIGHT"
    elif len(ratios) == 1:
        if ratios[0] < 0.36:
            return "LOOKING LEFT"
        if ratios[0] > 0.64:
            return "LOOKING RIGHT"

    return "CENTER"
