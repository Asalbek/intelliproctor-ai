import cv2
import time
from collections import deque
from ultralytics import YOLO

from models.proctoring_cnn import load_custom_model
from src.vision_utils import (
    crop_aspect_preserved,
    estimate_pupil_gaze,
    face_cascade,
    predict_crop,
    profile_cascade,
)

# -------------------------------------------------------------------------
# 1. Hardware Acceleration & Model Loading
# -------------------------------------------------------------------------
try:
    custom_model, device = load_custom_model("model_best.pth")
    print(f"[Proctoring AI] Execution Hardware: {device}")
    print("[Proctoring AI] Core PyTorch model (model_best.pth) loaded.")
except Exception as e:
    print(f"[Error] Failed to load model weights: {e}")
    exit(1)

# Secondary Disclosed Localizer for Handheld Hardware & Background Person Localization
yolo_detector = YOLO('yolov8n.pt')

# -------------------------------------------------------------------------
# 4. Live Multi-Mode Exam Proctoring Loop
# -------------------------------------------------------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("[Error] No active camera detected.")
        exit(1)

current_mode = "CLASSROOM"  # 'CLASSROOM' or 'REMOTE'
enable_yolo = True           # Toggle with key 'y'

smoothed_probs = {}
gaze_buffers = {}
total_violations = 0
prev_violation_state = False
last_time = time.time()
fps = 0.0
frame_idx = 0
cached_objects = []
cached_bg_persons = []

print("=" * 75)
print("  INHA UNIVERSITY IN TASHKENT — SMART AI EXAM PROCTORING")
print("  - Clean Individual Object & Face Boxes (No Full-Screen Red Flashing)")
print("  - Core Brain: Custom ProctoringCNNv2 (Hand-coded in PyTorch)")
print("  - Eye Gaze: Mathematical Pupil Centroid Geometry (OpenCV/NumPy)")
print("  Controls:")
print("    [m]: Toggle Classroom <-> Remote Mode")
print("    [y]: Toggle Secondary YOLO On/Off")
print("    [s]: Save Incident Screenshot  |  [q]: Quit Monitoring")
print("=" * 75)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_idx += 1

    curr_time = time.time()
    fps = 0.85 * fps + 0.15 * (1.0 / max(curr_time - last_time, 1e-5))
    last_time = curr_time

    # ---------------------------------------------------------------------
    # A. Secondary Hardware & Background Person Localization (Minimal YOLO)
    # ---------------------------------------------------------------------
    if enable_yolo and frame_idx % 2 == 0:
        cached_objects = []
        cached_bg_persons = []
        try:
            # Single lightweight pass: handheld phones + background people missed by Haar
            res = yolo_detector(frame, verbose=False, conf=0.20)[0]
            for box in res.boxes:
                cname = yolo_detector.names[int(box.cls[0].item())]
                conf = box.conf[0].item()
                bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
                bw, bh = bx2 - bx1, by2 - by1
                if cname in ['cell phone', 'remote']:
                    if bw > 35 and bh > 45 and (bw < w * 0.75 and bh < h * 0.75):
                        cached_objects.append(("PHONE", conf, bx1, by1, bx2, by2))
                elif cname == 'person' and conf >= 0.55:
                    if bw >= 75 and bh >= 75:
                        cached_bg_persons.append((bx1, by1, bx2, by2))
        except Exception:
            pass
    elif not enable_yolo:
        cached_objects = []
        cached_bg_persons = []

    # ---------------------------------------------------------------------
    # B. Core Student Behavioral Analysis (Primary Frontal + Background)
    # ---------------------------------------------------------------------
    # 1. Primary frontal faces (untouched thresholds for main student accuracy)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.18, minNeighbors=7, minSize=(100, 100))
    all_faces = sorted(list(faces), key=lambda f: f[2] * f[3], reverse=True)

    # Build unified student list: (fx, fy, fw, fh, is_background)
    student_targets = [(int(fx), int(fy), int(fw), int(fh), False) for (fx, fy, fw, fh) in all_faces]

    def overlaps_existing(cx, cy, targets):
        for (tx, ty, tw, th, _) in targets:
            if tx - 30 <= cx <= tx + tw + 30 and ty - 30 <= cy <= ty + th + 30:
                return True
        return False

    # 2. Pure OpenCV profile face detector for side-turned classroom students (works even with YOLO OFF)
    prof_faces = profile_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=6, minSize=(65, 65))
    for (px, py, pw, ph) in prof_faces:
        if not overlaps_existing(int(px + pw // 2), int(py + ph // 2), student_targets):
            student_targets.append((int(px), int(py), int(pw), int(ph), True))

    # 3. Minimal YOLO person head-crops for seated/turned background students missed by Haar
    if enable_yolo:
        for (px1, py1, px2, py2) in cached_bg_persons:
            pw, ph = px2 - px1, py2 - py1
            size = min(pw, int(ph * 0.75))
            cx = (px1 + px2) // 2
            hx1 = max(0, cx - size // 2)
            hy1 = max(0, py1)
            # Check if this person already has a Haar face inside their upper body
            already_tracked = False
            for (tx, ty, tw, th, _) in student_targets:
                tcx, tcy = tx + tw // 2, ty + th // 2
                if px1 - 20 <= tcx <= px2 + 20 and py1 - 20 <= tcy <= py2 + 20:
                    already_tracked = True
                    break
            if not already_tracked and size >= 55:
                student_targets.append((hx1, hy1, size, size, True))

    people_count = len(student_targets)
    active_violations = []
    student_evaluations = []
    cheating_students_in_room = 0

    # Flag any detected unauthorized hardware (phones) as an immediate violation
    phone_detected = len(cached_objects) > 0
    for (oname, oconf, ox1, oy1, ox2, oy2) in cached_objects:
        active_violations.append(f"{oname} DETECTED ({oconf*100:.0f}%)")

    if people_count == 0:
        active_violations.append("NO STUDENT AT DESK / HEAD TURNED")
    else:
        for idx, (fx, fy, fw, fh, is_bg) in enumerate(student_targets):
            if not is_bg:
                gaze = estimate_pupil_gaze(gray, fx, fy, fw, fh)
                crop, (ex1, ey1, ex2, ey2) = crop_aspect_preserved(frame, fx, fy, fx + fw, fy + fh, scale=1.4)
            else:
                gaze = "POSTURE"
                crop, (ex1, ey1, ex2, ey2) = crop_aspect_preserved(frame, fx, fy, fx + fw, fy + fh, scale=1.15)

            p_cheat_raw, p_safe_raw = predict_crop(crop, custom_model, device)

            # Exponential Moving Average (EMA) per student
            student_key = f"student_{'bg_' if is_bg else 'fg_'}{idx}"
            if student_key not in smoothed_probs:
                smoothed_probs[student_key] = p_cheat_raw
                gaze_buffers[student_key] = deque(maxlen=8)
            else:
                smoothed_probs[student_key] = 0.80 * smoothed_probs[student_key] + 0.20 * p_cheat_raw

            smooth_cheat = smoothed_probs[student_key]

            if not is_bg:
                gaze_buffers[student_key].append(gaze)
                non_center = [g for g in gaze_buffers[student_key] if g != "CENTER"]
                averted_gaze = len(non_center) >= 5
                gaze_dir = max(set(non_center), key=non_center.count) if averted_gaze else gaze
                student_has_phone = phone_detected and (people_count == 1 or idx == 0)
                is_cheating = (smooth_cheat > 0.50) or averted_gaze or student_has_phone
            else:
                # Background students: custom ProctoringCNNv2 posture check
                # Threshold 0.60 tolerates looking down at notebook/textbook while catching turned heads
                averted_gaze = False
                gaze_dir = gaze
                student_has_phone = False
                is_cheating = smooth_cheat > 0.60

            if averted_gaze:
                active_violations.append(f"STUDENT #{idx+1}: EYE GAZE AVERTED ({gaze_dir})")
            elif is_cheating and not student_has_phone:
                active_violations.append(f"STUDENT #{idx+1}: HEAD TURNED / PEEKING")

            if is_cheating:
                cheating_students_in_room += 1
                disp_conf = max(smooth_cheat, 0.90 if student_has_phone else 0.85)
                status_tag = f"CHEATING ({disp_conf*100:.0f}%)"
            else:
                disp_conf = 1.0 - smooth_cheat
                status_tag = f"FOCUSED ({disp_conf*100:.0f}%)"

            label = f"Student #{idx+1}" if (people_count > 1 or current_mode == "CLASSROOM") else "Student"
            student_evaluations.append((ex1, ey1, ex2, ey2, is_cheating, status_tag, label, gaze))

        # Mode Specific Rule Logic
        if current_mode == "REMOTE":
            if people_count > 1:
                active_violations.append(f"UNAUTHORIZED PERSON IN ROOM ({people_count} DETECTED)")
        else:
            if cheating_students_in_room > 0 and len(active_violations) == 0:
                active_violations.append(f"{cheating_students_in_room} STUDENT(S) PEEKING / CHEATING")

    # Incident Logging
    is_violation = len(active_violations) > 0 or cheating_students_in_room > 0
    if is_violation and not prev_violation_state:
        total_violations += 1
        prev_violation_state = True
    elif not is_violation:
        prev_violation_state = False

    # ---------------------------------------------------------------------
    # C. Draw Visual HUD & Clean Bounding Boxes (NO Full-Screen Red Flashing!)
    # ---------------------------------------------------------------------
    # 1. Draw Physical Objects with their OWN individual red box
    for (oname, oconf, ox1, oy1, ox2, oy2) in cached_objects:
        cv2.rectangle(frame, (ox1, oy1), (ox2, oy2), (0, 0, 255), 2)
        cv2.rectangle(frame, (ox1, oy1 - 22), (ox2, oy1), (0, 0, 255), -1)
        cv2.putText(frame, f"{oname} ({oconf*100:.0f}%)", (ox1 + 4, oy1 - 6),
                    cv2.FONT_HERSHEY_DUPLEX, 0.48, (255, 255, 255), 1)

    # 2. Draw Students with their OWN individual green/red box
    for (bx1, by1, bx2, by2, is_c, status_tag, label, gaze) in student_evaluations:
        box_color = (0, 0, 230) if is_c else (0, 220, 0)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), box_color, 2)
        
        banner = f"{label}: {status_tag} [Gaze: {gaze}]"
        cv2.rectangle(frame, (bx1, by1 - 26), (bx2, by1), box_color, -1)
        cv2.putText(frame, banner, (bx1 + 6, by1 - 8),
                    cv2.FONT_HERSHEY_DUPLEX, 0.46, (255, 255, 255), 1)

    # 3. Top HUD Banner (Clean header telemetry only)
    hud_color = (0, 0, 230) if is_violation else (0, 210, 0)

    cv2.rectangle(frame, (20, 15), (w - 20, 95), (20, 20, 20), -1)
    cv2.rectangle(frame, (20, 15), (w - 20, 95), hud_color, 2)

    primary_msg = f"[{current_mode} EXAM] " + ("STATUS: ALL STUDENTS COMPLIANT" if not is_violation else f"ALERT: {' | '.join(active_violations[:2])}")
    cv2.putText(frame, primary_msg[:62], (35, 52), cv2.FONT_HERSHEY_DUPLEX, 0.68, hud_color, 2)
    
    yolo_badge = "ON" if enable_yolo else "OFF (PURE)"
    cv2.putText(frame, f"Model: ProctoringCNNv2 (PyTorch)  |  YOLO: {yolo_badge}  |  Students: {people_count}  |  FPS: {int(fps)}  |  Incidents: {total_violations}", 
                (35, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (210, 210, 210), 1)

    # Cheating Risk Meter
    risk_bar_w = 150
    risk_x = w - 185
    cv2.rectangle(frame, (risk_x, 35), (risk_x + risk_bar_w, 55), (50, 50, 50), -1)
    risk_pct = 1.0 if is_violation else 0.0
    cv2.rectangle(frame, (risk_x, 35), (risk_x + int(risk_bar_w * risk_pct), 55), hud_color, -1)
    cv2.putText(frame, f"Cheating Risk: {int(risk_pct*100)}%", (risk_x, 75), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (200, 200, 200), 1)

    # Bottom Instructions Bar
    cv2.rectangle(frame, (20, h - 45), (w - 20, h - 15), (20, 20, 20), -1)
    cv2.putText(frame, "Controls: [m] Mode  |  [y] Toggle YOLO On/Off  |  [s] Snapshot  |  [q] Quit", 
                (35, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 180, 180), 1)

    cv2.imshow("IUT AI Fall 2026 — End-to-End Proctoring System", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('m'):
        current_mode = "REMOTE" if current_mode == "CLASSROOM" else "CLASSROOM"
        print(f"[Proctoring AI] Mode toggled: {current_mode} EXAM")
    elif key == ord('y'):
        enable_yolo = not enable_yolo
        print(f"[Proctoring AI] Secondary YOLO Sensor toggled: {'ENABLED' if enable_yolo else 'DISABLED (Pure Mode)'}")
    elif key == ord('s'):
        snap_name = f"incident_{int(time.time())}.jpg"
        cv2.imwrite(snap_name, frame)
        print(f"[Snapshot] Exam incident saved as '{snap_name}'")

cap.release()
cv2.destroyAllWindows()
print("[Proctoring AI] Session ended.")
