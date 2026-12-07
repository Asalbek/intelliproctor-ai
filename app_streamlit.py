import streamlit as st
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

st.set_page_config(
    page_title="AI Exam Proctoring System",
    page_icon="🎓",
    layout="wide"
)

@st.cache_resource
def load_models():
    model, device = load_custom_model("model_best.pth")
    yolo = YOLO('yolov8n.pt')
    return model, yolo, device

model, yolo_detector, device = load_models()

st.title("🎓 INHA University in Tashkent — AI Exam Proctoring System")
st.markdown("**Team Final Project — Artificial Intelligence (Fall 2026)** | *Dr. Oybek Eraliev & Jasurbek Mamurov*")

col1, col2 = st.columns([2, 1])

with col2:
    st.subheader("⚙️ System Configuration")
    exam_mode = st.radio("Proctoring Environment:", ["Classroom Exam (Multi-Student)", "Remote Exam (Single Student)"])
    is_classroom = "Classroom" in exam_mode
    enable_yolo = st.checkbox("Enable Secondary YOLO Hardware Sensor (Phone)", value=True)
    
    st.markdown("---")
    st.subheader("📊 Live Telemetry & Status")
    status_placeholder = st.empty()
    metric_col1, metric_col2 = st.columns(2)
    conf_metric = metric_col1.empty()
    fps_metric = metric_col2.empty()
    st.markdown("---")
    st.markdown("### Cheating Probability")
    prob_bar = st.progress(0)
    st.markdown("---")
    st.info(
        "💡 **Clean Detection:**\n"
        "- **Independent Boxes**: Electronic items boxed individually without red border.\n"
        "- **Ghost Face Filter**: Strict parameters eliminate false detections on glass walls.\n"
        "- **High-Accuracy Gaze**: Pupil ratio detects lateral glances reliably."
    )

with col1:
    st.subheader("📹 Live Camera Stream")
    run_cam = st.toggle("Start Live Webcam Monitoring", value=True)
    frame_placeholder = st.empty()

if run_cam:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = cv2.VideoCapture(1)

    prev_time = time.time()
    smoothed_cheat = 0.0
    bg_smoothed = {}
    gaze_buf = deque(maxlen=8)
    frame_idx = 0
    cached_objects = []
    cached_bg_persons = []

    while run_cam and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to read from camera.")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frame_idx += 1

        active_violations = []

        # Single minimal YOLO pass: handheld phones + background people missed by Haar
        if enable_yolo and frame_idx % 2 == 0:
            cached_objects = []
            cached_bg_persons = []
            try:
                res = yolo_detector(frame, verbose=False, conf=0.20)[0]
                for box in res.boxes:
                    cname = yolo_detector.names[int(box.cls[0].item())]
                    conf = box.conf[0].item()
                    bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
                    bw, bh = bx2 - bx1, by2 - by1
                    if cname in ['cell phone', 'remote']:
                        if bw > 35 and bh > 45 and (bw < w * 0.75 and bh < h * 0.75):
                            cached_objects.append(("PHONE", conf, bx1, by1, bx2, by2))
                    elif cname == 'person' and conf >= 0.55 and bw >= 75 and bh >= 75:
                        cached_bg_persons.append((bx1, by1, bx2, by2))
            except Exception:
                pass
        elif not enable_yolo:
            cached_objects = []
            cached_bg_persons = []

        phone_detected = len(cached_objects) > 0
        for (oname, oconf, ox1, oy1, ox2, oy2) in cached_objects:
            active_violations.append(f"{oname} DETECTED ({oconf*100:.0f}%)")

        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.18, minNeighbors=7, minSize=(100, 100))
        all_faces = sorted(list(faces), key=lambda f: f[2] * f[3], reverse=True)
        student_targets = [(int(fx), int(fy), int(fw), int(fh), False) for (fx, fy, fw, fh) in all_faces]

        prof_faces = profile_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=6, minSize=(65, 65))
        for (px, py, pw, ph) in prof_faces:
            cx, cy = int(px + pw // 2), int(py + ph // 2)
            if not any(tx - 30 <= cx <= tx + tw + 30 and ty - 30 <= cy <= ty + th + 30 for (tx, ty, tw, th, _) in student_targets):
                student_targets.append((int(px), int(py), int(pw), int(ph), True))

        if enable_yolo:
            for (px1, py1, px2, py2) in cached_bg_persons:
                pw, ph = px2 - px1, py2 - py1
                size = min(pw, int(ph * 0.75))
                cx = (px1 + px2) // 2
                hx1, hy1 = max(0, cx - size // 2), max(0, py1)
                already_tracked = any(px1 - 20 <= tx + tw // 2 <= px2 + 20 and py1 - 20 <= ty + th // 2 <= py2 + 20 for (tx, ty, tw, th, _) in student_targets)
                if not already_tracked and size >= 55:
                    student_targets.append((hx1, hy1, size, size, True))

        people_count = len(student_targets)
        person_evals = []
        cheating_count = 0

        if people_count == 0:
            active_violations.append("NO STUDENT AT DESK / HEAD TURNED")
            prob_cheating = 0.90
        else:
            for idx, (fx, fy, fw, fh, is_bg) in enumerate(student_targets):
                if not is_bg:
                    gaze = estimate_pupil_gaze(gray, fx, fy, fw, fh)
                    crop, (ex1, ey1, ex2, ey2) = crop_aspect_preserved(frame, fx, fy, fx + fw, fy + fh, scale=1.4)
                else:
                    gaze = "POSTURE"
                    crop, (ex1, ey1, ex2, ey2) = crop_aspect_preserved(frame, fx, fy, fx + fw, fy + fh, scale=1.15)

                p_c, p_s = predict_crop(crop, model, device)

                if not is_bg:
                    smoothed_cheat = 0.80 * smoothed_cheat + 0.20 * p_c
                    cur_cheat = smoothed_cheat
                    gaze_buf.append(gaze)
                    non_center = [g for g in gaze_buf if g != "CENTER"]
                    averted_gaze = len(non_center) >= 5
                    gaze_dir = max(set(non_center), key=non_center.count) if averted_gaze else gaze
                    student_has_phone = phone_detected and (people_count == 1 or idx == 0)
                    is_c = (cur_cheat > 0.50) or averted_gaze or student_has_phone
                else:
                    bkey = f"bg_{idx}"
                    bg_smoothed[bkey] = p_c if bkey not in bg_smoothed else (0.80 * bg_smoothed[bkey] + 0.20 * p_c)
                    cur_cheat = bg_smoothed[bkey]
                    averted_gaze = False
                    gaze_dir = gaze
                    student_has_phone = False
                    is_c = cur_cheat > 0.60

                if averted_gaze:
                    active_violations.append(f"STUDENT #{idx+1}: EYE GAZE AVERTED ({gaze_dir})")
                elif is_c and not student_has_phone:
                    active_violations.append(f"STUDENT #{idx+1}: HEAD TURNED / PEEKING")

                if is_c:
                    cheating_count += 1
                    disp_c = max(cur_cheat, 0.90 if student_has_phone else 0.85)
                    status_tag = f"CHEATING ({disp_c*100:.0f}%)"
                else:
                    status_tag = f"FOCUSED ({(1.0 - cur_cheat)*100:.0f}%)"

                label = f"Student #{idx+1}" if (people_count > 1 or is_classroom) else "Student"
                person_evals.append((ex1, ey1, ex2, ey2, is_c, status_tag, label, gaze))

            if is_classroom:
                if cheating_count > 0:
                    prob_cheating = 0.92
                else:
                    prob_cheating = 0.05
            else:
                if people_count > 1:
                    active_violations.append(f"UNAUTHORIZED PERSON IN ROOM ({people_count} DETECTED)")
                    prob_cheating = 0.95
                elif cheating_count > 0:
                    prob_cheating = 0.88
                else:
                    prob_cheating = 0.05

        curr_time = time.time()
        fps = 1.0 / max(curr_time - prev_time, 1e-5)
        prev_time = curr_time

        is_cheating = len(active_violations) > 0 or prob_cheating > 0.50
        conf = prob_cheating if is_cheating else (1.0 - prob_cheating)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        for (oname, oconf, ox1, oy1, ox2, oy2) in cached_objects:
            cv2.rectangle(rgb_frame, (ox1, oy1), (ox2, oy2), (255, 0, 0), 2)
            cv2.putText(rgb_frame, f"{oname} ({oconf*100:.0f}%)", (ox1, max(20, oy1 - 6)), cv2.FONT_HERSHEY_DUPLEX, 0.50, (255, 0, 0), 1)

        for (bx1, by1, bx2, by2, is_c, status_tag, label, gaze) in person_evals:
            box_color = (220, 0, 0) if is_c else (0, 220, 0)
            cv2.rectangle(rgb_frame, (bx1, by1), (bx2, by2), box_color, 2)
            tag = f"{label}: {status_tag} [Gaze: {gaze}]"
            cv2.putText(rgb_frame, tag, (bx1, max(24, by1 - 8)), cv2.FONT_HERSHEY_DUPLEX, 0.50, box_color, 2)

        if is_cheating:
            status_placeholder.error(f"🚨 **ALERT: {' | '.join(active_violations[:2])}** ({conf*100:.1f}%)")
        else:
            status_placeholder.success(f"🟢 **STATUS: ALL STUDENTS COMPLIANT** ({conf*100:.1f}%)")

        conf_metric.metric("Confidence", f"{conf*100:.1f}%")
        fps_metric.metric("Live FPS", f"{int(fps)}")
        prob_bar.progress(min(max(prob_cheating, 0.0), 1.0))

        frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)
        time.sleep(0.02)

    cap.release()
else:
    st.write("Camera paused. Toggle switch above to resume live monitoring.")
