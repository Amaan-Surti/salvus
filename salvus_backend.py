"""
Salvus Backend API — Flask + Flask-SocketIO
Wraps all detection engines from the Streamlit app and exposes them over
REST (image/video upload) and WebSocket (webcam streaming).
"""

import eventlet
eventlet.monkey_patch()

import cv2
import mediapipe as mp
import numpy as np
import tempfile
import os
import sys
import time
import math
import json
import base64
import threading
import uuid
from datetime import datetime
from typing import Dict, List, Optional
from flask import Flask, request, jsonify
from flask_socketio import SocketIO, emit
from flask_cors import CORS
from ultralytics import YOLO

# ── Import project modules ────────────────────────────────────────────
from yolo_pose import process_frame_with_yolo

try:
    from integrated_monitor import IntegratedMonitor
    _INTEGRATED_MONITOR_AVAILABLE = True
except ImportError:
    _INTEGRATED_MONITOR_AVAILABLE = False

# ── Flask + SocketIO setup ────────────────────────────────────────────
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet",
                    ping_timeout=60, ping_interval=25,
                    max_http_buffer_size=50 * 1024 * 1024)

# ── Engine constants ──────────────────────────────────────────────────
ENGINE_MEDIAPIPE = "MediaPipe Pose"
ENGINE_YOLO_POSE = "YOLOv8-Pose (Ultralytics)"
ENGINE_YOLO_WEAPON = "YOLO Weapon (best.pt)"
ENGINE_YOLO_FIRE = "YOLO Fire (fire.pt)"
ENGINE_YOLO_ALL = "All Models (Weapon + Fire + YOLOv8-Pose)"

OBJECT_MODEL_PATHS = {
    ENGINE_YOLO_WEAPON: os.path.join("models", "best.pt"),
    ENGINE_YOLO_FIRE: os.path.join("models", "fire.pt"),
}

# ── Model cache ───────────────────────────────────────────────────────
_model_cache: Dict[str, YOLO] = {}

def get_model(path: str) -> Optional[YOLO]:
    if path not in _model_cache:
        if not os.path.exists(path):
            return None
        try:
            _model_cache[path] = YOLO(path)
        except Exception as e:
            print(f"Failed to load model {path}: {e}")
            return None
    return _model_cache[path]

# ── MediaPipe init ────────────────────────────────────────────────────
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def _new_pose():
    return mp_pose.Pose(model_complexity=0, smooth_landmarks=True,
                        min_detection_confidence=0.5, min_tracking_confidence=0.5)

def _new_hands():
    return mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# ── MediaPipe detection helpers (from v2.py) ──────────────────────────
def is_danger_gesture(landmarks):
    try:
        nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
        left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
        right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
        left_elbow = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value]
        right_elbow = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value]
        if not all(lm.visibility > 0.5 for lm in [nose, left_wrist, right_wrist, left_elbow, right_elbow]):
            return False
        wrists_are_high = (left_wrist.y < nose.y and right_wrist.y < nose.y)
        cross_sign = (left_wrist.x - right_wrist.x) * (left_elbow.x - right_elbow.x) < 0
        wrists_close = abs(left_wrist.x - right_wrist.x) < 0.08
        return wrists_are_high and (cross_sign or wrists_close)
    except (IndexError, AttributeError):
        return False

def detect_asl_help(hand_landmarks):
    for hand_landmark in hand_landmarks:
        thumb_tip = hand_landmark.landmark[mp_hands.HandLandmark.THUMB_TIP]
        thumb_ip = hand_landmark.landmark[mp_hands.HandLandmark.THUMB_IP]
        index_finger_tip = hand_landmark.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
        index_finger_pip = hand_landmark.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
        middle_finger_tip = hand_landmark.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
        middle_finger_pip = hand_landmark.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
        ring_finger_tip = hand_landmark.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
        ring_finger_pip = hand_landmark.landmark[mp_hands.HandLandmark.RING_FINGER_PIP]
        pinky_tip = hand_landmark.landmark[mp_hands.HandLandmark.PINKY_TIP]
        pinky_pip = hand_landmark.landmark[mp_hands.HandLandmark.PINKY_PIP]
        if (thumb_tip.y < thumb_ip.y and
            index_finger_tip.y > index_finger_pip.y and
            middle_finger_tip.y > middle_finger_pip.y and
            ring_finger_tip.y > ring_finger_pip.y and
            pinky_tip.y > pinky_pip.y):
            return True
    return False

# ── MediaPipe frame processor ────────────────────────────────────────
def process_frame_mediapipe(image, state, source_mode, video_fps):
    """Process a single frame with MediaPipe for fall + help detection.
    Uses per-stream state dict instead of globals."""
    image_bgr = image.copy()
    h, w = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    pose_inst = state.get('_pose')
    hands_inst = state.get('_hands')
    if pose_inst is None:
        pose_inst = _new_pose()
        state['_pose'] = pose_inst
    if hands_inst is None:
        hands_inst = _new_hands()
        state['_hands'] = hands_inst

    pose_results = pose_inst.process(image_rgb)
    hand_results = hands_inst.process(image_rgb)

    alerts = []
    now = time.time()
    status_text = "Monitoring..."

    if pose_results.pose_landmarks:
        mp_drawing.draw_landmarks(image_bgr, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        l_sh = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]
        r_sh = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        l_hip = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP]
        r_hip = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP]
        sh_cx = (l_sh.x + r_sh.x) / 2.0
        sh_cy = (l_sh.y + r_sh.y) / 2.0
        hip_cx = (l_hip.x + r_hip.x) / 2.0
        hip_cy = (l_hip.y + r_hip.y) / 2.0
        dx = (hip_cx - sh_cx)
        dy = (hip_cy - sh_cy)
        angle_with_vertical_deg = abs(math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6)))
        is_horizontal = angle_with_vertical_deg > 45.0

        prev_hip_y = state.get('prev_hip_y')
        prev_time_val = state.get('prev_time')
        vertical_speed = 0.0
        if prev_hip_y is not None:
            if source_mode == "video" and video_fps and video_fps > 0:
                dt = 1.0 / float(video_fps)
            else:
                dt = max(1e-3, now - (prev_time_val if prev_time_val is not None else now))
            vertical_speed = (hip_cy - prev_hip_y) / dt
        state['prev_hip_y'] = hip_cy
        if source_mode != "video":
            state['prev_time'] = now

        falling_suspected_time = state.get('falling_suspected_time')
        horizontal_start_time = state.get('horizontal_start_time')
        fall_alert_cooldown_until = state.get('fall_alert_cooldown_until', 0.0)

        if vertical_speed > 0.9 or (falling_suspected_time is None and prev_hip_y is not None and hip_cy - sh_cy > 0.35):
            if falling_suspected_time is None:
                falling_suspected_time = now
        if is_horizontal:
            if horizontal_start_time is None:
                horizontal_start_time = now
        else:
            horizontal_start_time = None
        if (falling_suspected_time is not None and (now - falling_suspected_time) <= 1.5 and
            horizontal_start_time is not None and (now - horizontal_start_time) >= 0.5 and
            now >= fall_alert_cooldown_until):
            alerts.append("FALL ALERT!")
            cv2.putText(image_bgr, "FALL ALERT!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            fall_alert_cooldown_until = now + 3.0
            falling_suspected_time = None
            horizontal_start_time = None

        state['falling_suspected_time'] = falling_suspected_time
        state['horizontal_start_time'] = horizontal_start_time
        state['fall_alert_cooldown_until'] = fall_alert_cooldown_until

        # Help gesture
        gesture_detected_once = state.get('gesture_detected_once', False)
        first_gesture_timestamp = state.get('first_gesture_timestamp')
        last_gesture_state = state.get('last_gesture_state', False)
        gesture_active_now = is_danger_gesture(pose_results.pose_landmarks.landmark)

        if not gesture_detected_once:
            if gesture_active_now:
                gesture_detected_once = True
                first_gesture_timestamp = now
                last_gesture_state = True
                status_text = "First cross-hands detected."
        else:
            if now - first_gesture_timestamp > 5.0:
                gesture_detected_once = False
                first_gesture_timestamp = None
                last_gesture_state = False
                status_text = "Help sequence timed out."
            else:
                if last_gesture_state and not gesture_active_now:
                    last_gesture_state = False
                elif not last_gesture_state and gesture_active_now:
                    alerts.append("HELP ALERT!")
                    cv2.putText(image_bgr, "HELP ALERT!", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)
                    gesture_detected_once = False
                    first_gesture_timestamp = None
                    last_gesture_state = False

        state['gesture_detected_once'] = gesture_detected_once
        state['first_gesture_timestamp'] = first_gesture_timestamp
        state['last_gesture_state'] = last_gesture_state

        indicator_color = (0, 255, 0)
        if gesture_detected_once:
            indicator_color = (0, 165, 255)
        if any(a.endswith("ALERT!") for a in alerts):
            indicator_color = (0, 0, 255)
        cv2.circle(image_bgr, (w - 30, 30), 15, indicator_color, -1)
        cv2.putText(image_bgr, status_text, (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    if hand_results.multi_hand_landmarks:
        for hl in hand_results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image_bgr, hl, mp_hands.HAND_CONNECTIONS)
        if detect_asl_help(hand_results.multi_hand_landmarks):
            alerts.append("ASL HELP ALERT!")
            cv2.putText(image_bgr, "HELP SIGNAL DETECTED", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(image_bgr, ts, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    return image_bgr, alerts, state

# ── Object detection helper (from v2.py) ──────────────────────────────
def process_frame_with_object_yolo(frame, model, engine_name, conf_thres, iou, base_frame=None):
    results = model(frame, conf=conf_thres, iou=iou, verbose=False)
    if base_frame is None:
        annotated_frame = results[0].plot()
    else:
        annotated_frame = base_frame.copy()
    alerts = []
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return annotated_frame, alerts
    names = model.names
    seen = set()
    alert_prefix = "WEAPON ALERT" if engine_name == ENGINE_YOLO_WEAPON else "FIRE ALERT"
    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else (names[cls_id] if cls_id < len(names) else str(cls_id))
        if base_frame is not None:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            color = (0, 0, 255) if engine_name == ENGINE_YOLO_FIRE else (0, 255, 255)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name} {conf:.2f}"
            (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            ty = max(20, y1 - 8)
            cv2.rectangle(annotated_frame, (x1, max(0, ty - th - bl)), (x1 + tw + 4, ty + bl), color, -1)
            cv2.putText(annotated_frame, label, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        msg = f"{alert_prefix}: {class_name} ({conf:.2f})"
        if msg not in seen:
            seen.add(msg)
            alerts.append(msg)
    return annotated_frame, alerts

def process_frame_with_all_models(frame, state, source_mode, video_fps,
                                   weapon_model, fire_model, conf_thres, iou):
    processed, alerts, state = process_frame_with_yolo(
        frame, state, source_mode, video_fps, conf_thres=conf_thres, iou=iou)
    if weapon_model is not None:
        processed, wa = process_frame_with_object_yolo(frame, weapon_model, ENGINE_YOLO_WEAPON, conf_thres, iou, base_frame=processed)
        alerts.extend(wa)
    if fire_model is not None:
        processed, fa = process_frame_with_object_yolo(frame, fire_model, ENGINE_YOLO_FIRE, conf_thres, iou, base_frame=processed)
        alerts.extend(fa)
    return processed, alerts, state

# ── Unified frame dispatcher ─────────────────────────────────────────
def dispatch_frame(frame, engine, state, source_mode, video_fps, conf, iou):
    weapon_model = get_model(OBJECT_MODEL_PATHS[ENGINE_YOLO_WEAPON])
    fire_model = get_model(OBJECT_MODEL_PATHS[ENGINE_YOLO_FIRE])

    if engine == ENGINE_YOLO_ALL:
        return process_frame_with_all_models(frame, state, source_mode, video_fps,
                                              weapon_model, fire_model, conf, iou)
    elif engine == ENGINE_YOLO_POSE:
        return process_frame_with_yolo(frame, state, source_mode, video_fps,
                                        conf_thres=conf, iou=iou)
    elif engine == ENGINE_YOLO_WEAPON:
        m = get_model(OBJECT_MODEL_PATHS[ENGINE_YOLO_WEAPON])
        if m:
            out, alerts = process_frame_with_object_yolo(frame, m, engine, conf, iou)
            return out, alerts, state
        return frame.copy(), [], state
    elif engine == ENGINE_YOLO_FIRE:
        m = get_model(OBJECT_MODEL_PATHS[ENGINE_YOLO_FIRE])
        if m:
            out, alerts = process_frame_with_object_yolo(frame, m, engine, conf, iou)
            return out, alerts, state
        return frame.copy(), [], state
    else:  # MediaPipe
        return process_frame_mediapipe(frame, state, source_mode, video_fps)

# ── Active webcam streams ────────────────────────────────────────────
# Uses a simple dict with a 'stopped' boolean flag for eventlet compatibility
active_streams: Dict[str, dict] = {}  # stream_id -> {stopped, sid, cam_index}
stream_lock = threading.Lock()

def _webcam_loop(stream_id: str, cam_index: int, engine: str,
                 conf: float, iou: float, sid: str):
    """Background loop that captures from a webcam and emits processed frames."""
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        socketio.emit('stream_error', {'stream_id': stream_id, 'error': f'Cannot open camera {cam_index}'}, to=sid)
        return

    state: Dict = {}
    target_width = 640

    try:
        while True:
            # Check stop flag
            with stream_lock:
                info = active_streams.get(stream_id)
                if info is None or info.get('stopped', False):
                    break

            ret, frame = cap.read()
            if not ret:
                eventlet.sleep(0.05)
                continue

            if frame.shape[1] > target_width:
                scale = target_width / frame.shape[1]
                frame = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))

            processed, alerts, state = dispatch_frame(frame, engine, state, "webcam", 0.0, conf, iou)
            _, buf = cv2.imencode('.jpg', processed, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            b64 = base64.b64encode(buf).decode('utf-8')

            socketio.emit('frame', {
                'stream_id': stream_id,
                'frame': b64,
                'alerts': alerts,
                'timestamp': datetime.now().strftime("%H:%M:%S"),
            }, to=sid)

            eventlet.sleep(0.03)  # ~30 fps max
    except Exception as e:
        print(f"Stream {stream_id} error: {e}")
    finally:
        cap.release()
        with stream_lock:
            active_streams.pop(stream_id, None)
        # Notify client
        socketio.emit('stream_stopped', {'stream_id': stream_id}, to=sid)

# ── REST endpoints ────────────────────────────────────────────────────
@app.route('/api/engines', methods=['GET'])
def get_engines():
    engines = [ENGINE_MEDIAPIPE, ENGINE_YOLO_POSE, ENGINE_YOLO_ALL, ENGINE_YOLO_WEAPON, ENGINE_YOLO_FIRE]
    return jsonify(engines)

@app.route('/api/cameras', methods=['GET'])
def get_cameras():
    """Probe available cameras (up to 10 indices)."""
    cams = []
    for i in range(10):
        try:
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    cams.append({'index': i, 'name': f'Camera {i}'})
                cap.release()
        except Exception:
            pass
    return jsonify(cams)

@app.route('/api/process_image', methods=['POST'])
def process_image():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file'}), 400
    engine = request.form.get('engine', ENGINE_MEDIAPIPE)
    conf = float(request.form.get('conf', 0.5))
    iou = float(request.form.get('iou', 0.55))

    file = request.files['image']
    np_arr = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({'error': 'Cannot decode image'}), 400

    state: Dict = {}
    processed, alerts, _ = dispatch_frame(img, engine, state, "video", 25.0, conf, iou)
    _, buf = cv2.imencode('.jpg', processed, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    b64 = base64.b64encode(buf).decode('utf-8')
    return jsonify({'image': b64, 'alerts': alerts})

@app.route('/api/process_video', methods=['POST'])
def process_video_endpoint():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file'}), 400
    engine = request.form.get('engine', ENGINE_MEDIAPIPE)
    conf = float(request.form.get('conf', 0.5))
    iou = float(request.form.get('iou', 0.55))

    file = request.files['video']
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    file.save(tfile.name)

    cap = cv2.VideoCapture(tfile.name)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w_out = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_out = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Resize output
    target_width = 640
    if w_out > target_width:
        scale = target_width / w_out
        w_out = int(w_out * scale)
        h_out = int(h_out * scale)

    out_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(out_path, fourcc, fps, (w_out, h_out))

    state: Dict = {}
    all_alerts = []
    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame.shape[1] > target_width:
            scale = target_width / frame.shape[1]
            frame = cv2.resize(frame, (int(frame.shape[1] * scale), int(frame.shape[0] * scale)))
        processed, alerts, state = dispatch_frame(frame, engine, state, "video", fps, conf, iou)
        out.write(processed)
        for a in alerts:
            all_alerts.append(f"[Frame {frame_idx}] {a}")
        frame_idx += 1

    cap.release()
    out.release()

    # Read output video as base64
    with open(out_path, 'rb') as f:
        video_b64 = base64.b64encode(f.read()).decode('utf-8')

    os.unlink(tfile.name)
    os.unlink(out_path)

    return jsonify({
        'video': video_b64,
        'alerts': all_alerts,
        'total_frames': frame_idx,
    })

# ── SocketIO events ──────────────────────────────────────────────────
@socketio.on('connect')
def handle_connect():
    print(f"Client connected: {request.sid}")

@socketio.on('disconnect')
def handle_disconnect():
    sid = request.sid
    print(f"Client disconnected: {sid}")
    # Stop all streams for this client
    with stream_lock:
        for k, v in list(active_streams.items()):
            if v.get('sid') == sid:
                v['stopped'] = True

@socketio.on('start_stream')
def handle_start_stream(data):
    cam_index = int(data.get('cam_index', 0))
    engine = data.get('engine', ENGINE_MEDIAPIPE)
    conf = float(data.get('conf', 0.5))
    iou = float(data.get('iou', 0.55))
    sid = request.sid
    stream_id = f"cam_{cam_index}_{uuid.uuid4().hex[:8]}"

    with stream_lock:
        active_streams[stream_id] = {
            'stopped': False,
            'sid': sid,
            'cam_index': cam_index,
        }

    def _run():
        _webcam_loop(stream_id, cam_index, engine, conf, iou, sid)

    eventlet.spawn(_run)
    emit('stream_started', {'stream_id': stream_id, 'cam_index': cam_index})

@socketio.on('stop_stream')
def handle_stop_stream(data):
    stream_id = data.get('stream_id')
    with stream_lock:
        info = active_streams.get(stream_id)
        if info:
            info['stopped'] = True
    emit('stream_stopped', {'stream_id': stream_id})

@socketio.on('stop_all_streams')
def handle_stop_all():
    sid = request.sid
    with stream_lock:
        for k, v in list(active_streams.items()):
            if v.get('sid') == sid:
                v['stopped'] = True

# ── Main ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 60)
    print("  SALVUS Backend — Starting on http://localhost:5000")
    print("=" * 60)
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
