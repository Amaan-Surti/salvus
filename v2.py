import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import tempfile
import os
import time
import math
import json
from datetime import datetime
from PIL import Image
from typing import Dict
from ultralytics import YOLO

# YOLOv8-Pose integration
from yolo_pose import process_frame_with_yolo

ENGINE_MEDIAPIPE = "MediaPipe Pose"
ENGINE_YOLO_POSE = "YOLOv8-Pose (Ultralytics)"
ENGINE_YOLO_WEAPON = "YOLO Weapon (best.pt)"
ENGINE_YOLO_FIRE = "YOLO Fire (fire.pt)"
ENGINE_YOLO_ALL = "All Models (Weapon + Fire + YOLOv8-Pose)"

OBJECT_MODEL_PATHS = {
    ENGINE_YOLO_WEAPON: os.path.join("models", "best.pt"),
    ENGINE_YOLO_FIRE: os.path.join("models", "fire.pt"),
}

# Audio monitoring integration
try:
    from integrated_monitor import IntegratedMonitor
    _INTEGRATED_MONITOR_AVAILABLE = True
except ImportError:
    _INTEGRATED_MONITOR_AVAILABLE = False

# Initialize MediaPipe
mp_pose = mp.solutions.pose
# Use lighter model for better speed and smooth landmarks to stabilize
pose = mp_pose.Pose(
    model_complexity=0,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
)

# MediaPipe drawing utilities
mp_drawing = mp.solutions.drawing_utils

def is_danger_gesture(landmarks):
    """
    Detect the custom danger gesture (arms crossed above head)
    Returns True only when both conditions are met:
    1. Wrists are higher than nose (above the head)
    2. Left wrist is to the right of right wrist (crossed)
    """
    try:
        # Get key landmarks
        nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
        left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
        right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
        left_elbow = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value]
        right_elbow = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value]

        # Check visibility of key landmarks
        if not all(lm.visibility > 0.5 for lm in [nose, left_wrist, right_wrist, left_elbow, right_elbow]):
            return False

        # Condition 1: Both wrists are above the person's head (nose)
        wrists_are_high = (left_wrist.y < nose.y and right_wrist.y < nose.y)

        # Condition 2: The arms are crossed (compare wrist order vs elbow order or proximity)
        # If the relative left/right ordering of wrists and elbows differ, arms are likely crossed
        cross_sign = (left_wrist.x - right_wrist.x) * (left_elbow.x - right_elbow.x) < 0
        # Or wrists are very close horizontally (hands overlapping above head)
        wrists_close = abs(left_wrist.x - right_wrist.x) < 0.08
        wrists_are_crossed = cross_sign or wrists_close

        # Return True only if both conditions are met
        return wrists_are_high and wrists_are_crossed

    except (IndexError, AttributeError):
        return False


def detect_asl_help(hand_landmarks):
    """Detect ASL help-like hand configuration from backend/app.py logic."""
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

# State variables for help alert (double cross-hands within 5 seconds)
gesture_detected_once = False
first_gesture_timestamp = None
last_gesture_state = False  # True when currently in cross-hands position

# State variables for fall detection
prev_hip_y = None
prev_time = None
horizontal_start_time = None
falling_suspected_time = None
fall_alert_cooldown_until = 0.0

# Source context to compute dt properly (video vs webcam)
source_mode = "video"  # 'video' or 'webcam'
video_fps = 0.0

def process_frame(image):
    """Process a single frame with MediaPipe for fall detection and help alert.

    - Help alert: Arms crossed above head performed twice within 5 seconds.
    - Fall detection: Sudden vertical descent followed by horizontal body orientation.
    """
    global gesture_detected_once, first_gesture_timestamp, last_gesture_state
    global prev_hip_y, prev_time, horizontal_start_time, falling_suspected_time, fall_alert_cooldown_until

    image_bgr = image.copy()
    h, w = image_bgr.shape[:2]

    # Pose + hands processing
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pose_results = pose.process(image_rgb)
    hand_results = hands.process(image_rgb)

    alerts = []
    now = time.time()
    status_text = "Monitoring..."

    if pose_results.pose_landmarks:
        mp_drawing.draw_landmarks(image_bgr, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        l_sh = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]
        r_sh = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        l_hip = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP]
        r_hip = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_HIP]

        # Compute centers in normalized coords
        sh_cx = (l_sh.x + r_sh.x) / 2.0
        sh_cy = (l_sh.y + r_sh.y) / 2.0
        hip_cx = (l_hip.x + r_hip.x) / 2.0
        hip_cy = (l_hip.y + r_hip.y) / 2.0

        # Orientation: vector from shoulders to hips
        dx = (hip_cx - sh_cx)
        dy = (hip_cy - sh_cy)
        # Angle with vertical axis (0 = upright, 90 = horizontal)
        angle_with_vertical_deg = abs(math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6)))
        is_horizontal = angle_with_vertical_deg > 45.0

        # Vertical descent (normalized units per second)
        vertical_speed = 0.0
        # Compute dt based on source: for files use FPS (more stable), for webcam use wall time
        if prev_hip_y is not None:
            if source_mode == "video" and video_fps and video_fps > 0:
                dt = 1.0 / float(video_fps)
            else:
                dt = max(1e-3, now - (prev_time if prev_time is not None else now))
            vertical_speed = (hip_cy - prev_hip_y) / dt  # + means going down

        # Update previous trackers
        prev_hip_y = hip_cy
        if source_mode != "video":
            prev_time = now

        # Fall detection heuristic
        # 1) Suspect falling if vertical speed high and hips drop notably
        if vertical_speed > 0.9 or (falling_suspected_time is None and prev_hip_y is not None and hip_cy - sh_cy > 0.35):
            if falling_suspected_time is None:
                falling_suspected_time = now

        # 2) Track horizontal posture duration
        if is_horizontal:
            if horizontal_start_time is None:
                horizontal_start_time = now
        else:
            horizontal_start_time = None

        # 3) Confirm fall if within 1.5s of suspicion and horizontal for >=0.5s
        if (falling_suspected_time is not None and (now - falling_suspected_time) <= 1.5 and
            horizontal_start_time is not None and (now - horizontal_start_time) >= 0.5 and
            now >= fall_alert_cooldown_until):
            alerts.append("FALL ALERT!")
            cv2.putText(image_bgr, "FALL ALERT!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            # cooldown and reset
            fall_alert_cooldown_until = now + 3.0
            falling_suspected_time = None
            horizontal_start_time = None

        # Help alert: double cross-hands within 5 seconds
        gesture_active_now = is_danger_gesture(pose_results.pose_landmarks.landmark)
        if not gesture_detected_once:
            if gesture_active_now:
                gesture_detected_once = True
                first_gesture_timestamp = now
                last_gesture_state = True
                status_text = "First cross-hands detected. Release and repeat within 5s."
            else:
                status_text = "Monitoring for help gesture (cross-hands x2)…"
        else:
            # within window?
            if now - first_gesture_timestamp > 5.0:
                # timeout reset
                gesture_detected_once = False
                first_gesture_timestamp = None
                last_gesture_state = False
                status_text = "Help sequence timed out. Start again."
            else:
                if last_gesture_state and not gesture_active_now:
                    # released to neutral
                    last_gesture_state = False
                    remaining = 5 - (now - first_gesture_timestamp)
                    status_text = f"Released. Do cross-hands again ({int(max(0, remaining))}s left)."
                elif not last_gesture_state and gesture_active_now:
                    # second gesture confirmed
                    alerts.append("HELP ALERT!")
                    cv2.putText(image_bgr, "HELP ALERT!", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)
                    status_text = "HELP ALERT! Double cross-hands confirmed."
                    # reset state
                    gesture_detected_once = False
                    first_gesture_timestamp = None
                    last_gesture_state = False
                else:
                    remaining = 5 - (now - first_gesture_timestamp)
                    if gesture_active_now:
                        status_text = f"Hold steady… ({int(max(0, remaining))}s left)"
                    else:
                        status_text = f"Waiting for second cross-hands… ({int(max(0, remaining))}s left)"

        # Draw indicators
        cv2.putText(image_bgr, status_text, (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        # Small indicator lights (green default, orange if sequence active, red if alert this frame)
        indicator_color = (0, 255, 0)
        if gesture_detected_once:
            indicator_color = (0, 165, 255)
        if any(a.endswith("ALERT!") for a in alerts):
            indicator_color = (0, 0, 255)
        cv2.circle(image_bgr, (w - 30, 30), 15, indicator_color, -1)

    # Match backend behavior: hand landmarks + ASL help pattern detection
    if hand_results.multi_hand_landmarks:
        for hand_landmarks in hand_results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(image_bgr, hand_landmarks, mp_hands.HAND_CONNECTIONS)
        if detect_asl_help(hand_results.multi_hand_landmarks):
            alerts.append("ASL HELP ALERT!")
            cv2.putText(image_bgr, "HELP SIGNAL DETECTED", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # timestamp overlay
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(image_bgr, ts, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    return image_bgr, alerts

def load_config():
    """Load configuration from config.json file."""
    try:
        with open('config.json', 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        # Return default config if file not found or invalid
        return {
            "audio_monitor": {
                "enabled": False,
                "access_key": "YOUR_ACCESS_KEY_HERE",
                "keywords": ["help", "emergency"],
                "sensitivity": 0.7,
                "alert_cooldown": 3.0
            }
        }

@st.cache_resource
def load_object_detection_model(model_path: str):
    """Load a YOLO model once and reuse across reruns."""
    return YOLO(model_path)

def process_frame_with_object_yolo(frame, model, engine_name, conf_thres, iou, base_frame=None):
    """Run object detection and return an annotated frame plus alert messages."""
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
        if isinstance(names, dict):
            class_name = names.get(cls_id, str(cls_id))
        else:
            class_name = names[cls_id] if cls_id < len(names) else str(cls_id)

        if base_frame is not None:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            color = (0, 0, 255) if engine_name == ENGINE_YOLO_FIRE else (0, 255, 255)
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name} {conf:.2f}"
            (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            text_y = max(20, y1 - 8)
            cv2.rectangle(annotated_frame, (x1, max(0, text_y - text_h - baseline)), (x1 + text_w + 4, text_y + baseline), color, -1)
            cv2.putText(annotated_frame, label, (x1 + 2, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        msg = f"{alert_prefix}: {class_name} ({conf:.2f})"
        if msg not in seen:
            seen.add(msg)
            alerts.append(msg)

    return annotated_frame, alerts


def process_frame_with_all_models(frame, pose_state, source_mode, video_fps, weapon_model, fire_model, conf_thres, iou):
    """Run YOLO pose plus custom weapon and fire detectors on the same frame."""
    processed_frame, alerts, pose_state = process_frame_with_yolo(
        frame,
        pose_state,
        source_mode,
        video_fps,
        conf_thres=conf_thres,
        iou=iou,
    )

    if weapon_model is not None:
        processed_frame, weapon_alerts = process_frame_with_object_yolo(
            frame,
            weapon_model,
            ENGINE_YOLO_WEAPON,
            conf_thres,
            iou,
            base_frame=processed_frame,
        )
        alerts.extend(weapon_alerts)

    if fire_model is not None:
        processed_frame, fire_alerts = process_frame_with_object_yolo(
            frame,
            fire_model,
            ENGINE_YOLO_FIRE,
            conf_thres,
            iou,
            base_frame=processed_frame,
        )
        alerts.extend(fire_alerts)

    return processed_frame, alerts, pose_state

def main():
    global gesture_detected_once, first_gesture_timestamp, last_gesture_state
    global prev_hip_y, prev_time, horizontal_start_time, falling_suspected_time, fall_alert_cooldown_until
    global source_mode, video_fps
    st.title("🛡 Intelligent Campus Safety Monitoring")
    st.markdown("### Smart Monitoring System")
    
    # Load configuration
    config = load_config()
    
    # Sidebar for options
    st.sidebar.header("Options")
    
    # Choose detection engine and input source
    engine = st.sidebar.selectbox(
        "Detection engine:",
        [ENGINE_MEDIAPIPE, ENGINE_YOLO_POSE, ENGINE_YOLO_ALL, ENGINE_YOLO_WEAPON, ENGINE_YOLO_FIRE]
    )

    yolo_conf = 0.5
    yolo_iou = 0.55
    if engine != ENGINE_MEDIAPIPE:
        with st.sidebar.expander("YOLO Detection Settings", expanded=True):
            yolo_conf = st.slider(
                "YOLO Confidence",
                min_value=0.1,
                max_value=0.95,
                value=0.5,
                step=0.05,
                help="Higher values reduce false positives."
            )
            yolo_iou = st.slider(
                "YOLO IoU",
                min_value=0.1,
                max_value=0.9,
                value=0.55,
                step=0.05,
                help="Slightly higher IoU helps avoid duplicate/noisy detections."
            )

    selected_object_model = None
    combined_weapon_model = None
    combined_fire_model = None
    if engine in OBJECT_MODEL_PATHS:
        model_path = OBJECT_MODEL_PATHS[engine]
        if not os.path.exists(model_path):
            st.sidebar.error(f"Model not found: {model_path}")
        else:
            try:
                selected_object_model = load_object_detection_model(model_path)
            except Exception as e:
                st.sidebar.error(f"Failed to load {os.path.basename(model_path)}: {e}")
    elif engine == ENGINE_YOLO_ALL:
        weapon_path = OBJECT_MODEL_PATHS[ENGINE_YOLO_WEAPON]
        fire_path = OBJECT_MODEL_PATHS[ENGINE_YOLO_FIRE]

        if not os.path.exists(weapon_path):
            st.sidebar.error(f"Model not found: {weapon_path}")
        else:
            try:
                combined_weapon_model = load_object_detection_model(weapon_path)
            except Exception as e:
                st.sidebar.error(f"Failed to load {os.path.basename(weapon_path)}: {e}")

        if not os.path.exists(fire_path):
            st.sidebar.error(f"Model not found: {fire_path}")
        else:
            try:
                combined_fire_model = load_object_detection_model(fire_path)
            except Exception as e:
                st.sidebar.error(f"Failed to load {os.path.basename(fire_path)}: {e}")
    
    # Audio monitoring options
    audio_enabled = st.sidebar.checkbox(
        "Enable Audio Keyword Detection", 
        value=config['audio_monitor']['enabled'],
        help="Detect spoken keywords like 'help' or 'emergency'"
    )
    
    if audio_enabled and not _INTEGRATED_MONITOR_AVAILABLE:
        st.sidebar.warning("⚠️ Audio monitoring requires pvporcupine and pyaudio. Install with:\n```\npip install pvporcupine pyaudio\n```")
        
    if audio_enabled and _INTEGRATED_MONITOR_AVAILABLE:
        with st.sidebar.expander("Audio Detection Settings"):
            access_key = st.text_input(
                "Picovoice Access Key",
                value=config['audio_monitor']['access_key'],
                type="password"
            )
            keywords = st.multiselect(
                "Keywords to detect",
                options=["porcupine", "bumblebee", "blueberry", "computer", "jarvis", "hey google", "ok google", "alexa", "hey siri", "americano", "terminator", "grapefruit", "grasshopper", "picovoice", "pico clock", "hey barista"],
                default=config['audio_monitor']['keywords']
            )
            sensitivity = st.slider(
                "Detection Sensitivity",
                min_value=0.0,
                max_value=1.0,
                value=config['audio_monitor']['sensitivity'],
                step=0.1
            )

    # Choose input source
    input_source = st.sidebar.selectbox(
        "Choose input source:",
        ["Upload Video File", "Use Webcam", "Upload Image"]
    )
    
    if input_source == "Upload Video File":
        st.subheader("📹 Video File Processing")
        uploaded_file = st.file_uploader("Choose a video file", type=['mp4', 'avi', 'mov'])
        
        if uploaded_file is not None:
            # Reset states at start
            gesture_detected_once = False
            first_gesture_timestamp = None
            last_gesture_state = False
            prev_hip_y = None
            prev_time = None
            horizontal_start_time = None
            falling_suspected_time = None
            fall_alert_cooldown_until = 0.0
            
            # Save uploaded file temporarily
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
            tfile.write(uploaded_file.read())
            
            # Process video
            cap = cv2.VideoCapture(tfile.name)
            # Set globals for video timing
            source_mode = "video"
            video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            
            # Create columns for layout
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader("Processed Video")
                stframe = st.empty()
            
            with col2:
                st.subheader("🚨 Real-time Alerts")
                alert_placeholder = st.empty()
                status_placeholder = st.empty()
                all_alerts = []
                runtime_log = []
            
            # Initialize monitoring systems
            yolo_state: Dict = {}
            integrated_monitor = None
            
            # Set up integrated monitoring if audio is enabled
            if audio_enabled and _INTEGRATED_MONITOR_AVAILABLE:
                try:
                    integrated_monitor = IntegratedMonitor(
                        access_key=access_key,
                        keywords=keywords,
                        sensitivity=sensitivity,
                        enable_audio=True,
                        enable_video=False  # We'll handle video processing separately
                    )
                    # Start audio monitoring with error handling
                    if integrated_monitor.start() and integrated_monitor.audio_monitor is not None:
                        st.sidebar.success("🎤 Audio monitoring active")
                    else:
                        st.sidebar.warning("⚠️ Audio monitoring unavailable. Install pvporcupine and pyaudio, then verify microphone access.")
                except Exception as e:
                    st.sidebar.error(f"⚠️ Error starting audio monitor: {str(e)}")
                    integrated_monitor = None

            # Process video frame by frame
            # Display throttling to improve playback smoothness
            display_every_n = 2  # update UI every N processed frames
            frame_idx = 0
            target_width = 640
            while cap.isOpened():
                frame_start = time.perf_counter()
                ret, frame = cap.read()
                if not ret:
                    # Loop the video for continuous testing
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    # Reset state on video loop
                    gesture_detected_once = False
                    first_gesture_timestamp = None
                    last_gesture_state = False
                    # Reset fall detection states
                    prev_hip_y = None
                    prev_time = None
                    horizontal_start_time = None
                    falling_suspected_time = None
                    fall_alert_cooldown_until = 0.0
                    continue
                
                # Resize for faster processing
                if frame.shape[1] > target_width:
                    scale = target_width / frame.shape[1]
                    frame = cv2.resize(frame, (int(frame.shape[1]*scale), int(frame.shape[0]*scale)))

                # Process with appropriate engine
                if engine == ENGINE_YOLO_ALL:
                    processed_frame, alerts, yolo_state = process_frame_with_all_models(
                        frame,
                        yolo_state,
                        source_mode,
                        video_fps,
                        combined_weapon_model,
                        combined_fire_model,
                        yolo_conf,
                        yolo_iou,
                    )
                elif engine == ENGINE_YOLO_POSE:
                    processed_frame, alerts, yolo_state = process_frame_with_yolo(
                        frame,
                        yolo_state,
                        source_mode,
                        video_fps,
                        conf_thres=yolo_conf,
                        iou=yolo_iou,
                    )
                elif engine in OBJECT_MODEL_PATHS and selected_object_model is not None:
                    processed_frame, alerts = process_frame_with_object_yolo(
                        frame,
                        selected_object_model,
                        engine,
                        yolo_conf,
                        yolo_iou,
                    )
                else:
                    processed_frame, alerts = process_frame(frame)
                
                # Get audio alerts if integrated monitor is running
                if integrated_monitor and integrated_monitor.running and integrated_monitor.audio_monitor:
                    audio_alerts = integrated_monitor.audio_monitor.get_alerts()
                    if audio_alerts:
                        alerts.extend([f"AUDIO ALERT! '{alert}'" for alert in audio_alerts])
                
                # Convert to RGB for Streamlit
                processed_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                
                # Display frame
                # Throttle UI updates
                if frame_idx % display_every_n == 0:
                    stframe.image(processed_frame_rgb, channels="RGB", use_column_width=True)

                # Runtime log (terminal-style) in Streamlit UI
                loop_dt = max(1e-6, time.perf_counter() - frame_start)
                runtime_log.append(f"FPS: {1.0 / loop_dt:.1f}")
                if len(runtime_log) > 100:
                    runtime_log = runtime_log[-100:]
                
                # Update alerts
                if alerts:
                    for alert in alerts:
                        stamped_alert = f"[{datetime.now().strftime('%H:%M:%S')}] {alert}"
                        all_alerts.append(stamped_alert)
                        runtime_log.append(stamped_alert)
                    if len(runtime_log) > 100:
                        runtime_log = runtime_log[-100:]
                    alert_text = "\n".join([f"⚠️ {alert}" for alert in all_alerts[-5:]])
                    alert_placeholder.warning(alert_text)

                status_placeholder.code("\n".join(runtime_log[-18:]), language="text")
                frame_idx += 1
            
            # Clean up resources
            cap.release()
            os.unlink(tfile.name)  # Clean up temp file
            
            # Stop audio monitoring if active
            if integrated_monitor:
                integrated_monitor.stop()
                
            if all_alerts:
                st.success(f"✅ Processing completed! Total alerts detected: {len(all_alerts)}")
            else:
                st.info("ℹ No alerts detected in the video.")
    
    elif input_source == "Use Webcam":
        st.subheader("📷 Webcam Processing")
        
        if st.button("Start Webcam"):
            cap = cv2.VideoCapture(0)
            # Set globals for webcam timing
            source_mode = "webcam"
            video_fps = 0.0
            # Reset states at start
            gesture_detected_once = False
            first_gesture_timestamp = None
            last_gesture_state = False
            prev_hip_y = None
            prev_time = None
            horizontal_start_time = None
            falling_suspected_time = None
            fall_alert_cooldown_until = 0.0
            yolo_state: Dict = {}
            
            # Initialize integrated monitoring for webcam
            integrated_monitor = None
            if audio_enabled and _INTEGRATED_MONITOR_AVAILABLE:
                try:
                    integrated_monitor = IntegratedMonitor(
                        access_key=access_key,
                        keywords=keywords,
                        sensitivity=sensitivity,
                        enable_audio=True,
                        enable_video=False  # We'll handle video separately
                    )
                    # Start with exception handling
                    if integrated_monitor.start() and integrated_monitor.audio_monitor is not None:
                        st.sidebar.success("🎤 Audio monitoring active")
                    else:
                        st.sidebar.warning("⚠️ Audio monitoring unavailable. Install pvporcupine and pyaudio, then verify microphone access.")
                except Exception as e:
                    st.sidebar.error(f"⚠️ Error starting audio monitor: {str(e)}")
                    integrated_monitor = None
            
            # Create columns for layout
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader("Live Feed")
                stframe = st.empty()
            
            with col2:
                st.subheader("🚨 Live Alerts")
                alert_placeholder = st.empty()
                status_placeholder = st.empty()
                all_alerts = []
                runtime_log = []
            
            # Add stop button
            stop_button = st.button("Stop Webcam")
            
            frame_count = 0
            display_every_n = 1
            target_width = 640
            while cap.isOpened() and not stop_button:
                frame_start = time.perf_counter()
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to access webcam")
                    break
                
                # Process frame
                if frame is None:
                    continue
                if frame.shape[1] > target_width:
                    scale = target_width / frame.shape[1]
                    frame = cv2.resize(frame, (int(frame.shape[1]*scale), int(frame.shape[0]*scale)))
                
                # Process with appropriate engine
                if engine == ENGINE_YOLO_ALL:
                    processed_frame, alerts, yolo_state = process_frame_with_all_models(
                        frame,
                        yolo_state,
                        source_mode,
                        video_fps,
                        combined_weapon_model,
                        combined_fire_model,
                        yolo_conf,
                        yolo_iou,
                    )
                elif engine == ENGINE_YOLO_POSE:
                    processed_frame, alerts, yolo_state = process_frame_with_yolo(
                        frame,
                        yolo_state,
                        source_mode,
                        video_fps,
                        conf_thres=yolo_conf,
                        iou=yolo_iou,
                    )
                elif engine in OBJECT_MODEL_PATHS and selected_object_model is not None:
                    processed_frame, alerts = process_frame_with_object_yolo(
                        frame,
                        selected_object_model,
                        engine,
                        yolo_conf,
                        yolo_iou,
                    )
                else:
                    processed_frame, alerts = process_frame(frame)
                    
                # Get audio alerts if integrated monitor is running
                if integrated_monitor and integrated_monitor.running and integrated_monitor.audio_monitor:
                    audio_alerts = integrated_monitor.audio_monitor.get_alerts()
                    if audio_alerts:
                        # Add audio alerts and display them on frame
                        for alert in audio_alerts:
                            alert_text = f"AUDIO ALERT! '{alert}'"
                            alerts.append(alert_text)
                            cv2.putText(processed_frame, alert_text, (50, 130), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
                
                # Convert to RGB for Streamlit
                processed_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                
                # Display frame
                if frame_count % display_every_n == 0:
                    stframe.image(processed_frame_rgb, channels="RGB", use_column_width=True)

                # Runtime log (terminal-style) in Streamlit UI
                loop_dt = max(1e-6, time.perf_counter() - frame_start)
                runtime_log.append(f"FPS: {1.0 / loop_dt:.1f}")
                if len(runtime_log) > 100:
                    runtime_log = runtime_log[-100:]
                
                # Update alerts
                if alerts:
                    stamped_alerts = [f"[{datetime.now().strftime('%H:%M:%S')}] {a}" for a in alerts]
                    all_alerts.extend(stamped_alerts)
                    runtime_log.extend(stamped_alerts)
                    if len(runtime_log) > 100:
                        runtime_log = runtime_log[-100:]
                    alert_text = "\n".join([f"⚠ {alert}" for alert in all_alerts[-5:]])
                    alert_placeholder.text(alert_text)

                status_placeholder.code("\n".join(runtime_log[-18:]), language="text")
                
                frame_count += 1
                
                # Check if stop button was pressed
                if frame_count % 30 == 0:  # Check every 30 frames
                    if stop_button:
                        break
            
            # Clean up resources
            cap.release()
            
            # Stop audio monitoring if active
            if integrated_monitor:
                integrated_monitor.stop()
                st.sidebar.info("Audio monitoring stopped")
    
    elif input_source == "Upload Image":
        st.subheader("🖼 Image Processing")
        uploaded_file = st.file_uploader("Choose an image file", type=['jpg', 'jpeg', 'png'])
        
        if uploaded_file is not None:
            # Load image
            image = Image.open(uploaded_file)
            image_np = np.array(image)
            
            # Convert RGB to BGR for OpenCV
            if len(image_np.shape) == 3:
                image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
            else:
                image_bgr = image_np
            
            # Create columns for layout
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Original Image")
                st.image(image, use_column_width=True)
            
            with col2:
                st.subheader("Processed Image")
                if engine == ENGINE_YOLO_ALL:
                    processed_frame, alerts, _ = process_frame_with_all_models(
                        image_bgr,
                        {},
                        "video",
                        25.0,
                        combined_weapon_model,
                        combined_fire_model,
                        yolo_conf,
                        yolo_iou,
                    )
                elif engine == ENGINE_YOLO_POSE:
                    # Single image: treat as video with fps=25 for consistent timing logic
                    processed_frame, alerts, _ = process_frame_with_yolo(
                        image_bgr,
                        {},
                        "video",
                        25.0,
                        conf_thres=yolo_conf,
                        iou=yolo_iou,
                    )
                elif engine in OBJECT_MODEL_PATHS and selected_object_model is not None:
                    processed_frame, alerts = process_frame_with_object_yolo(
                        image_bgr,
                        selected_object_model,
                        engine,
                        yolo_conf,
                        yolo_iou,
                    )
                else:
                    processed_frame, alerts = process_frame(image_bgr)
                processed_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                st.image(processed_frame_rgb, use_column_width=True)
            
            # Show alerts
            if alerts:
                st.subheader("🚨 Detected Alerts")
                for alert in alerts:
                    st.error(f"⚠ {alert}")
            else:
                st.info("ℹ No alerts detected in the image.")
    
    # Information section
    st.sidebar.markdown("---")
    st.sidebar.subheader("📋 Detection Features")
    st.sidebar.markdown("""
    - **Fall Detection**: Rapid descent + horizontal posture
    - **Help Alert (Cross-Hands x2)**: Cross arms above head twice within 5 seconds
    - **ASL Help Signal**: Hand-pose help gesture detection (MediaPipe)
    - **Fight Detection**: Multi-person proximity + motion heuristic (YOLOv8-Pose)
    - **Weapon Detection**: Custom model from models/best.pt
    - **Fire Detection**: Custom model from models/fire.pt
    - **All Models Mode**: Runs weapon, fire, and YOLOv8-Pose together without MediaPipe
    - **Audio Keywords**: Detect spoken keywords like "help" or "emergency"
    - **Engine**: Choose MediaPipe Pose, YOLOv8-Pose, All Models, YOLO Weapon, or YOLO Fire
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("ℹ Instructions")
    st.sidebar.markdown("""
    1. Choose your input source
    2. Upload a file or start webcam
    3. Watch for real-time detection
    4. Alerts will appear on the right
    """)

if __name__ == "__main__":
    main()