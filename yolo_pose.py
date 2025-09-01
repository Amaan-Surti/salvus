import time
from typing import Dict, Tuple, List, Optional

import cv2
import numpy as np

try:
    from ultralytics import YOLO
    _ULTRALYTICS_AVAILABLE = True
except Exception:
    YOLO = None
    _ULTRALYTICS_AVAILABLE = False

# Lazy-initialized model
_model = None
_model_name_default = "yolov8n-pose.pt"  # smallest & fastest

# COCO keypoint indices used by YOLOv8-Pose
# 0:nose, 5:L-shoulder, 6:R-shoulder, 7:L-elbow, 8:R-elbow, 9:L-wrist, 10:R-wrist, 11:L-hip, 12:R-hip
KPT = {
    'nose': 0,
    'l_sh': 5,
    'r_sh': 6,
    'l_el': 7,
    'r_el': 8,
    'l_wr': 9,
    'r_wr': 10,
    'l_hip': 11,
    'r_hip': 12,
}


def ensure_model(model_name: str = None, device: Optional[str] = None):
    global _model
    if not _ULTRALYTICS_AVAILABLE:
        return None
    if _model is None:
        name = model_name or _model_name_default
        _model = YOLO(name)
        if device is not None:
            # set device only if provided; ultralytics auto-selects
            _model.to(device)
    return _model


def _best_person_result(result) -> Optional[int]:
    """Return index of best 'person' detection by highest confidence, or None."""
    if result.boxes is None or len(result.boxes) == 0:
        return None
    classes = result.boxes.cls.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()
    person_idxs = np.where(classes == 0)[0]  # COCO class 0 = person
    if len(person_idxs) == 0:
        return None
    best_local = int(person_idxs[np.argmax(confs[person_idxs])])
    return best_local


def _extract_keypoints_norm(result, det_index: int, frame_shape) -> Optional[np.ndarray]:
    """Return normalized keypoints (17,2) in [0,1], or None."""
    h, w = frame_shape[:2]
    kpts = result.keypoints
    if kpts is None or kpts.xyn is None:
        return None
    xyn = kpts.xyn  # (n, 17, 2)
    if det_index < 0 or det_index >= xyn.shape[0]:
        return None
    return xyn[det_index]  # (17,2)


def _landmark_visibility_from_conf(result, det_index: int) -> Optional[np.ndarray]:
    """Use keypoint confidence if available; else default to 1.0.
    Returns (17,) visibility/confidence array in [0,1].
    """
    kpts = result.keypoints
    if kpts is None or kpts.conf is None:
        return np.ones((17,), dtype=np.float32)
    conf = kpts.conf  # (n,17)
    if det_index < 0 or det_index >= conf.shape[0]:
        return None
    return conf[det_index]


def is_crosshands_above_head_yolo(kpts_norm: np.ndarray, vis: np.ndarray) -> bool:
    try:
        nose = kpts_norm[KPT['nose']]
        lw = kpts_norm[KPT['l_wr']]
        rw = kpts_norm[KPT['r_wr']]
        le = kpts_norm[KPT['l_el']]
        re = kpts_norm[KPT['r_el']]
        v_needed = np.array([vis[KPT['nose']], vis[KPT['l_wr']], vis[KPT['r_wr']], vis[KPT['l_el']], vis[KPT['r_el']]])
        if np.any(v_needed < 0.5):
            return False
        wrists_high = (lw[1] < nose[1] and rw[1] < nose[1])
        cross_sign = (lw[0] - rw[0]) * (le[0] - re[0]) < 0
        wrists_close = abs(lw[0] - rw[0]) < 0.08
        return wrists_high and (cross_sign or wrists_close)
    except Exception:
        return False


def process_frame_with_yolo(frame: np.ndarray,
                            state: Dict,
                            source_mode: str,
                            video_fps: float,
                            model_name: str = None,
                            device: Optional[str] = None,
                            conf_thres: float = 0.35,
                            iou: float = 0.5) -> Tuple[np.ndarray, List[str], Dict]:
    """Run YOLOv8-Pose on frame and apply fall + help detection.
    Returns (annotated_frame, alerts, updated_state)
    """
    alerts: List[str] = []
    now = time.time()
    model = ensure_model(model_name, device)
    if model is None:
        # Draw message on frame
        out = frame.copy()
        cv2.putText(out, "Ultralytics not installed. pip install ultralytics", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
        return out, alerts, state

    # Run inference
    results = model.predict(source=frame, save=False, verbose=False, conf=conf_thres, iou=iou, imgsz=max(320, min(frame.shape[0], frame.shape[1])))
    res = results[0]

    # Choose best person
    best_idx = _best_person_result(res)
    annotated = res.plot()  # draw skeletons/boxes

    if best_idx is None:
        # No person detected; reset some transient trackers
        state['prev_hip_y'] = None
        state['prev_time'] = None
        status_text = "No person detected."
        cv2.putText(annotated, status_text, (10, annotated.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
        return annotated, alerts, state

    # Extract keypoints
    kpts_norm = _extract_keypoints_norm(res, best_idx, frame.shape)
    if kpts_norm is None:
        cv2.putText(annotated, "No keypoints.", (10, annotated.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
        return annotated, alerts, state
    vis = _landmark_visibility_from_conf(res, best_idx)
    if vis is None:
        vis = np.ones((17,), dtype=np.float32)

    # Compute centers
    l_sh = kpts_norm[KPT['l_sh']]
    r_sh = kpts_norm[KPT['r_sh']]
    l_hip = kpts_norm[KPT['l_hip']]
    r_hip = kpts_norm[KPT['r_hip']]
    sh_cx = (l_sh[0] + r_sh[0]) / 2.0
    sh_cy = (l_sh[1] + r_sh[1]) / 2.0
    hip_cx = (l_hip[0] + r_hip[0]) / 2.0
    hip_cy = (l_hip[1] + r_hip[1]) / 2.0

    # Orientation
    dx = hip_cx - sh_cx
    dy = hip_cy - sh_cy
    angle_with_vertical_deg = abs(np.degrees(np.arctan2(abs(dx), abs(dy) + 1e-6)))
    is_horizontal = angle_with_vertical_deg > 45.0

    # Vertical speed
    vertical_speed = 0.0
    prev_hip_y = state.get('prev_hip_y')
    prev_time = state.get('prev_time')
    if prev_hip_y is not None:
        if source_mode == 'video' and video_fps and video_fps > 0:
            dt = 1.0 / float(video_fps)
        else:
            dt = max(1e-3, now - (prev_time if prev_time is not None else now))
        vertical_speed = (hip_cy - prev_hip_y) / dt
    state['prev_hip_y'] = hip_cy
    if source_mode != 'video':
        state['prev_time'] = now

    # Fall detection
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
        cv2.putText(annotated, "FALL ALERT!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        fall_alert_cooldown_until = now + 3.0
        falling_suspected_time = None
        horizontal_start_time = None

    state['falling_suspected_time'] = falling_suspected_time
    state['horizontal_start_time'] = horizontal_start_time
    state['fall_alert_cooldown_until'] = fall_alert_cooldown_until

    # Help alert (double cross-hands)
    gesture_detected_once = state.get('gesture_detected_once', False)
    first_gesture_timestamp = state.get('first_gesture_timestamp')
    last_gesture_state = state.get('last_gesture_state', False)

    gesture_active_now = is_crosshands_above_head_yolo(kpts_norm, vis)
    status_text = "Monitoring..."
    if not gesture_detected_once:
        if gesture_active_now:
            gesture_detected_once = True
            first_gesture_timestamp = now
            last_gesture_state = True
            status_text = "First cross-hands detected. Release and repeat within 5s."
        else:
            status_text = "Monitoring for help gesture (cross-hands x2)…"
    else:
        if now - first_gesture_timestamp > 5.0:
            gesture_detected_once = False
            first_gesture_timestamp = None
            last_gesture_state = False
            status_text = "Help sequence timed out. Start again."
        else:
            if last_gesture_state and not gesture_active_now:
                last_gesture_state = False
                remaining = 5 - (now - first_gesture_timestamp)
                status_text = f"Released. Do cross-hands again ({int(max(0, remaining))}s left)."
            elif not last_gesture_state and gesture_active_now:
                alerts.append("HELP ALERT!")
                cv2.putText(annotated, "HELP ALERT!", (50, 90), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 0), 3)
                status_text = "HELP ALERT! Double cross-hands confirmed."
                gesture_detected_once = False
                first_gesture_timestamp = None
                last_gesture_state = False
            else:
                remaining = 5 - (now - first_gesture_timestamp)
                if gesture_active_now:
                    status_text = f"Hold steady… ({int(max(0, remaining))}s left)"
                else:
                    status_text = f"Waiting for second cross-hands… ({int(max(0, remaining))}s left)"

    state['gesture_detected_once'] = gesture_detected_once
    state['first_gesture_timestamp'] = first_gesture_timestamp
    state['last_gesture_state'] = last_gesture_state

    # Draw status line and indicator
    cv2.putText(annotated, status_text, (10, annotated.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)
    indicator_color = (0, 255, 0)
    if gesture_detected_once:
        indicator_color = (0, 165, 255)
    if any(a.endswith("ALERT!") for a in alerts):
        indicator_color = (0, 0, 255)
    cv2.circle(annotated, (annotated.shape[1]-30, 30), 15, indicator_color, -1)

    # timestamp
    ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
    cv2.putText(annotated, ts, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    return annotated, alerts, state
