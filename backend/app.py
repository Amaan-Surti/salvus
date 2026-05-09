# import eventlet
# eventlet.monkey_patch()
# import cv2
# import mediapipe as mp
# from flask import Flask, render_template
# from flask_socketio import SocketIO, emit
# import numpy as np
# import time
# import os
# import base64


# app = Flask(__name__)
# socketio = SocketIO(app, cors_allowed_origins="*")

# # --- MediaPipe Initialization ---
# mp_pose = mp.solutions.pose
# pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# mp_hands = mp.solutions.hands
# hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# mp_drawing = mp.solutions.drawing_utils

# # --- Detection Logic ---
# def detect_fall(landmarks):
#     nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
#     left_heel = landmarks[mp_pose.PoseLandmark.LEFT_HEEL.value]
#     right_heel = landmarks[mp_pose.PoseLandmark.RIGHT_HEEL.value]
#     if nose.y > left_heel.y and nose.y > right_heel.y:
#         return True
#     return False

# def detect_aggression(landmarks):
#     # Placeholder logic
#     return False

# def detect_asl_help(hand_landmarks):
#     for hand_landmark in hand_landmarks:
#         thumb_tip = hand_landmark.landmark[mp_hands.HandLandmark.THUMB_TIP]
#         thumb_ip = hand_landmark.landmark[mp_hands.HandLandmark.THUMB_IP]
#         index_finger_tip = hand_landmark.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
#         index_finger_pip = hand_landmark.landmark[mp_hands.HandLandmark.INDEX_FINGER_PIP]
#         middle_finger_tip = hand_landmark.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
#         middle_finger_pip = hand_landmark.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
#         ring_finger_tip = hand_landmark.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
#         ring_finger_pip = hand_landmark.landmark[mp_hands.HandLandmark.RING_FINGER_PIP]
#         pinky_tip = hand_landmark.landmark[mp_hands.HandLandmark.PINKY_TIP]
#         pinky_pip = hand_landmark.landmark[mp_hands.HandLandmark.PINKY_PIP]

#         if (thumb_tip.y < thumb_ip.y and
#             index_finger_tip.y > index_finger_pip.y and
#             middle_finger_tip.y > middle_finger_pip.y and
#             ring_finger_tip.y > ring_finger_pip.y and
#             pinky_tip.y > pinky_pip.y):
#             return True
#     return False

# # --- Video Processing Core ---
# def process_video(video_source=0):
#     # On Windows, CAP_DSHOW can be more reliable for webcams.
#     if isinstance(video_source, int):
#         cap = cv2.VideoCapture(video_source, cv2.CAP_DSHOW)
#     else:
#         cap = cv2.VideoCapture(video_source)
#     camera_id = "1"

#     while True: # Loop indefinitely to handle stream
#         if not cap.isOpened():
#             print("Error: Camera not accessible. Re-initializing.")
#             cap.release()
#             cap = cv2.VideoCapture(video_source)
#             socketio.sleep(2)
#             continue

#         success, image = cap.read()
#         if not success:
#             if video_source == 0:
#                 print("Ignoring empty camera frame.")
#                 continue
#             else:
#                 print("End of video file. Re-opening the file.")
#                 cap.release()
#                 cap = cv2.VideoCapture(video_source)
#                 success, image = cap.read()
#                 if not success:
#                     print("Failed to re-open video. Waiting before retry...")
#                     socketio.sleep(1)
#                     continue

#         image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
#         image.flags.writeable = False
        
#         pose_results = pose.process(image)
#         hand_results = hands.process(image)

#         image.flags.writeable = True
#         image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

#         if pose_results.pose_landmarks:
#             mp_drawing.draw_landmarks(image, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
#             if detect_fall(pose_results.pose_landmarks.landmark):
#                 socketio.emit('alert', {'camera_id': camera_id, 'alert_type': 'fall_detected', 'timestamp': time.time()})
#                 cv2.putText(image, "FALL DETECTED", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
#             if detect_aggression(pose_results.pose_landmarks.landmark):
#                 socketio.emit('alert', {'camera_id': camera_id, 'alert_type': 'aggression_detected', 'timestamp': time.time()})
#                 cv2.putText(image, "AGGRESSION DETECTED", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

#         if hand_results.multi_hand_landmarks:
#             for hand_landmarks in hand_results.multi_hand_landmarks:
#                 mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
#             if detect_asl_help(hand_results.multi_hand_landmarks):
#                 socketio.emit('alert', {'camera_id': camera_id, 'alert_type': 'asl_help_detected', 'timestamp': time.time()})
#                 cv2.putText(image, "HELP SIGNAL DETECTED", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

#         # Convert to JPEG and emit to clients
#         try:
#             # Resize to reduce data size for smoother streaming
#             resized_image = cv2.resize(image, (640, 480))
            
#             # Higher quality JPEG encoding
#             encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
#             _, buffer = cv2.imencode('.jpg', resized_image, encode_param)
            
#             # Convert to base64 string on the backend for reliability
#             frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
#             socketio.emit('video_feed', {'camera_id': camera_id, 'frame': frame_base64})
#             print("Frame sent to frontend", end="\r")  # Print without newline, overwriting itself
            
#             # Add a small delay to prevent overwhelming the client
#             socketio.sleep(0.1)  # Slower rate for stability
#         except Exception as e:
#             print(f"Error encoding or sending frame: {e}")
#             socketio.sleep(0.3)

#     cap.release()

# # --- SocketIO Handlers ---
# @socketio.on('connect')
# def handle_connect():
#     print('Client connected')
#     # Inform the client the connection is ready
#     socketio.emit('server_ready', {'status': 'ready'})

# @socketio.on('client_ready')
# def handle_client_ready():
#     print('Client is ready to receive video')
    
# @socketio.on('disconnect')
# def handle_disconnect():
#     print('Client disconnected')

# # --- Routes ---
# @app.route('/')
# def index():
#     return render_template('index.html')

# # --- Main Application ---
# if __name__ == '__main__':
#     print("Starting server...")
    
#     video_source = 0  # Default to webcam
#     video_path = 'test_video.mp4'
    
#     if os.path.exists(video_path) and os.path.getsize(video_path) > 0:
#         print(f"Starting background task for video file: {video_path}")
#         video_source = video_path
#     else:
#         print(f"'{video_path}' not found or is empty. Starting background task for webcam.")
        
#     socketio.start_background_task(process_video, video_source)
    
#     socketio.run(app, debug=True, use_reloader=False, port=5000)


import eventlet
eventlet.monkey_patch()
import cv2
import mediapipe as mp
from flask import Flask, render_template
from flask_socketio import SocketIO, emit
import numpy as np
import time
import os
import base64


app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

# --- MediaPipe Initialization ---
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)

mp_drawing = mp.solutions.drawing_utils

# --- Detection Logic ---
def detect_fall(landmarks):
    nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
    left_heel = landmarks[mp_pose.PoseLandmark.LEFT_HEEL.value]
    right_heel = landmarks[mp_pose.PoseLandmark.RIGHT_HEEL.value]
    if nose.y > left_heel.y and nose.y > right_heel.y:
        return True
    return False

def detect_aggression(landmarks):
    # Placeholder logic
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

# --- Video Processing Core ---
def process_video(video_source=0):
    # On Windows, CAP_DSHOW can be more reliable for webcams.
    if isinstance(video_source, int):
        cap = cv2.VideoCapture(video_source, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(video_source)
    camera_id = "1"

    while True: # Loop indefinitely to handle stream
        if not cap.isOpened():
            print("Error: Camera not accessible. Re-initializing.")
            cap.release()
            cap = cv2.VideoCapture(video_source)
            socketio.sleep(2)
            continue

        success, image = cap.read()
        if not success:
            if video_source == 0:
                print("Ignoring empty camera frame.")
                continue
            else:
                print("End of video file. Re-opening the file.")
                cap.release()
                cap = cv2.VideoCapture(video_source)
                success, image = cap.read()
                if not success:
                    print("Failed to re-open video. Waiting before retry...")
                    socketio.sleep(1)
                    continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        
        pose_results = pose.process(image)
        hand_results = hands.process(image)

        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        if pose_results.pose_landmarks:
            mp_drawing.draw_landmarks(image, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            if detect_fall(pose_results.pose_landmarks.landmark):
                socketio.emit('alert', {'camera_id': camera_id, 'alert_type': 'fall_detected', 'timestamp': time.time()})
                cv2.putText(image, "FALL DETECTED", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            if detect_aggression(pose_results.pose_landmarks.landmark):
                socketio.emit('alert', {'camera_id': camera_id, 'alert_type': 'aggression_detected', 'timestamp': time.time()})
                cv2.putText(image, "AGGRESSION DETECTED", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        if hand_results.multi_hand_landmarks:
            for hand_landmarks in hand_results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(image, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            if detect_asl_help(hand_results.multi_hand_landmarks):
                socketio.emit('alert', {'camera_id': camera_id, 'alert_type': 'asl_help_detected', 'timestamp': time.time()})
                cv2.putText(image, "HELP SIGNAL DETECTED", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Convert to JPEG and emit to clients
        try:
            # Resize to reduce data size for smoother streaming
            resized_image = cv2.resize(image, (640, 480))
            
            # Higher quality JPEG encoding
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 85]
            _, buffer = cv2.imencode('.jpg', resized_image, encode_param)
            
            # Convert to base64 string on the backend for reliability
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            socketio.emit('video_feed', {'camera_id': camera_id, 'frame': frame_base64})
            print("Frame sent to frontend", end="\r")  # Print without newline, overwriting itself
            
            # Add a small delay to prevent overwhelming the client
            socketio.sleep(0.1)  # Slower rate for stability
        except Exception as e:
            print(f"Error encoding or sending frame: {e}")
            socketio.sleep(0.3)

    cap.release()

# --- SocketIO Handlers ---
@socketio.on('connect')
def handle_connect():
    print('Client connected')
    # Inform the client the connection is ready
    socketio.emit('server_ready', {'status': 'ready'})

@socketio.on('client_ready')
def handle_client_ready():
    print('Client is ready to receive video')
    
@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')

# --- Main Application ---
if __name__ == '__main__':
    print("Starting server...")
    
    video_source = 0  # Default to webcam
    video_path = 'test_video.mp4'
    
    if os.path.exists(video_path) and os.path.getsize(video_path) > 0:
        print(f"Starting background task for video file: {video_path}")
        video_source = video_path
    else:
        print(f"'{video_path}' not found or is empty. Starting background task for webcam.")
        
    socketio.start_background_task(process_video, video_source)
    
    socketio.run(app, debug=True, use_reloader=False, port=5000)
