import mediapipe as mp
import cv2
import time
import numpy as np
from datetime import datetime

# Initialize MediaPipe Hand solutions
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5)

# Gesture state tracking for emergency sequence
gesture_detected_once = False
first_gesture_timestamp = None
last_gesture_state = False

def calculate_finger_angles(landmarks):
    """Calculate angles for each finger to determine if they are extended or not"""
    
    # Get the coordinates of the wrist (base) landmark
    wrist = landmarks.landmark[mp_hands.HandLandmark.WRIST]
    
    # Dictionary to store finger angles
    finger_angles = {}
    
    # MCP - Metacarpophalangeal joint (knuckle)
    # PIP - Proximal Interphalangeal joint (middle joint)
    # DIP - Distal Interphalangeal joint (joint closest to tip)
    
    # Calculate angle for thumb (special case)
    thumb_cmc = landmarks.landmark[mp_hands.HandLandmark.THUMB_CMC]
    thumb_mcp = landmarks.landmark[mp_hands.HandLandmark.THUMB_MCP]
    thumb_ip = landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]
    thumb_tip = landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
    
    # Calculate angle at the IP joint
    vector1 = np.array([thumb_mcp.x - thumb_ip.x, thumb_mcp.y - thumb_ip.y])
    vector2 = np.array([thumb_tip.x - thumb_ip.x, thumb_tip.y - thumb_ip.y])
    
    # Normalize the vectors
    vector1 = vector1 / np.linalg.norm(vector1)
    vector2 = vector2 / np.linalg.norm(vector2)
    
    # Calculate angle using dot product
    dot_product = np.clip(np.dot(vector1, vector2), -1.0, 1.0)
    angle = np.arccos(dot_product) * 180 / np.pi
    
    finger_angles['THUMB'] = angle
    
    # Calculate angles for other fingers
    finger_names = ['INDEX', 'MIDDLE', 'RING', 'PINKY']
    
    for i, name in enumerate(finger_names):
        # Get landmarks for current finger
        mcp = landmarks.landmark[mp_hands.HandLandmark.WRIST.value + 1 + i*4]
        pip = landmarks.landmark[mp_hands.HandLandmark.WRIST.value + 2 + i*4]
        dip = landmarks.landmark[mp_hands.HandLandmark.WRIST.value + 3 + i*4]
        tip = landmarks.landmark[mp_hands.HandLandmark.WRIST.value + 4 + i*4]
        
        # Calculate angle at PIP joint
        vector1 = np.array([mcp.x - pip.x, mcp.y - pip.y])
        vector2 = np.array([dip.x - pip.x, dip.y - pip.y])
        
        # Normalize vectors
        vector1 = vector1 / np.linalg.norm(vector1)
        vector2 = vector2 / np.linalg.norm(vector2)
        
        # Calculate angle
        dot_product = np.clip(np.dot(vector1, vector2), -1.0, 1.0)
        angle = np.arccos(dot_product) * 180 / np.pi
        
        finger_angles[name] = angle
    
    return finger_angles

def detect_gesture(hand_landmarks):
    """
    Detects specific hand gestures based on finger positions
    Returns the name of the detected gesture or None
    """
    # Calculate finger angles
    angles = calculate_finger_angles(hand_landmarks)
    
    # Get landmark positions
    landmarks = hand_landmarks.landmark
    
    # Check if thumb is extended outward (hitchhike position)
    thumb_extended = angles['THUMB'] > 35
    
    # Check if fingers are extended or bent
    # A small angle indicates a bent finger
    index_extended = angles['INDEX'] > 160
    middle_extended = angles['MIDDLE'] > 160
    ring_extended = angles['RING'] > 160
    pinky_extended = angles['PINKY'] > 160
    
    # SOS Gesture: Only thumb and pinky extended (🤙)
    if thumb_extended and not index_extended and not middle_extended and not ring_extended and pinky_extended:
        return "HELP_SOS"
    
    # Fist/Help Gesture: All fingers closed
    elif not thumb_extended and not index_extended and not middle_extended and not ring_extended and not pinky_extended:
        return "HELP_FIST"
    
    # Peace sign: Index and middle fingers extended
    elif not thumb_extended and index_extended and middle_extended and not ring_extended and not pinky_extended:
        return "PEACE"
    
    # Thumbs up: Only thumb extended
    elif thumb_extended and not index_extended and not middle_extended and not ring_extended and not pinky_extended:
        # Check thumb is pointing up (y-coordinate of thumb tip is less than thumb mcp)
        thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
        thumb_mcp = landmarks[mp_hands.HandLandmark.THUMB_MCP]
        if thumb_tip.y < thumb_mcp.y:
            return "THUMBS_UP"
    
    # No recognized gesture
    return None

def check_gesture_sequence(gesture):
    """
    Track gesture sequence for emergency detection
    Returns True if emergency sequence is completed
    """
    global gesture_detected_once, first_gesture_timestamp, last_gesture_state
    
    current_time = datetime.now()
    
    # Only track HELP gestures (SOS or FIST)
    if not (gesture == "HELP_SOS" or gesture == "HELP_FIST"):
        return False
    
    # First help gesture detection
    if not gesture_detected_once:
        gesture_detected_once = True
        first_gesture_timestamp = current_time
        last_gesture_state = True
        return False
    
    # Already in progress
    else:
        # Check if we've timed out (5 second window)
        if (current_time - first_gesture_timestamp).total_seconds() > 5:
            # Reset sequence if too much time has passed
            gesture_detected_once = False
            first_gesture_timestamp = None
            last_gesture_state = False
            # Start a new sequence
            gesture_detected_once = True
            first_gesture_timestamp = current_time
            last_gesture_state = True
            return False
            
        # Still within time window and gesture was performed again after being released
        if not last_gesture_state:
            # This is the second occurrence of the help gesture!
            last_gesture_state = True
            # Reset for next potential emergency
            gesture_detected_once = False
            first_gesture_timestamp = None
            return True
        
        # Gesture is still being held
        return False

def process_hand_frame(frame):
    """Process a frame for hand gesture detection"""
    processed_frame = frame.copy()
    alerts = []
    
    # Convert frame to RGB (for MediaPipe)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Process the frame with MediaPipe Hands
    results = hands.process(frame_rgb)
    
    # Add timestamp to frame
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(processed_frame, timestamp, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                1, (0, 255, 0), 2, cv2.LINE_AA)
    
    # Draw hand landmarks and detect gestures
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw hand landmarks on frame
            mp_drawing.draw_landmarks(
                processed_frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style())
            
            # Extract hand gestures
            gesture = detect_gesture(hand_landmarks)
            if gesture:
                # Check for emergency sequence
                is_emergency = check_gesture_sequence(gesture)
                
                if is_emergency:
                    alerts.append("EMERGENCY ALERT! Help gesture sequence detected")
                    cv2.putText(processed_frame, "EMERGENCY ALERT!", (10, 90), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3, cv2.LINE_AA)
                
                # Show detected gesture
                cv2.putText(processed_frame, f"Gesture: {gesture}", (10, 60), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 165, 0), 2, cv2.LINE_AA)
    
    # Add help status to frame if sequence in progress
    global gesture_detected_once, first_gesture_timestamp
    if gesture_detected_once and first_gesture_timestamp:
        time_elapsed = (datetime.now() - first_gesture_timestamp).total_seconds()
        remaining = max(0, 5 - time_elapsed)
        
        # Add status text
        status_text = f"HELP gesture detected once. Repeat within {remaining:.1f}s to confirm emergency"
        cv2.putText(processed_frame, status_text, 
                   (10, processed_frame.shape[0] - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2, cv2.LINE_AA)
                   
        # Add visual indicator
        cv2.circle(processed_frame, (processed_frame.shape[1] - 30, 30), 15, (0, 165, 255), -1)
    
    return processed_frame, alerts
