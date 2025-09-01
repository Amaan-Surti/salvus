Co-pilot Instructions: Intelligent Campus Safety Monitoring
This document outlines the plan, architecture, and features for a hackathon project. The goal is to provide a complete context for AI-assisted code generation.

1. Project Goal & Vision
We are building an Intelligent Campus Safety Monitoring system. The vision is to create a proactive security platform that uses AI to automatically detect visual and gestural signs of distress, allowing for faster emergency response.

This project is for a hackathon in Vadodara, Gujarat, India. The solution should address real-world safety concerns on a university campus and be presentable to a panel of judges, scoring high on Innovation, Impact, and Feasibility.

2. Core Features (MVP for Hackathon)
The project will focus on implementing two primary, high-impact detection features, plus a dashboard to display the results.

Physical Distress Detection:

Fall Detection: The system will identify when a person collapses, indicating a potential medical emergency.

Aggression Detection: The system will identify the bio-mechanics of a physical altercation (e.g., punching or shoving motions).

Discreet Help Signal Detection (The "Wow" Factor):

ASL "Help" Sign: The system will recognize a simplified American Sign Language (ASL) gesture for "help" (a thumbs-up gesture). This provides a silent, accessible way for individuals to signal for help, especially those who are deaf, hard-of-hearing, or cannot speak.

Real-time Alerting Dashboard:

A web-based dashboard will display multiple simulated camera feeds.

When an anomaly is detected in a feed, that feed will be visually highlighted (e.g., with a red border) and an alert will be logged.

3. Technical Architecture
The system will follow a client-server model, developed and demonstrated locally.

Backend (Python): This is the core engine. It will handle all video processing and AI analysis. It reads video streams (from files or a live webcam), runs the detection models, and identifies anomalies. It does not serve the frontend files.

Frontend (React): This is the user interface. It is a "dumb" client responsible only for displaying the video feeds and listening for alerts from the backend. It does not perform any AI processing.

Communication: The backend will communicate with the frontend in real-time using WebSockets. When the backend detects an event, it will push an alert message to all connected frontend clients.

4. Tech Stack
Backend:

Language: Python

Web Framework: Flask

AI / Computer Vision: MediaPipe, OpenCV-Python

Real-time Communication: Flask-SocketIO

Frontend:

Framework: streamlit


Development Environment:

VS Code (Local Development)

5. Key Implementation Logic & Algorithms
This is the core logic the AI needs to implement.

Fall & Aggression Detection Logic (using MediaPipe Pose)
Initialize MediaPipe's Pose model.

For each video frame, detect human poses to get the 33 skeletal keypoints.

Fall Detection:

Calculate the vertical velocity of the hip or torso keypoints.

If the velocity exceeds a certain threshold (a rapid downward movement) AND the final orientation of the person is horizontal (small vertical distance between head and feet), trigger a "fall_detected" alert.

Aggression Detection:

Track the velocity of a person's wrist keypoints.

If a wrist's velocity is very high and its path is directed towards another detected person's head or torso keypoints, trigger an "aggression_detected" alert.

ASL "Help" Sign Logic (using MediaPipe Hand Landmarker)
Initialize MediaPipe's Hand Landmarker model.

For each video frame, detect hands to get the 21 hand keypoints.

"Help" Sign Logic (Simplified to Thumbs-Up):

Check the vertical (y) coordinates of the finger keypoints.

IF the thumb_tip keypoint is above the thumb_ip (knuckle) keypoint,

AND the index_finger_tip, middle_finger_tip, ring_finger_tip, and pinky_tip are all below their respective top knuckles,

THEN trigger an "asl_help_detected" alert.

Alerting Mechanism (WebSockets)
When a detection is triggered, the Python backend should emit a WebSocket event.

The event should be a JSON object with a clear structure, for example:

JSON

{
  "camera_id": 1,
  "alert_type": "fall_detected",
  "timestamp": "2025-09-01T18:21:46Z"
}
6. Demonstration Plan
The code should support two modes for demonstration:

Pre-recorded Mode: The Python backend reads from a local video file (.mp4). This is for the controlled part of the demo.

Live Mode: The Python backend reads directly from the computer's webcam (cv2.VideoCapture(0)). This is for the live "wow factor" part of the demo.