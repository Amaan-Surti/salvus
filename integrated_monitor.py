"""
Audio monitoring integration for Smart Monitoring system.

This module integrates PvPorcupine-based audio keyword detection 
with the existing video-based monitoring system.
"""

import time
import threading
import sys
import os
import platform
from typing import Dict, List, Optional

# Only import signal on platforms where it's fully supported
try:
    import signal
    _SIGNAL_AVAILABLE = True
except (ImportError, AttributeError):
    _SIGNAL_AVAILABLE = False

# Import the audio monitor
from audio_monitor import AudioMonitor, _PORCUPINE_AVAILABLE

# Import YOLO pose detection for integrated monitoring
from yolo_pose import process_frame_with_yolo

class IntegratedMonitor:
    def __init__(self, 
                 access_key: str,
                 keywords: List[str] = ["help", "emergency"],
                 sensitivity: float = 0.7,
                 enable_audio: bool = True,
                 enable_video: bool = True,
                 device_index: Optional[int] = None):
        """
        Initialize an integrated monitoring system with both audio and video.
        
        Args:
            access_key: Picovoice AccessKey for PvPorcupine
            keywords: List of keywords to detect
            sensitivity: Detection sensitivity (0.0-1.0)
            enable_audio: Whether to enable audio monitoring
            enable_video: Whether to enable video monitoring
            device_index: Audio device index (optional)
        """
        self.enable_audio = enable_audio
        self.enable_video = enable_video
        self.audio_monitor = None
        self.running = False
        self.alerts = []
        self.video_state = {}  # YOLO state dictionary
        self.device_index = device_index
        
        # Initialize audio monitor if enabled and available
        if enable_audio and _PORCUPINE_AVAILABLE:
            def on_keyword_detected(keyword):
                alert_msg = f"AUDIO ALERT! '{keyword}' detected!"
                self.alerts.append(alert_msg)
                print(f"\n{alert_msg}\n")
            
            self.audio_monitor = AudioMonitor(
                access_key=access_key,
                keywords=keywords,
                alert_callback=on_keyword_detected,
                sensitivity=sensitivity,
                device_index=device_index
            )
        elif enable_audio and not _PORCUPINE_AVAILABLE:
            print("Warning: PvPorcupine is not installed. Audio monitoring disabled.")
            print("Install with: pip install pvporcupine pyaudio")
    
    def start(self):
        """Start the integrated monitoring system."""
        self.running = True
        
        # Start audio monitoring if enabled
        if self.enable_audio and self.audio_monitor:
            audio_started = self.audio_monitor.start()
            if not audio_started:
                print("Failed to start audio monitoring.")
                return False
            else:
                print(f"Audio monitoring started. Listening for keywords.")
        
        # Only set up signal handler in standalone mode, never in Streamlit
        # Skip entirely for Windows platforms or web environments
        is_standalone = __name__ == "__main__"
        is_windows = platform.system() == "Windows"
        
        # Only set up signals if we're running as the main script,
        # not on Windows, and signals are available
        if is_standalone and not is_windows and _SIGNAL_AVAILABLE:
            try:
                def signal_handler(sig, frame):
                    print("\nShutting down monitoring...")
                    self.stop()
                    sys.exit(0)
                    
                # Only try to set up signal handler in appropriate environments
                signal.signal(signal.SIGINT, signal_handler)
            except Exception:
                # Silently ignore any signal handling errors
                pass
        
        return True
    
    def stop(self):
        """Stop the integrated monitoring system."""
        self.running = False
        
        # Stop audio monitoring
        if self.audio_monitor:
            self.audio_monitor.stop()
    
    def process_frame(self, frame, source_mode="webcam", video_fps=0):
        """
        Process a video frame with the integrated monitoring system.
        
        Args:
            frame: Video frame as numpy array (BGR format)
            source_mode: 'webcam' or 'video'
            video_fps: FPS of video source (if known)
        
        Returns:
            annotated_frame, alerts, updated_state
        """
        # Process frame with YOLO pose detection
        if self.enable_video:
            annotated, video_alerts, self.video_state = process_frame_with_yolo(
                frame, self.video_state, source_mode, video_fps
            )
        else:
            annotated = frame.copy()
            video_alerts = []
        
        # Get audio alerts if available
        audio_alerts = []
        if self.enable_audio and self.audio_monitor:
            audio_alerts = self.audio_monitor.get_alerts()
            
        # Combine alerts
        frame_alerts = video_alerts + [f"AUDIO: {a}" for a in audio_alerts]
        self.alerts.extend(frame_alerts)
        
        return annotated, frame_alerts, self.video_state

# Example usage when run directly
if __name__ == "__main__":
    import cv2
    
    # Replace with your AccessKey from Picovoice Console
    ACCESS_KEY = "YOUR_ACCESS_KEY_HERE"
    
    # Create the integrated monitor
    monitor = IntegratedMonitor(
        access_key=ACCESS_KEY,
        keywords=["help", "emergency"],
        sensitivity=0.7,
        enable_audio=True,
        enable_video=True
    )
    
    # Start the monitor
    monitor.start()
    
    try:
        # Open webcam for testing
        cap = cv2.VideoCapture(0)
        
        # Check if webcam is opened successfully
        if not cap.isOpened():
            print("Error: Cannot open webcam")
            sys.exit()
            
        print("Press Ctrl+C to stop monitoring")
        while True:
            # Capture frame-by-frame
            ret, frame = cap.read()
            if not ret:
                print("Error: Cannot read frame")
                break
                
            # Process the frame
            processed_frame, alerts, _ = monitor.process_frame(frame)
            
            # Display the processed frame
            cv2.imshow('Integrated Monitoring', processed_frame)
            
            # Break loop on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    finally:
        # Clean up resources
        monitor.stop()
        if 'cap' in locals() and cap.isOpened():
            cap.release()
        cv2.destroyAllWindows()
