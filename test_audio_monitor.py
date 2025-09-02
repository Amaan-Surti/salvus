#!/usr/bin/env python3
"""
Test script for audio-based keyword detection.
Run this script to test if your microphone and PvPorcupine setup are working correctly.
"""

import os
import sys
import time
import json
import argparse
from typing import List

try:
    from audio_monitor import AudioMonitor, _PORCUPINE_AVAILABLE
except ImportError:
    print("Error: Failed to import AudioMonitor. Please ensure you have installed pvporcupine and pyaudio.")
    print("Install with: pip install pvporcupine pyaudio")
    sys.exit(1)

def load_config():
    """Load configuration from config.json file."""
    try:
        with open('config.json', 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        # Return default config if file not found or invalid
        return {
            "audio_monitor": {
                "enabled": True,
                "access_key": "YOUR_ACCESS_KEY_HERE",
                "keywords": ["help", "emergency"],
                "sensitivity": 0.7,
                "alert_cooldown": 3.0
            }
        }

def on_keyword_detected(keyword: str):
    """Callback for when a keyword is detected."""
    print(f"\n🚨 ALERT! Keyword '{keyword}' detected! 🚨\n")

def test_audio_monitor(access_key: str, 
                       keywords: List[str], 
                       sensitivity: float = 0.7, 
                       duration: int = 30):
    """
    Test the audio monitor functionality.
    
    Args:
        access_key: Picovoice Access Key
        keywords: List of keywords to detect
        sensitivity: Detection sensitivity (0.0-1.0)
        duration: How many seconds to run the test
    """
    if not _PORCUPINE_AVAILABLE:
        print("Error: PvPorcupine or PyAudio is not available.")
        print("Please install required packages: pip install pvporcupine pyaudio")
        return False
    
    print(f"Starting audio monitoring test for {duration} seconds...")
    print(f"Listening for keywords: {', '.join(keywords)}")
    
    # Create audio monitor
    monitor = AudioMonitor(
        access_key=access_key,
        keywords=keywords,
        alert_callback=on_keyword_detected,
        sensitivity=sensitivity
    )
    
    # Start monitoring
    if not monitor.start():
        print("Failed to start audio monitoring. Check your microphone and access key.")
        return False
    
    print("Monitoring active. Try saying one of the keywords clearly...")
    print(f"Test will run for {duration} seconds. Press Ctrl+C to stop earlier.")
    
    try:
        # Run for specified duration
        start_time = time.time()
        while time.time() - start_time < duration:
            # Print a spinner to show activity
            for c in '|/-\\':
                sys.stdout.write(f'\rListening for keywords... {c}')
                sys.stdout.flush()
                time.sleep(0.2)
            
    except KeyboardInterrupt:
        print("\nTest interrupted by user.")
    
    # Stop monitoring
    monitor.stop()
    print("\nTest completed. Audio monitoring stopped.")
    return True

def main():
    parser = argparse.ArgumentParser(description="Test audio-based keyword detection")
    parser.add_argument("--access-key", help="Picovoice Access Key")
    parser.add_argument("--keywords", nargs="+", help="Keywords to detect")
    parser.add_argument("--sensitivity", type=float, default=0.7, help="Detection sensitivity (0.0-1.0)")
    parser.add_argument("--duration", type=int, default=30, help="Test duration in seconds")
    args = parser.parse_args()
    
    # Load config
    config = load_config()
    
    # Use command line arguments or fall back to config
    access_key = args.access_key or config["audio_monitor"]["access_key"]
    keywords = args.keywords or config["audio_monitor"]["keywords"]
    sensitivity = args.sensitivity or config["audio_monitor"]["sensitivity"]
    
    if access_key == "YOUR_ACCESS_KEY_HERE":
        print("Error: Please provide a valid Picovoice Access Key.")
        print("You can specify it with --access-key or update config.json")
        sys.exit(1)
    
    # Run test
    test_audio_monitor(access_key, keywords, sensitivity, args.duration)

if __name__ == "__main__":
    main()
