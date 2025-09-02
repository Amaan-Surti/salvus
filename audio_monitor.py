"""
Audio-based keyword detection using PvPorcupine.
This module detects shouted/spoken keywords like "help" and triggers alerts.
"""

import time
import threading
import queue
import struct
import os
from typing import Dict, List, Optional, Callable

try:
    import pvporcupine
    import pyaudio
    _PORCUPINE_AVAILABLE = True
except Exception:
    pvporcupine = None
    pyaudio = None
    _PORCUPINE_AVAILABLE = False

class AudioMonitor:
    def __init__(self,
                 access_key: str,
                 keywords: List[str] = ["help", "emergency"],
                 alert_callback: Optional[Callable] = None,
                 sensitivity: float = 0.5,
                 device_index: Optional[int] = None):
        """
        Initialize audio monitoring for keyword detection.
        
        Args:
            access_key: Picovoice AccessKey from console
            keywords: List of keywords to detect (must be supported by Porcupine)
            alert_callback: Function to call when keyword detected (gets keyword as arg)
            sensitivity: Detection sensitivity (0.0-1.0)
        """
        self.access_key = access_key
        self.keywords = keywords
        self.alert_callback = alert_callback
        self.sensitivity = sensitivity
        self.device_index = device_index

        # Runtime state
        self.porcupine = None
        self.pa = None
        self.audio_stream = None
        self.running = False
        self.thread = None
        self.alert_queue = queue.Queue()
        self.last_alert_time = 0
        self.alert_cooldown = 3.0  # seconds between alerts
        # Effective keywords used by Porcupine after validation/mapping
        self.effective_keywords = []
        # Last error message (for UI/diagnostics)
        self.last_error = None
    
    def start(self):
        """Start the audio monitoring in a separate thread."""
        if not _PORCUPINE_AVAILABLE:
            self.last_error = "PvPorcupine or PyAudio not available. Install with: pip install pvporcupine pyaudio"
            print(self.last_error)
            return False
        
        if self.running:
            return True
        
        try:
            # Get available built-in keywords
            available_keywords = pvporcupine.KEYWORDS
            print(f"Available keywords: {list(available_keywords)}")
            
            # Filter requested keywords to only use valid ones
            valid_keywords = []
            for keyword in self.keywords:
                if keyword.lower() in available_keywords:
                    valid_keywords.append(keyword.lower())
                else:
                    print(f"Warning: '{keyword}' is not a built-in keyword")
            
            # If no valid keywords, use a fallback
            if not valid_keywords:
                fallback_keyword = "porcupine"  # This is always available
                print(f"No valid keywords found. Using fallback: '{fallback_keyword}'")
                valid_keywords = [fallback_keyword]
            
            print(f"Using keywords: {valid_keywords}")
            
            # Initialize Porcupine with valid keywords
            sensitivities = [self.sensitivity] * len(valid_keywords)
            self.porcupine = pvporcupine.create(
                access_key=self.access_key,
                keywords=valid_keywords,
                sensitivities=sensitivities
            )
            
            # Store the actual keywords being used
            self.effective_keywords = valid_keywords
            
            # Initialize PyAudio with simpler device detection
            self.pa = pyaudio.PyAudio()
            
            # Try to find a working input device
            input_device_index = None
            
            # First, try the default input device
            try:
                default_info = self.pa.get_default_input_device_info()
                if default_info['maxInputChannels'] > 0:
                    input_device_index = default_info['index']
                    print(f"Using default input device: {default_info['name']}")
            except Exception as e:
                print(f"Could not get default input device: {e}")
            
            # If no default, find the first device with input channels
            if input_device_index is None:
                device_count = self.pa.get_device_count()
                for i in range(device_count):
                    try:
                        info = self.pa.get_device_info_by_index(i)
                        if info.get('maxInputChannels', 0) > 0:
                            input_device_index = i
                            print(f"Using input device {i}: {info['name']}")
                            break
                    except Exception:
                        continue
            
            if input_device_index is None:
                self.last_error = "No input devices found with microphone capabilities"
                print(self.last_error)
                self.cleanup()
                return False
            
            # Open audio stream
            try:
                self.audio_stream = self.pa.open(
                    rate=self.porcupine.sample_rate,
                    channels=1,
                    format=pyaudio.paInt16,
                    input=True,
                    input_device_index=input_device_index,
                    frames_per_buffer=self.porcupine.frame_length
                )
                print(f"Audio stream opened successfully at {self.porcupine.sample_rate} Hz")
            except Exception as e:
                self.last_error = f"Failed to open audio stream: {e}"
                print(self.last_error)
                self.cleanup()
                return False
            
            # Start the processing thread
            self.running = True
            self.thread = threading.Thread(target=self._audio_processing_loop)
            self.thread.daemon = True
            self.thread.start()
            
            print(f"Audio monitoring started successfully. Listening for keywords: {', '.join(self.effective_keywords)}")
            return True
        
        except Exception as e:
            self.last_error = f"Failed to start audio monitoring: {e}"
            print(self.last_error)
            self.cleanup()
            return False

    @staticmethod
    def list_input_devices() -> List[Dict[str, str]]:
        """Return a list of available input devices with index and name."""
        devices: List[Dict[str, str]] = []
        if not _PORCUPINE_AVAILABLE:
            return devices
        try:
            pa = pyaudio.PyAudio()
            count = pa.get_device_count()
            for i in range(count):
                info = pa.get_device_info_by_index(i)
                if info.get('maxInputChannels', 0) > 0:
                    devices.append({
                        'index': i,
                        'name': info.get('name', f'Device {i}')
                    })
            pa.terminate()
        except Exception:
            pass
        return devices
    
    def _audio_processing_loop(self):
        """Main audio processing loop that runs in a separate thread."""
        error_count = 0
        max_errors = 5
        
        while self.running:
            try:
                # Read a chunk of audio from the microphone
                pcm = self.audio_stream.read(self.porcupine.frame_length, exception_on_overflow=False)
                pcm = struct.unpack_from("h" * self.porcupine.frame_length, pcm)
                
                # Process the audio chunk with Porcupine
                keyword_index = self.porcupine.process(pcm)
                
                # Check if a keyword was detected
                if keyword_index >= 0:
                    # Map detected index to effective keyword label
                    if 0 <= keyword_index < len(self.effective_keywords):
                        detected_keyword = self.effective_keywords[keyword_index]
                    else:
                        detected_keyword = f"keyword_{keyword_index}"
                    now = time.time()
                    
                    # Apply cooldown to avoid multiple rapid alerts
                    if now - self.last_alert_time >= self.alert_cooldown:
                        self.last_alert_time = now
                        self.alert_queue.put(detected_keyword)
                        
                        if self.alert_callback:
                            self.alert_callback(detected_keyword)
                        else:
                            print(f"Keyword '{detected_keyword}' detected!")
                
                # Reset error counter on successful processing
                error_count = 0
                
            except IOError:
                # Common PyAudio error, often temporary
                error_count += 1
                time.sleep(0.1)
                if error_count > max_errors:
                    print("Too many audio processing errors, stopping.")
                    self.running = False
                    break
                    
            except Exception as e:
                print(f"Error in audio processing: {e}")
                error_count += 1
                time.sleep(0.5)
                if error_count > max_errors:
                    print("Too many audio processing errors, stopping.")
                    self.running = False
                    break
    
    def get_alerts(self) -> List[str]:
        """Get list of any keywords detected since last call."""
        alerts = []
        while not self.alert_queue.empty():
            alerts.append(self.alert_queue.get())
        return alerts
    
    def stop(self):
        """Stop the audio monitoring."""
        if not self.running:
            return
            
        self.running = False
        
        # Try to gracefully stop the thread
        try:
            if self.thread and self.thread.is_alive():
                self.thread.join(timeout=2.0)
        except Exception as e:
            print(f"Error stopping audio thread: {e}")
            
        # Always cleanup resources
        try:
            self.cleanup()
        except Exception as e:
            print(f"Error during cleanup: {e}")
            # Force cleanup to ensure resources are released
            self.audio_stream = None
            self.pa = None
            self.porcupine = None
    
    def cleanup(self):
        """Release resources."""
        if self.audio_stream:
            self.audio_stream.close()
            self.audio_stream = None
        
        if self.pa:
            self.pa.terminate()
            self.pa = None
        
        if self.porcupine:
            self.porcupine.delete()
            self.porcupine = None


# Simple example usage when run directly
if __name__ == "__main__":
    # Replace with your AccessKey from Picovoice Console
    ACCESS_KEY = "YOUR_ACCESS_KEY_HERE"
    
    def on_keyword_detected(keyword):
        print(f"ALERT! '{keyword}' was detected!")
    
    # Create and start the audio monitor
    monitor = AudioMonitor(
        access_key=ACCESS_KEY,
        keywords=["help", "emergency"],  # Use keywords available in pvporcupine.KEYWORDS or train custom ones
        alert_callback=on_keyword_detected,
        sensitivity=0.7  # Higher value = more sensitive detection
    )
    
    if monitor.start():
        try:
            print("Audio monitoring running. Press Ctrl+C to stop...")
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("Stopping audio monitoring...")
        finally:
            monitor.stop()
    else:
        print("Failed to start audio monitoring.")
