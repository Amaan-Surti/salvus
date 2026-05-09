import streamlit as st
from ultralytics import YOLO
import torch
import cv2
import os
import json
import tempfile
from PIL import Image
import time
import numpy as np
import pyttsx3
import threading

# --- MODEL AND DEVICE CONFIGURATION ---
MODEL_PATH = "models/best.pt" 
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- TEXT-TO-SPEECH (TTS) SETUP ---
class TTSManager:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.lock = threading.Lock()
    def speak(self, text):
        with self.lock:
            if not self.engine.isBusy():
                threading.Thread(target=self._speak_thread, args=(text,)).start()
    def _speak_thread(self, text):
        try:
            self.engine.say(text)
            self.engine.runAndWait()
        except RuntimeError:
            pass # Can happen if app closes during speech
        except Exception as e:
            print(f"TTS Error: {e}")

# Initialize TTS manager once
tts_manager = TTSManager()

# --- MODEL LOADING ---
@st.cache_resource
def load_yolo_model(model_path):
    """Loads a YOLO model from the specified path."""
    try:
        model = YOLO(model_path)
        model.to(device)
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_yolo_model(MODEL_PATH)

# --- HELPER FUNCTION FOR ASSISTIVE LOGIC (NOW WITH DISTANCE) ---
def generate_assistive_sentence(results, frame_shape):
    """
    Analyzes detection results to generate a prioritized, descriptive sentence
    that includes distance estimation.
    """
    if not results[0].boxes:
        return "The path appears clear. No objects detected.", []

    # --- Priority and Mapping ---
    grid_priority_map = { 4: 0, 1: 1, 3: 1, 5: 1, 7: 1, 0: 2, 2: 2, 6: 2, 8: 2 }
    grid_location_map = {
        0: "at the top left", 1: "at the top", 2: "at the top right",
        3: "to your left",   4: "in the center", 5: "to your right",
        6: "at the bottom left", 7: "at the bottom", 8: "at the bottom right"
    }
    
    h, w, _ = frame_shape
    frame_area = h * w
    grid_w, grid_h = w // 3, h // 3
    
    detected_objects = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        box_area = (x2 - x1) * (y2 - y1)
        
        # --- Simple Distance Estimation ---
        size_ratio = float(box_area / frame_area)
        distance = ""
        if size_ratio > 0.2: distance = "very close" # Takes up >20% of the view
        elif 0.05 < size_ratio <= 0.2: distance = "nearby" # Takes up 5-20%
        else: distance = "in the distance" # Takes up <5%
            
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        grid_index = int(cy // grid_h) * 3 + int(cx // grid_w)
        
        detected_objects.append({
            "name": model.names[int(box.cls[0])],
            "area": float(box_area),
            "grid": grid_index,
            "distance": distance
        })

    # Sort by grid priority, then by area (larger is more important)
    sorted_objects = sorted(detected_objects, key=lambda obj: (grid_priority_map.get(obj['grid'], 99), -obj['area']))
    top_3_objects = sorted_objects[:3]
    
    descriptions = []
    for obj in top_3_objects:
        location = grid_location_map.get(obj['grid'], "nearby")
        article = "an" if obj['name'][0] in "aeiou" else "a"
        descriptions.append(f"{obj['distance']} {article} {obj['name']} {location}")
    
    if not descriptions: return "The path appears clear.", top_3_objects
    sentence = "I see " + ", ".join(descriptions) + "."
    return sentence, top_3_objects

def draw_grid(frame):
    """Draws a 3x3 grid on the frame."""
    h, w, _ = frame.shape
    cv2.line(frame, (w//3, 0), (w//3, h), (0, 255, 0), 2); cv2.line(frame, (2*w//3, 0), (2*w//3, h), (0, 255, 0), 2)
    cv2.line(frame, (0, h//3), (w, h//3), (0, 255, 0), 2); cv2.line(frame, (0, 2*h//3), (w, 2*h//3), (0, 255, 0), 2)
    return frame

def display_image_full_width(image, **kwargs):
    """Render images across Streamlit versions (new and legacy API names)."""
    try:
        st.image(image, use_container_width=True, **kwargs)
    except TypeError:
        st.image(image, use_column_width=True, **kwargs)

def display_debug_objects(top_objects):
    """Render debug data without triggering dataframe/pyarrow paths."""
    st.text(json.dumps(top_objects, indent=2))

# --- STREAMLIT APP LAYOUT ---
st.title("Object Detection System")
st.write(f"Using Device: {device.upper()}")

if 'run_detection' not in st.session_state: st.session_state.run_detection = False

if model:
    st.sidebar.title("Configuration")
    confidence = st.sidebar.slider("Detection Confidence", 0.0, 1.0, 0.4, 0.05)
    source_choice = st.sidebar.selectbox("Choose Mode", ["Image", "Video", "Assistive Snapshot"])

    if source_choice == "Image":
        st.session_state.run_detection = False
        st.header("Image Detection")
        uploaded_image = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png", "bmp", "webp"])
        if uploaded_image:
            image = Image.open(uploaded_image).convert('RGB')
            frame = np.array(image)
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            display_image_full_width(image, caption="Uploaded Image")
            if st.button("Run Detection on Image"):
                with st.spinner("Processing image..."):
                    results = model(frame_bgr, conf=confidence, verbose=False)
                    sentence, top_objects = generate_assistive_sentence(results, frame_bgr.shape)
                    annotated_frame = results[0].plot()
                    annotated_frame_with_grid = draw_grid(annotated_frame)
                    
                    st.image(annotated_frame_with_grid, caption="Processed Image with Grid", channels="BGR")
                    st.success(f"**Analysis:** {sentence}")
                    tts_manager.speak(sentence) # SPEAK THE SENTENCE
                    with st.expander("See Top 3 Object Details (for debugging)"): display_debug_objects(top_objects)

    elif source_choice == "Video":
        st.session_state.run_detection = False
        st.header("Video Detection")
        uploaded_video = st.file_uploader("Upload a video...", type=["mp4", "avi", "mov", "mkv", "mpeg4"])
        
        if uploaded_video:
            # Save uploaded video to a temporary file
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_video.read())
            video_path = tfile.name
            
            st.video(video_path)
            
            if st.button("Run Detection on Video"):
                with st.spinner("Processing video... This may take a while."):
                    # Open video
                    cap = cv2.VideoCapture(video_path)
                    
                    if not cap.isOpened():
                        st.error("Error: Could not open video file.")
                    else:
                        # Get video properties
                        fps = int(cap.get(cv2.CAP_PROP_FPS))
                        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                        
                        # Create output video file
                        output_dir = "runs/detect/videos"
                        os.makedirs(output_dir, exist_ok=True)
                        output_path = os.path.join(output_dir, f"output_{int(time.time())}.mp4")
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                        
                        # Progress bar
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        frame_count = 0
                        while True:
                            ret, frame = cap.read()
                            if not ret:
                                break
                            
                            # Run detection
                            results = model(frame, conf=confidence, verbose=False)
                            annotated_frame = results[0].plot()
                            
                            # Write frame to output video
                            out.write(annotated_frame)
                            
                            frame_count += 1
                            # Update progress
                            progress = frame_count / total_frames
                            progress_bar.progress(progress)
                            status_text.text(f"Processing frame {frame_count}/{total_frames}")
                        
                        # Release resources
                        cap.release()
                        out.release()
                        
                        progress_bar.empty()
                        status_text.empty()
                        
                        st.success("Video processing complete!")
                        
                        # Display processed video
                        st.subheader("Processed Video")
                        st.video(output_path)
                        
                        # Provide download link
                        with open(output_path, 'rb') as f:
                            st.download_button(
                                label="Download Processed Video",
                                data=f,
                                file_name=f"detected_{uploaded_video.name}",
                                mime="video/mp4"
                            )
                
                # Clean up temporary file
                try:
                    os.unlink(video_path)
                except:
                    pass

    elif source_choice == "Assistive Snapshot":
        st.header("Assistive Snapshot Mode")
        st.info("This mode analyzes your surroundings every 7 seconds and provides an audio description.")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Start Assistive Mode", type="primary"): st.session_state.run_detection = True
        with col2:
            if st.button("Stop Assistive Mode"): st.session_state.run_detection = False
        
        image_placeholder = st.empty()
        text_placeholder = st.empty()

        if st.session_state.run_detection:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Error: Could not open webcam.")
                st.session_state.run_detection = False
            else:
                ret, frame = cap.read()
                cap.release()
                if ret:
                    frame = cv2.flip(frame, 1)
                    results = model(frame, conf=confidence, verbose=False)
                    sentence, top_objects = generate_assistive_sentence(results, frame.shape)
                    
                    annotated_frame = results[0].plot()
                    annotated_frame_with_grid = draw_grid(annotated_frame)
                    image_placeholder.image(annotated_frame_with_grid, caption="Processed Snapshot", channels="BGR")
                    text_placeholder.success(f"**Analysis:** {sentence}")
                    
                    tts_manager.speak(sentence) # SPEAK THE SENTENCE

                    with st.expander("See Top 3 Object Details (for debugging)"): display_debug_objects(top_objects)
                    
                    time.sleep(5)
                    st.rerun()
                else:
                    st.error("Failed to capture a frame from the webcam.")
                    st.session_state.run_detection = False
else:
    st.error("Model could not be loaded.")