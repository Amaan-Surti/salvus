# Salvus: real-time AI safety monitoring for CCTV

Most CCTV cameras only record; someone notices an incident hours later. Salvus watches live camera feeds and raises an alert the moment it sees a fall, a weapon, a fire, a fight, or a person silently signalling for help.

## What it detects

| Event | How |
|---|---|
| Fall | Pose keypoints: body angle and vertical speed; alerts when a person goes from upright to horizontal within about 1.5 s |
| Weapon | YOLOv8 detector trained on firearms and knives (`models/best.pt`) |
| Fire | YOLOv8 detector trained on fire and smoke (`models/fire.pt`) |
| Fight | Multi-person pose: close proximity plus rapid limb movement |
| Distress gesture | Both hands crossed above the head twice within 5 s |
| ASL "help" sign | MediaPipe hand landmarks (21 points per hand) |

The distress gesture and the ASL sign let someone ask for help without speaking, which matters in assault or abduction situations.

## How it works

```
[React UI :3000] <── WebSocket ──> [Flask-SocketIO :5000] <──> OpenCV + YOLOv8 + MediaPipe
                                            │
                                  one green thread per camera
```

- **Multi-camera:** each stream runs in its own eventlet green thread with isolated detection state, so alerts from one camera never leak into another.
- **Switchable engines:** MediaPipe (lightweight) or YOLOv8 (more accurate), or all models at once, with adjustable confidence and IoU thresholds.
- **Inputs:** live webcams, uploaded images, or uploaded video analysed frame by frame.
- **Alerts:** colour-coded by event type, timestamped log, and the stream border turns red while a threat is on screen.

## Run it

```bash
pip install -r requirements.txt
python salvus_backend.py            # Flask-SocketIO on :5000

cd salvus-ui && npm install && npm run dev
```

A single-file Streamlit version is in `streamlit_app.py` (`streamlit run streamlit_app.py`).

## Files

| File | What it is |
|---|---|
| `salvus_backend.py` | Flask-SocketIO server, multi-camera threads, all detectors |
| `salvus-ui/` | React (Vite) dashboard |
| `streamlit_app.py` | Streamlit version of the dashboard |
| `yolo_pose.py`, `v1.py`, `v2.py` | Pose-based fall, fight, cross-hands and ASL help logic (earlier iterations, merged into the backend) |
| `hand_gestures.py` | MediaPipe hand-landmark gesture recognition with sequence checking |
| `weapon.py` | Streamlit prototype of the YOLO weapon detector with spoken alerts |
| `audio_monitor.py` | Experimental audio keyword monitor (see `AUDIO_README.md`) |

## Roadmap

Audio distress keywords and scream detection, RTSP camera support, SMS/WhatsApp escalation, loitering and crowd-density analysis.

## Credits

Started at the ACM Hackathon 2025 at Navrachana University with [Pratham Sharma](https://github.com/pratham-069-069), whose early commits are in this history. I ([Amaan Surti](https://www.linkedin.com/in/amaan-surti-14b072206/)) built the detection models, the gesture logic, and the Streamlit and React versions.
