# Audio-based Keyword Detection for Smart Monitoring

This feature adds audio keyword detection to the Smart Monitoring system, allowing the detection of spoken keywords like "help" or "emergency" to trigger alerts.

## Installation

The audio detection feature requires additional libraries:

```bash
pip install pvporcupine pyaudio
```

On Windows, if you have issues installing PyAudio, you may need to install it from a wheel file:

```bash
pip install pipwin
pipwin install pyaudio
```

## Setup

1. Get a free Picovoice Access Key:
   - Sign up at [Picovoice Console](https://console.picovoice.ai/)
   - Create a new access key
   - Copy the key

2. Update your configuration:
   - Edit the `config.json` file
   - Replace "YOUR_ACCESS_KEY_HERE" with your actual access key
   - Customize the keywords and sensitivity if needed

```json
{
    "audio_monitor": {
        "enabled": true,
        "access_key": "YOUR_ACCESS_KEY_HERE",
        "keywords": ["help", "emergency"],
        "sensitivity": 0.7,
        "alert_cooldown": 3.0
    }
}
```

## Testing Audio Detection

You can test the audio detection independently using the included test script:

```bash
python test_audio_monitor.py --access-key YOUR_ACCESS_KEY_HERE --keywords help emergency --duration 60
```

This will run a 60-second test of the audio monitoring system, listening for the specified keywords.

## Using with the Main Application

1. Start the Streamlit app:
   ```bash
   streamlit run streamlit_app.py
   ```

2. In the sidebar, check "Enable Audio Keyword Detection"
3. Expand "Audio Detection Settings" to configure:
   - Enter your Picovoice Access Key
   - Select keywords to detect
   - Adjust detection sensitivity

4. Use your chosen input source (webcam, video file) as normal
5. The system will now monitor both video and audio for alerts

## Available Keywords

The following built-in keywords are available with PvPorcupine:
- porcupine
- bumblebee  
- blueberry
- computer
- jarvis
- hey google
- ok google
- alexa
- hey siri
- americano
- terminator
- grapefruit
- grasshopper
- picovoice
- pico clock
- hey barista

**Note:** Keywords like "help" and "emergency" are NOT built-in keywords and will cause initialization to fail. The system will automatically fall back to "porcupine" if invalid keywords are specified.

For custom keywords like "help" or "emergency", you would need to train your own on the Picovoice Console and use the .ppn files.

## Troubleshooting

- **No audio detection**: Make sure your microphone is working and properly connected
- **"Access key not found" error**: Double-check your access key is correct in config.json
- **High false positives**: Lower the sensitivity value (try 0.5 or 0.6)
- **Missing detections**: Increase sensitivity (try 0.8 or 0.9) and speak more clearly
