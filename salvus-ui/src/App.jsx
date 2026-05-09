import { useState, useEffect, useCallback, useRef } from 'react';
import './App.css';
import { getSocket, fetchEngines, fetchCameras, processImage, processVideo } from './api';

/* ═══════════════════════════════════════════════════════════════════════
   SALVUS — Smart Surveillance System
   React UI with multi-camera support
   ═══════════════════════════════════════════════════════════════════════ */

const ENGINES = [
  'MediaPipe Pose',
  'YOLOv8-Pose (Ultralytics)',
  'All Models (Weapon + Fire + YOLOv8-Pose)',
  'YOLO Weapon (best.pt)',
  'YOLO Fire (fire.pt)',
];

function classifyAlert(msg) {
  const m = msg.toLowerCase();
  if (m.includes('fall')) return 'fall';
  if (m.includes('weapon')) return 'weapon';
  if (m.includes('fire')) return 'fire';
  if (m.includes('help') || m.includes('asl')) return 'help';
  if (m.includes('fight')) return 'fight';
  if (m.includes('audio')) return 'audio';
  return 'default';
}

function alertIcon(type) {
  const icons = {
    fall: '⬇️', weapon: '🔫', fire: '🔥', help: '🆘',
    fight: '⚔️', audio: '🎤', default: '⚠️',
  };
  return icons[type] || '⚠️';
}

// ── App Component ────────────────────────────────────────────────────
export default function App() {
  const [connected, setConnected] = useState(false);
  const [source, setSource] = useState('webcam'); // webcam | image | video
  const [engine, setEngine] = useState(ENGINES[0]);
  const [conf, setConf] = useState(0.5);
  const [iou, setIou] = useState(0.55);
  const [cameras, setCameras] = useState([]);
  const [selectedCams, setSelectedCams] = useState([]);
  const [loadingCams, setLoadingCams] = useState(false);
  const [streams, setStreams] = useState({}); // stream_id -> { frame, alerts }
  const [activeStreamIds, setActiveStreamIds] = useState([]); // list of stream_ids
  const [allAlerts, setAllAlerts] = useState([]);
  const [streaming, setStreaming] = useState(false);

  // Image / Video state
  const [imageResult, setImageResult] = useState(null);
  const [videoResult, setVideoResult] = useState(null);
  const [processing, setProcessing] = useState(false);
  const [uploadProgress, setUploadProgress] = useState('');

  const socketRef = useRef(null);
  const fileInputRef = useRef(null);

  // ── Socket setup ────────────────────────────────────────────────
  useEffect(() => {
    const socket = getSocket();
    socketRef.current = socket;

    socket.on('connect', () => setConnected(true));
    socket.on('disconnect', () => setConnected(false));

    socket.on('frame', (data) => {
      setStreams(prev => ({
        ...prev,
        [data.stream_id]: {
          frame: data.frame,
          alerts: data.alerts || [],
          timestamp: data.timestamp,
        },
      }));
      if (data.alerts && data.alerts.length > 0) {
        setAllAlerts(prev => {
          const newAlerts = data.alerts.map(a => ({
            id: Date.now() + Math.random(),
            message: a,
            time: data.timestamp,
            type: classifyAlert(a),
          }));
          return [...newAlerts, ...prev].slice(0, 200);
        });
      }
    });

    socket.on('stream_started', (data) => {
      setActiveStreamIds(prev => [...prev, data.stream_id]);
    });

    socket.on('stream_stopped', (data) => {
      setActiveStreamIds(prev => prev.filter(id => id !== data.stream_id));
      setStreams(prev => {
        const next = { ...prev };
        delete next[data.stream_id];
        return next;
      });
    });

    socket.on('stream_error', (data) => {
      setAllAlerts(prev => [{
        id: Date.now(),
        message: `Stream Error: ${data.error}`,
        time: new Date().toLocaleTimeString(),
        type: 'default',
      }, ...prev]);
    });

    return () => {
      socket.off('connect');
      socket.off('disconnect');
      socket.off('frame');
      socket.off('stream_started');
      socket.off('stream_stopped');
      socket.off('stream_error');
    };
  }, []);

  // ── Fetch cameras ───────────────────────────────────────────────
  const loadCameras = useCallback(async () => {
    setLoadingCams(true);
    try {
      const cams = await fetchCameras();
      setCameras(cams);
      if (cams.length > 0 && selectedCams.length === 0) {
        setSelectedCams([cams[0].index]);
      }
    } catch {
      setCameras([]);
    }
    setLoadingCams(false);
  }, []);

  useEffect(() => {
    if (source === 'webcam') loadCameras();
  }, [source, loadCameras]);

  // ── Camera selection ────────────────────────────────────────────
  const toggleCam = (idx) => {
    setSelectedCams(prev =>
      prev.includes(idx) ? prev.filter(i => i !== idx) : [...prev, idx]
    );
  };

  // ── Start / Stop streams ───────────────────────────────────────
  const startStreaming = () => {
    const socket = socketRef.current;
    if (!socket || selectedCams.length === 0) return;
    selectedCams.forEach(camIdx => {
      socket.emit('start_stream', {
        cam_index: camIdx,
        engine,
        conf,
        iou,
      });
    });
    setStreaming(true);
  };

  const stopStreaming = () => {
    const socket = socketRef.current;
    if (!socket) return;
    socket.emit('stop_all_streams');
    setStreaming(false);
    setActiveStreamIds([]);
    setStreams({});
  };

  // ── Image upload ────────────────────────────────────────────────
  const handleImageUpload = async (file) => {
    if (!file) return;
    setProcessing(true);
    setUploadProgress('Processing image...');
    setImageResult(null);
    try {
      const result = await processImage(file, engine, conf, iou);
      setImageResult(result);
      if (result.alerts && result.alerts.length > 0) {
        setAllAlerts(prev => [
          ...result.alerts.map(a => ({
            id: Date.now() + Math.random(),
            message: a,
            time: new Date().toLocaleTimeString(),
            type: classifyAlert(a),
          })),
          ...prev,
        ].slice(0, 200));
      }
    } catch (err) {
      setAllAlerts(prev => [{
        id: Date.now(),
        message: `Image processing failed: ${err.message}`,
        time: new Date().toLocaleTimeString(),
        type: 'default',
      }, ...prev]);
    }
    setProcessing(false);
    setUploadProgress('');
  };

  // ── Video upload ────────────────────────────────────────────────
  const handleVideoUpload = async (file) => {
    if (!file) return;
    setProcessing(true);
    setUploadProgress('Uploading and processing video... This may take a while.');
    setVideoResult(null);
    try {
      const result = await processVideo(file, engine, conf, iou);
      setVideoResult(result);
      if (result.alerts && result.alerts.length > 0) {
        setAllAlerts(prev => [
          ...result.alerts.map(a => ({
            id: Date.now() + Math.random(),
            message: a,
            time: new Date().toLocaleTimeString(),
            type: classifyAlert(a),
          })),
          ...prev,
        ].slice(0, 200));
      }
    } catch (err) {
      setAllAlerts(prev => [{
        id: Date.now(),
        message: `Video processing failed: ${err.message}`,
        time: new Date().toLocaleTimeString(),
        type: 'default',
      }, ...prev]);
    }
    setProcessing(false);
    setUploadProgress('');
  };

  // ── File drop handler ──────────────────────────────────────────
  const [dragging, setDragging] = useState(false);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    setDragging(false);
    const files = e.dataTransfer?.files;
    if (files && files.length > 0) {
      const file = files[0];
      if (source === 'image') handleImageUpload(file);
      else if (source === 'video') handleVideoUpload(file);
    }
  }, [source, engine, conf, iou]);

  const handleFileChange = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (source === 'image') handleImageUpload(file);
    else if (source === 'video') handleVideoUpload(file);
  };

  // ── Clear alerts ────────────────────────────────────────────────
  const clearAlerts = () => setAllAlerts([]);

  // ── Determine if YOLO settings should show ──────────────────────
  const showYoloSettings = engine !== 'MediaPipe Pose';

  return (
    <>
      {/* ── Navbar ─────────────────────────────────────────────────── */}
      <nav className="navbar">
        <div className="navbar-brand">
          <div>
            <div className="navbar-logo">SALVUS</div>
            <div className="navbar-subtitle">Smart Surveillance System</div>
          </div>
        </div>
        <div className="navbar-status">
          <div className="status-indicator">
            <span className={`status-dot ${connected ? '' : 'offline'}`}></span>
            {connected ? 'Backend Connected' : 'Disconnected'}
          </div>
        </div>
      </nav>

      {/* ── Layout ─────────────────────────────────────────────────── */}
      <div className="app-layout">
        {/* ── Sidebar ────────────────────────────────────────────── */}
        <aside className="sidebar">
          {/* Source selection */}
          <div className="sidebar-section">
            <div className="sidebar-title">
              <span className="icon">📡</span> Input Source
            </div>
            <div className="source-tabs">
              <button
                className={`source-tab ${source === 'webcam' ? 'active' : ''}`}
                onClick={() => { setSource('webcam'); setImageResult(null); setVideoResult(null); }}
              >📷 Webcam</button>
              <button
                className={`source-tab ${source === 'image' ? 'active' : ''}`}
                onClick={() => { setSource('image'); stopStreaming(); setVideoResult(null); }}
              >🖼️ Image</button>
              <button
                className={`source-tab ${source === 'video' ? 'active' : ''}`}
                onClick={() => { setSource('video'); stopStreaming(); setImageResult(null); }}
              >🎬 Video</button>
            </div>
          </div>

          {/* Engine selection */}
          <div className="sidebar-section">
            <div className="sidebar-title">
              <span className="icon">🧠</span> Detection Engine
            </div>
            <div className="form-group">
              <select
                className="form-select"
                value={engine}
                onChange={e => setEngine(e.target.value)}
              >
                {ENGINES.map(e => (
                  <option key={e} value={e}>{e}</option>
                ))}
              </select>
            </div>

            {showYoloSettings && (
              <>
                <div className="slider-group">
                  <div className="slider-header">
                    <span className="slider-label">Confidence</span>
                    <span className="slider-value">{conf.toFixed(2)}</span>
                  </div>
                  <input
                    type="range" min="0.1" max="0.95" step="0.05"
                    value={conf}
                    onChange={e => setConf(parseFloat(e.target.value))}
                  />
                </div>
                <div className="slider-group">
                  <div className="slider-header">
                    <span className="slider-label">IoU Threshold</span>
                    <span className="slider-value">{iou.toFixed(2)}</span>
                  </div>
                  <input
                    type="range" min="0.1" max="0.9" step="0.05"
                    value={iou}
                    onChange={e => setIou(parseFloat(e.target.value))}
                  />
                </div>
              </>
            )}
          </div>

          {/* Camera selection (only for webcam mode) */}
          {source === 'webcam' && (
            <div className="sidebar-section">
              <div className="sidebar-title">
                <span className="icon">🎥</span> Camera Streams
              </div>
              {loadingCams ? (
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: 'var(--text-muted)', fontSize: '0.85rem' }}>
                  <div className="spinner" style={{ width: 16, height: 16, borderWidth: 2 }}></div>
                  Scanning cameras...
                </div>
              ) : cameras.length === 0 ? (
                <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem' }}>
                  No cameras found.
                  <button className="btn btn-outline btn-full" style={{ marginTop: 8 }} onClick={loadCameras}>
                    🔄 Rescan
                  </button>
                </div>
              ) : (
                <>
                  <div className="camera-list">
                    {cameras.map(cam => (
                      <div
                        key={cam.index}
                        className={`camera-item ${selectedCams.includes(cam.index) ? 'selected' : ''}`}
                        onClick={() => !streaming && toggleCam(cam.index)}
                      >
                        <div className="camera-checkbox"></div>
                        <span className="camera-name">{cam.name}</span>
                        {selectedCams.includes(cam.index) && (
                          <span className="camera-badge">Selected</span>
                        )}
                      </div>
                    ))}
                  </div>
                  <div style={{ marginTop: 12, display: 'flex', gap: 8 }}>
                    {!streaming ? (
                      <button
                        className="btn btn-primary btn-full"
                        disabled={selectedCams.length === 0 || !connected}
                        onClick={startStreaming}
                      >
                        ▶ Start Monitoring ({selectedCams.length} cam{selectedCams.length !== 1 ? 's' : ''})
                      </button>
                    ) : (
                      <button
                        className="btn btn-danger btn-full"
                        onClick={stopStreaming}
                      >
                        ⏹ Stop All Streams
                      </button>
                    )}
                  </div>
                </>
              )}
            </div>
          )}

          {/* Features info */}
          <div className="sidebar-section">
            <div className="sidebar-title">
              <span className="icon">📋</span> Detection Features
            </div>
            <div className="features-grid">
              <div className="feature-item"><span className="feature-icon">⬇️</span> Fall</div>
              <div className="feature-item"><span className="feature-icon">🆘</span> Help Sign</div>
              <div className="feature-item"><span className="feature-icon">🔫</span> Weapon</div>
              <div className="feature-item"><span className="feature-icon">🔥</span> Fire</div>
              <div className="feature-item"><span className="feature-icon">⚔️</span> Fight</div>
              <div className="feature-item"><span className="feature-icon">✋</span> ASL Help</div>
            </div>
          </div>
        </aside>

        {/* ── Main Content ───────────────────────────────────────── */}
        <main className="main-content">
          {/* ── Webcam mode ────────────────────────────────────── */}
          {source === 'webcam' && (
            <>
              <div className="content-header">
                <div>
                  <h1 className="content-title">Live Monitoring</h1>
                  <p className="content-subtitle">
                    {streaming
                      ? `${activeStreamIds.length} stream${activeStreamIds.length !== 1 ? 's' : ''} active`
                      : 'Select cameras and start monitoring'}
                  </p>
                </div>
              </div>

              {!streaming && activeStreamIds.length === 0 && (
                <div className="empty-state">
                  <div className="empty-state-icon">🎥</div>
                  <div className="empty-state-title">No Active Streams</div>
                  <div className="empty-state-desc">
                    Select one or more cameras from the sidebar and click "Start Monitoring" to begin real-time surveillance with AI detection.
                  </div>
                </div>
              )}

              {activeStreamIds.length > 0 && (
                <div className={`stream-grid ${activeStreamIds.length === 1 ? 'single' : ''}`}>
                  {activeStreamIds.map(sid => {
                    const data = streams[sid];
                    const hasAlert = data?.alerts?.length > 0;
                    return (
                      <div key={sid} className={`stream-card ${hasAlert ? 'has-alert' : ''}`}>
                        <div className="stream-header">
                          <div className="stream-title">
                            📹 {sid.replace(/_[a-f0-9]+$/, '').replace('cam_', 'Camera ')}
                          </div>
                          <div className="stream-live-badge">
                            <span className="stream-live-dot"></span>
                            LIVE
                          </div>
                        </div>
                        <div className="stream-body">
                          {data?.frame ? (
                            <>
                              <img
                                src={`data:image/jpeg;base64,${data.frame}`}
                                alt="Live feed"
                              />
                              <div className="stream-scanline"></div>
                            </>
                          ) : (
                            <div className="stream-placeholder">
                              <div className="stream-placeholder-icon">📡</div>
                              <div className="stream-placeholder-text">Waiting for frames...</div>
                            </div>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </>
          )}

          {/* ── Image mode ─────────────────────────────────────── */}
          {source === 'image' && (
            <>
              <div className="content-header">
                <div>
                  <h1 className="content-title">Image Analysis</h1>
                  <p className="content-subtitle">Upload an image for AI-powered threat detection</p>
                </div>
              </div>

              {!imageResult && !processing && (
                <div
                  className={`upload-zone ${dragging ? 'dragging' : ''}`}
                  onDragOver={e => { e.preventDefault(); setDragging(true); }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                >
                  <div className="upload-icon">🖼️</div>
                  <div className="upload-text">
                    <strong>Click to upload</strong> or drag & drop
                  </div>
                  <div className="upload-hint">Supports JPG, PNG formats</div>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/*"
                    style={{ display: 'none' }}
                    onChange={handleFileChange}
                  />
                </div>
              )}

              {processing && (
                <div className="upload-zone" style={{ cursor: 'default', position: 'relative' }}>
                  <div className="loading-overlay" style={{ position: 'relative', background: 'transparent' }}>
                    <div className="spinner"></div>
                    <div className="loading-text">{uploadProgress}</div>
                  </div>
                </div>
              )}

              {imageResult && (
                <>
                  <div className="result-container">
                    <div className="result-panel">
                      <div className="result-panel-header">🔍 Processed Result</div>
                      <img src={`data:image/jpeg;base64,${imageResult.image}`} alt="Processed" />
                    </div>
                    <div>
                      <AlertsPanel alerts={
                        imageResult.alerts?.map((a, i) => ({
                          id: i,
                          message: a,
                          time: new Date().toLocaleTimeString(),
                          type: classifyAlert(a),
                        })) || []
                      } />
                      {(!imageResult.alerts || imageResult.alerts.length === 0) && (
                        <div style={{ marginTop: 12, padding: 16, background: 'var(--alert-success-bg)', borderRadius: 'var(--radius-md)', color: 'var(--alert-success)', fontSize: '0.85rem' }}>
                          ✅ No threats detected in this image.
                        </div>
                      )}
                    </div>
                  </div>
                  <button
                    className="btn btn-outline"
                    onClick={() => { setImageResult(null); }}
                  >
                    ← Upload Another Image
                  </button>
                </>
              )}
            </>
          )}

          {/* ── Video mode ─────────────────────────────────────── */}
          {source === 'video' && (
            <>
              <div className="content-header">
                <div>
                  <h1 className="content-title">Video Analysis</h1>
                  <p className="content-subtitle">Upload a video for frame-by-frame AI detection</p>
                </div>
              </div>

              {!videoResult && !processing && (
                <div
                  className={`upload-zone ${dragging ? 'dragging' : ''}`}
                  onDragOver={e => { e.preventDefault(); setDragging(true); }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                >
                  <div className="upload-icon">🎬</div>
                  <div className="upload-text">
                    <strong>Click to upload</strong> or drag & drop
                  </div>
                  <div className="upload-hint">Supports MP4, AVI, MOV formats</div>
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="video/*"
                    style={{ display: 'none' }}
                    onChange={handleFileChange}
                  />
                </div>
              )}

              {processing && (
                <div className="upload-zone" style={{ cursor: 'default', position: 'relative' }}>
                  <div className="loading-overlay" style={{ position: 'relative', background: 'transparent' }}>
                    <div className="spinner"></div>
                    <div className="loading-text">{uploadProgress}</div>
                  </div>
                </div>
              )}

              {videoResult && (
                <>
                  <div className="result-container">
                    <div className="result-panel video-result">
                      <div className="result-panel-header">🎬 Processed Video ({videoResult.total_frames} frames)</div>
                      <video
                        controls
                        src={`data:video/mp4;base64,${videoResult.video}`}
                      />
                    </div>
                    <div>
                      <AlertsPanel alerts={
                        videoResult.alerts?.map((a, i) => ({
                          id: i,
                          message: a,
                          time: '',
                          type: classifyAlert(a),
                        })) || []
                      } />
                      {(!videoResult.alerts || videoResult.alerts.length === 0) && (
                        <div style={{ marginTop: 12, padding: 16, background: 'var(--alert-success-bg)', borderRadius: 'var(--radius-md)', color: 'var(--alert-success)', fontSize: '0.85rem' }}>
                          ✅ No threats detected in this video.
                        </div>
                      )}
                    </div>
                  </div>
                  <button
                    className="btn btn-outline"
                    onClick={() => { setVideoResult(null); }}
                  >
                    ← Upload Another Video
                  </button>
                </>
              )}
            </>
          )}

          {/* ── Global Alerts (for webcam mode) ────────────────── */}
          {source === 'webcam' && streaming && (
            <AlertsPanel
              alerts={allAlerts}
              onClear={clearAlerts}
              showClear
            />
          )}
        </main>
      </div>
    </>
  );
}

// ── Alerts Panel Component ───────────────────────────────────────────
function AlertsPanel({ alerts = [], onClear, showClear }) {
  return (
    <div className="alerts-panel">
      <div className="alerts-header">
        <div className="alerts-title">
          🚨 Alerts
          {alerts.length > 0 && <span className="alerts-count">{alerts.length}</span>}
        </div>
        {showClear && alerts.length > 0 && (
          <button className="btn btn-outline" style={{ padding: '4px 12px', fontSize: '0.7rem' }} onClick={onClear}>
            Clear
          </button>
        )}
      </div>
      <div className="alerts-list">
        {alerts.length === 0 ? (
          <div className="no-alerts">
            <div className="no-alerts-icon">🛡️</div>
            <div style={{ fontSize: '0.8rem' }}>All clear — no threats detected</div>
          </div>
        ) : (
          alerts.slice(0, 50).map(alert => (
            <div key={alert.id} className={`alert-item alert-type-${alert.type}`}>
              <span className="alert-icon">{alertIcon(alert.type)}</span>
              <div className="alert-content">
                <div className="alert-message">{alert.message}</div>
                {alert.time && <div className="alert-time">{alert.time}</div>}
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}
