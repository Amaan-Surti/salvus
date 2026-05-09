import { io } from 'socket.io-client';

// When using Vite proxy, connect to same origin (empty string)
// The proxy in vite.config.js forwards /api/* and /socket.io/* to localhost:5000
const BACKEND_URL = '';

let socket = null;

export function getSocket() {
  if (!socket) {
    socket = io({
      transports: ['websocket', 'polling'],
      reconnection: true,
      reconnectionDelay: 1000,
      reconnectionAttempts: 10,
    });
  }
  return socket;
}

export async function fetchEngines() {
  const res = await fetch(`/api/engines`);
  return res.json();
}

export async function fetchCameras() {
  const res = await fetch(`/api/cameras`);
  return res.json();
}

export async function processImage(file, engine, conf, iou) {
  const form = new FormData();
  form.append('image', file);
  form.append('engine', engine);
  form.append('conf', conf);
  form.append('iou', iou);
  const res = await fetch(`/api/process_image`, { method: 'POST', body: form });
  return res.json();
}

export async function processVideo(file, engine, conf, iou) {
  const form = new FormData();
  form.append('video', file);
  form.append('engine', engine);
  form.append('conf', conf);
  form.append('iou', iou);
  const res = await fetch(`/api/process_video`, { method: 'POST', body: form });
  return res.json();
}
