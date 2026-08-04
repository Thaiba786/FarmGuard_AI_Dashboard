// ==============================
// 🎯 FarmGuard Dashboard Logic
// ==============================

const video = document.getElementById('video');
const snapBtn = document.getElementById('snap');
const snapSample = document.getElementById('snapSample');
const resultDiv = document.getElementById('detectionResult');
const audioResult = document.getElementById('audioResult');
const logList = document.getElementById('logList');
const startRec = document.getElementById('startRec');
const stopRec = document.getElementById('stopRec');

let fallbackImage = '/static/core/img/sample.jpg'; // fallback image if camera fails

// --------- Initialize Camera ---------
async function initCamera() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    video.style.opacity = 0;
    setTimeout(() => (video.style.transition = 'opacity 1.2s ease', video.style.opacity = 1), 200);
  } catch (e) {
    console.warn('Camera error:', e);
    // fallback to sample image
    video.src = fallbackImage;
    video.poster = fallbackImage;
    resultDiv.innerText = '⚠️ Camera unavailable. Using sample image.';
  }
}
initCamera();

// --------- Capture and Send Frame ---------
function captureFrame() {
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth || 640;
  canvas.height = video.videoHeight || 480;
  const ctx = canvas.getContext('2d');
  if (video.srcObject) {
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  } else {
    // draw fallback image
    const img = new Image();
    img.src = fallbackImage;
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  }
  return canvas.toDataURL('image/jpeg', 0.9);
}

snapBtn.onclick = async () => {
  const dataUrl = captureFrame();
  animateButton(snapBtn);
  resultDiv.innerHTML = '<span class="loading-text">🔍 Analyzing image...</span>';
  try {
    const res = await fetch('/api/detect_image/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: dataUrl })
    });
    const j = await res.json();
    if (j.error) resultDiv.innerText = '❌ Error: ' + j.error;
    else resultDiv.innerText = formatDetections(j);
    refreshLogs();
  } catch (err) {
    resultDiv.innerText = '❌ Network/Error: ' + err.message;
  }
};

snapSample.onclick = () => {
  resultDiv.innerHTML = '<span class="loading-text">🔍 Analyzing sample image...</span>';
  const dataUrl = fallbackImage;
  fetch('/api/detect_image/', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image: dataUrl })
  })
  .then(res => res.json())
  .then(j => resultDiv.innerText = j.error ? '❌ Error: ' + j.error : formatDetections(j))
  .catch(err => resultDiv.innerText = '❌ Error: ' + err.message);
};

function formatDetections(j) {
  try {
    const det = j.detections;
    if (!det || det.length === 0) return '✅ No animals detected.';
    return det.map(d => `🟢 ${d.class} (${(d.confidence * 100).toFixed(1)}%)`).join('\n');
  } catch (e) {
    return JSON.stringify(j);
  }
}

// --------- AUDIO RECORDING ---------
let mediaRecorder, audioChunks = [];
startRec.onclick = async () => {
  audioChunks = [];
  animateButton(startRec);
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = e => audioChunks.push(e.data);
    mediaRecorder.onstop = async () => {
      const blob = new Blob(audioChunks, { type: 'audio/webm' });
      const fd = new FormData();
      fd.append('audio', blob, 'rec.webm');
      audioResult.innerHTML = '<span class="loading-text">🎧 Analyzing audio...</span>';
      const res = await fetch('/api/detect_audio/', { method: 'POST', body: fd });
      const j = await res.json();
      if (j.error) audioResult.innerText = '❌ Error: ' + j.error;
      else audioResult.innerText = `🔊 ${j.label || j.class} (${(j.confidence * 100).toFixed(1)}%)`;
      refreshLogs();
    };
    mediaRecorder.start();
    startRec.disabled = true;
    stopRec.disabled = false;
    audioResult.innerText = '🎙️ Recording (3s)...';
    setTimeout(() => {
      if (mediaRecorder && mediaRecorder.state === 'recording') mediaRecorder.stop();
      startRec.disabled = false;
      stopRec.disabled = true;
    }, 3500);
  } catch (err) {
    audioResult.innerText = '⚠️ Audio error: ' + err.message;
  }
};

stopRec.onclick = () => {
  if (mediaRecorder && mediaRecorder.state === 'recording') mediaRecorder.stop();
  startRec.disabled = false;
  stopRec.disabled = true;
  audioResult.innerText = '🛑 Recording stopped.';
};

// --------- Logs Section ---------
async function refreshLogs() {
  try {
    const r = await fetch('/api/logs/');
    const j = await r.json();
    const list = j.logs || [];
    if (list.length === 0) logList.innerText = 'No logs yet.';
    else {
      logList.innerHTML = list.slice(0, 20).map(it => {
        const summary =
          (it.type === 'image' ? '📸' : '🎧') + ' ' +
          it.type + ' — ' +
          (it.detections
            ? (it.detections.map(d => d.class).join(', ') || '')
            : (it.result ? it.result.label || it.result.class : ''));
        return `<div class="log-item">${summary}</div>`;
      }).join('');
    }
  } catch (e) {
    logList.innerText = '❌ Could not load logs: ' + e.message;
  }
}
refreshLogs();

// --------- Button Animation ---------
function animateButton(btn) {
  btn.classList.add('pulse');
  setTimeout(() => btn.classList.remove('pulse'), 600);
}

// --------- Scroll Reveal ---------
const elements = document.querySelectorAll('.card, .audio-detect-container');
function revealOnScroll() {
  const trigger = window.innerHeight * 0.85;
  elements.forEach(el => {
    const top = el.getBoundingClientRect().top;
    if (top < trigger) el.classList.add('visible');
  });
}
window.addEventListener('scroll', revealOnScroll);
revealOnScroll();

// --------- Smooth Navigation ---------
document.querySelectorAll('nav a').forEach(link => {
  link.addEventListener('click', e => {
    e.preventDefault();
    const url = e.target.href;
    document.body.style.opacity = '0';
    setTimeout(() => { window.location.href = url; }, 250);
  });
});
