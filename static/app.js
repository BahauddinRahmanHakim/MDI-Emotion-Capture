"use strict";

const el = (id) => document.getElementById(id);
const modeButtons = [...document.querySelectorAll("[data-mode]")];
const reportButtons = [...document.querySelectorAll("[data-report-view]")];
const enlargeButtons = [...document.querySelectorAll("[data-enlarge]")];
const uploadStage = el("upload-stage");
const imageDialog = el("image-dialog");
const video = el("camera-video");
const overlay = el("camera-box");
const frameCanvas = document.createElement("canvas");
const labels = {
  angry: "Marah", disgust: "Jijik", fear: "Takut", happy: "Senang",
  sad: "Sedih", surprise: "Terkejut", neutral: "Netral",
};
const validTypes = new Set(["image/jpeg", "image/png", "image/webp"]);
const maxImageBytes = 4 * 1024 * 1024;
let mode = "upload";
let modelReady = false;
let photo = null;
let photoUrl;
let camera = null;
let cameraState = "idle";
let cameraSession = 0;
let stillRequest = null;
let liveRequest = null;
let liveTimer;
let reportView = "gradcam";

function percent(value) {
  return new Intl.NumberFormat("id-ID", {
    style: "percent", minimumFractionDigits: 1, maximumFractionDigits: 1,
  }).format(value);
}

function message(content = "", isError = false) {
  const target = el("input-status");
  if (target.textContent !== content) target.textContent = content;
  target.dataset.error = String(isError);
}

function updateButtons() {
  el("analyze-photo").disabled = !modelReady || !photo || Boolean(stillRequest);
  el("analyze-photo").textContent = mode === "upload" && stillRequest
    ? "Menganalisis…" : "Analisis foto";
  el("start-camera").disabled = !modelReady || cameraState === "opening" ||
    cameraState === "live" || Boolean(stillRequest);
  el("start-camera").hidden = cameraState === "live" || cameraState === "opening";
  el("start-camera").textContent = cameraState === "frozen" ? "Lanjut kamera" : "Mulai kamera";
  el("capture-camera").disabled = !modelReady || cameraState !== "live" || Boolean(stillRequest);
  el("stop-camera").disabled = cameraState === "idle";
  el("stop-camera").hidden = cameraState === "idle";
}

async function checkStatus() {
  let status;
  try {
    const response = await fetch("/api/status");
    if (!response.ok) throw new Error("Layanan model tidak tersedia.");
    status = await response.json();
  } catch (error) {
    status = {ready: false, error: "Layanan model gagal dihubungi. Muat ulang halaman."};
  }
  modelReady = status.ready === true;
  el("model-status").dataset.ready = String(modelReady);
  el("model-status").textContent = modelReady ? "Model siap" : "Model belum siap";
  el("startup-message").hidden = modelReady;
  el("startup-message").textContent = status.error || "";
  updateButtons();
}

function clearPrediction() {
  el("result-empty").hidden = false;
  el("result-content").hidden = true;
}

function clearReport() {
  el("report-empty").hidden = false;
  el("report-content").hidden = true;
  el("report-controls").hidden = true;
  reportView = "gradcam";
  for (const id of ["download-prediction", "download-gradcam"]) {
    el(id).hidden = true;
    el(id).removeAttribute("href");
  }
}

function showReportView(view) {
  reportView = view;
  const showPhoto = view === "photo";
  el("prediction-figure").hidden = !showPhoto;
  el("gradcam-figure").hidden = showPhoto;
  el("download-prediction").hidden = !showPhoto;
  el("download-gradcam").hidden = showPhoto;
  for (const button of reportButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.reportView === view));
  }
}

function showPrediction(result, tag) {
  if (!result.found) {
    clearPrediction();
    message("Wajah tidak terdeteksi. Coba hadapkan wajah ke kamera atau gunakan foto yang lebih jelas.");
    return;
  }
  const localLabel = labels[result.label] || result.label;
  el("result-tag").textContent = tag;
  el("result-label").textContent = localLabel;
  el("result-original").textContent = result.label;
  el("result-score").textContent = percent(result.score);
  const scores = [...result.probabilities].sort((first, second) => second.score - first.score);
  const rows = scores.map(({label, score}) => {
    const row = document.createElement("li");
    row.className = "score-row";
    const name = document.createElement("span");
    name.className = "score-name";
    name.textContent = labels[label] || label;
    const track = document.createElement("span");
    track.className = "score-track";
    track.setAttribute("aria-hidden", "true");
    const fill = document.createElement("span");
    fill.className = "score-fill";
    fill.style.width = `${Math.max(0, Math.min(1, score)) * 100}%`;
    track.append(fill);
    const value = document.createElement("span");
    value.className = "score-value";
    value.textContent = percent(score);
    row.append(name, track, value);
    return row;
  });
  el("score-list").replaceChildren(...rows);
  el("result-empty").hidden = true;
  el("result-content").hidden = false;
  message(tag === "Prediksi live" ? "Prediksi live aktif." : "Analisis selesai.");
}

function showReport(result) {
  if (!result.prediction_png || !result.gradcam_png) {
    clearReport();
    return;
  }
  for (const [imageId, linkId, data] of [
    ["annotated-image", "download-prediction", result.prediction_png],
    ["gradcam-image", "download-gradcam", result.gradcam_png],
  ]) {
    const url = `data:image/png;base64,${data}`;
    el(imageId).src = url;
    el(linkId).href = url;
  }
  showReportView(reportView);
  el("report-controls").hidden = false;
  el("report-empty").hidden = true;
  el("report-content").hidden = false;
}

async function requestPrediction(blob, explain, signal) {
  const response = await fetch(`/api/predict?explain=${explain}`, {
    method: "POST", body: blob, signal,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || "Prediksi gagal.");
  return data;
}

function cancelStill() {
  stillRequest?.abort();
  stillRequest = null;
}

async function analyzeStill(getImage, tag) {
  cancelStill();
  const controller = new AbortController();
  stillRequest = controller;
  message("Menganalisis gambar…");
  updateButtons();
  try {
    const blob = await getImage();
    if (controller.signal.aborted) return;
    const result = await requestPrediction(blob, true, controller.signal);
    if (controller.signal.aborted) return;
    showPrediction(result, tag);
    showReport(result);
    if (mode === "camera") drawBox(result);
  } catch (error) {
    if (!controller.signal.aborted) message(error.message, true);
  } finally {
    if (stillRequest === controller) {
      stillRequest = null;
      updateButtons();
    }
  }
}

function selectPhoto(file) {
  cancelStill();
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = undefined;
  photo = null;
  clearPrediction();
  clearReport();
  el("photo-preview").hidden = true;
  el("upload-empty").hidden = false;
  el("photo-hint").hidden = false;
  el("replace-photo").hidden = true;
  el("photo-name").hidden = true;
  el("photo-name").textContent = "";
  el("photo-name").removeAttribute("title");
  if (!file) {
    message();
  } else if (!validTypes.has(file.type) || file.size > maxImageBytes) {
    message("Pilih gambar JPG, PNG, atau WebP hingga 4 MB.", true);
  } else {
    photo = file;
    photoUrl = URL.createObjectURL(file);
    el("photo-preview").src = photoUrl;
    el("photo-preview").hidden = false;
    el("upload-empty").hidden = true;
    el("photo-hint").hidden = true;
    el("replace-photo").hidden = false;
    el("photo-name").hidden = false;
    el("photo-name").textContent = file.name;
    el("photo-name").title = file.name;
    message();
  }
  updateButtons();
}

function cancelLive() {
  clearTimeout(liveTimer);
  liveRequest?.abort();
  liveRequest = null;
}

function clearBox() {
  overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
}

function stopCamera() {
  cameraSession += 1;
  cameraState = "idle";
  cancelLive();
  if (mode === "camera") cancelStill();
  const stoppedStream = camera;
  camera = null;
  stoppedStream?.getTracks().forEach((track) => track.stop());
  video.srcObject = null;
  clearBox();
  el("camera-feed").hidden = true;
  el("camera-empty").hidden = false;
  updateButtons();
}

function captureFrame() {
  if (!video.videoWidth || !video.videoHeight) throw new Error("Tunggu sampai preview kamera terlihat.");
  const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
  frameCanvas.width = Math.round(video.videoWidth * scale);
  frameCanvas.height = Math.round(video.videoHeight * scale);
  frameCanvas.getContext("2d").drawImage(video, 0, 0, frameCanvas.width, frameCanvas.height);
  return new Promise((resolve, reject) => {
    frameCanvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("Frame webcam gagal diambil."));
    }, "image/jpeg", 0.88);
  });
}

function drawBox(result) {
  overlay.width = result.image_width;
  overlay.height = result.image_height;
  if (!result.found) return;
  const context = overlay.getContext("2d");
  context.strokeStyle = "#d9f36c";
  context.lineWidth = Math.max(2, result.image_width / 220);
  context.strokeRect(...result.box);
}

function liveEnabled(session) {
  return session === cameraSession && cameraState === "live" && el("live-prediction").checked;
}

async function predictLive(session) {
  if (!liveEnabled(session)) return;
  const controller = new AbortController();
  liveRequest = controller;
  try {
    if (video.videoWidth) {
      const blob = await captureFrame();
      if (controller.signal.aborted) return;
      const result = await requestPrediction(blob, false, controller.signal);
      if (!controller.signal.aborted && liveEnabled(session)) {
        drawBox(result);
        showPrediction(result, "Prediksi live");
      }
    }
  } catch (error) {
    if (!controller.signal.aborted) {
      el("live-prediction").checked = false;
      message(error.message, true);
    }
  } finally {
    if (liveRequest === controller) {
      liveRequest = null;
      if (liveEnabled(session)) liveTimer = setTimeout(() => predictLive(session), 900);
    }
  }
}

async function startCamera() {
  const session = ++cameraSession;
  cameraState = "opening";
  message("Membuka kamera…");
  updateButtons();
  try {
    if (!camera) {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Akses kamera memerlukan halaman HTTPS atau localhost.");
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false, video: {facingMode: "user", width: {ideal: 640}, height: {ideal: 480}},
      });
      if (session !== cameraSession) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      camera = stream;
      video.srcObject = stream;
      stream.getVideoTracks()[0].addEventListener("ended", () => {
        if (camera !== stream) return;
        stopCamera();
        message("Kamera terputus.", true);
      });
    }
    el("camera-feed").hidden = false;
    el("camera-empty").hidden = true;
    clearBox();
    await video.play();
    if (session !== cameraSession) return;
    cameraState = "live";
    message("Kamera aktif.");
    updateButtons();
    if (liveEnabled(session)) predictLive(session);
  } catch (error) {
    if (session !== cameraSession) return;
    stopCamera();
    const text = error.name === "NotAllowedError" ? "Izin kamera ditolak. Periksa izin kamera di browser." : error.message;
    message(text, true);
  }
}

function switchMode(nextMode) {
  if (nextMode === mode) return;
  cancelStill();
  stopCamera();
  mode = nextMode;
  for (const button of modeButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.mode === mode));
  }
  el("upload-panel").hidden = mode !== "upload";
  el("camera-panel").hidden = mode !== "camera";
  clearPrediction();
  clearReport();
  message();
  updateButtons();
}

for (const button of modeButtons) {
  button.addEventListener("click", () => switchMode(button.dataset.mode));
}
for (const id of ["choose-photo", "replace-photo"]) {
  el(id).addEventListener("click", () => el("photo-input").click());
}
uploadStage.addEventListener("dragover", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = "copy";
  uploadStage.dataset.dropActive = "true";
});
uploadStage.addEventListener("dragleave", (event) => {
  if (!uploadStage.contains(event.relatedTarget)) delete uploadStage.dataset.dropActive;
});
uploadStage.addEventListener("drop", (event) => {
  event.preventDefault();
  delete uploadStage.dataset.dropActive;
  const file = event.dataTransfer.files[0];
  if (file) selectPhoto(file);
});
el("photo-input").addEventListener("change", (event) => {
  selectPhoto(event.target.files[0]);
  event.target.value = "";
});
el("analyze-photo").addEventListener("click", () => {
  if (photo && modelReady) analyzeStill(() => photo, "Prediksi foto");
});
el("start-camera").addEventListener("click", startCamera);
el("stop-camera").addEventListener("click", () => {
  stopCamera();
  message("Kamera berhenti.");
});
el("capture-camera").addEventListener("click", () => {
  if (cameraState !== "live") return;
  if (!video.videoWidth) {
    message("Tunggu sampai preview kamera terlihat.", true);
    return;
  }
  cancelLive();
  cameraState = "frozen";
  video.pause();
  clearBox();
  analyzeStill(captureFrame, "Hasil capture");
});
el("live-prediction").addEventListener("change", () => {
  cancelLive();
  clearBox();
  if (liveEnabled(cameraSession)) predictLive(cameraSession);
  else if (cameraState === "live") message("Prediksi live dijeda. Anda masih bisa mengambil foto.");
});
for (const button of reportButtons) {
  button.addEventListener("click", () => showReportView(button.dataset.reportView));
}
for (const button of enlargeButtons) {
  button.addEventListener("click", () => {
    const source = el(button.dataset.enlarge);
    const target = el("dialog-image");
    target.src = source.src;
    target.alt = source.alt;
    el("image-dialog-title").textContent = source.id === "gradcam-image" ? "Grad-CAM" : "Foto prediksi";
    imageDialog.showModal();
  });
}
imageDialog.addEventListener("close", () => el("dialog-image").removeAttribute("src"));
window.addEventListener("pagehide", () => {
  stopCamera();
  cancelStill();
  if (photoUrl) URL.revokeObjectURL(photoUrl);
}, {once: true});

checkStatus();
