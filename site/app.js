import { FilesetResolver, GestureRecognizer } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/vision_bundle.mjs";

const MP_VERSION = "1.3.0";
const ORT_VERSION = "1.31.1";
const MP_WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MP_VERSION}/wasm`;
const GESTURE_MODEL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task";
const ORT_DIST = `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`;
const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");

const POSE_NAMES = {
  A: "Fist · thumb beside fingers", B: "Open palm", C: "Curved C hand",
  D: "Index finger up", E: "Curled fingers · thumb over", F: "OK sign",
  G: "Sideways point", H: "Sideways two-finger point", I: "Pinky up",
  J: "Pinky J motion", K: "V sign · thumb between", L: "L shape",
  M: "Thumb under three fingers", N: "Thumb under two fingers", O: "O shape",
  P: "Downward K shape", Q: "Downward point", R: "Crossed fingers",
  S: "Fist · thumb over fingers", T: "Thumb between fingers",
  U: "Two fingers together", V: "Victory sign", W: "Three fingers",
  X: "Hooked index finger", Y: "Shaka", Z: "Z trace motion",
};

const COMMON_NAMES = {
  Closed_Fist: "Fist",
  Open_Palm: "Open palm",
  Victory: "Victory sign",
  Thumb_Up: "Thumbs up",
  Thumb_Down: "Thumbs down",
  Pointing_Up: "Pointing up",
  ILoveYou: "I love you",
};

const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4], [0,5],[5,6],[6,7],[7,8], [5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16], [13,17],[17,18],[18,19],[19,20], [0,17],
];

const ui = {
  video: document.querySelector("#webcam"),
  canvas: document.querySelector("#overlay"),
  stage: document.querySelector("#camera-stage"),
  placeholder: document.querySelector("#camera-placeholder"),
  start: document.querySelector("#start-camera"),
  stop: document.querySelector("#stop-camera"),
  cameraState: document.querySelector("#camera-state"),
  cameraStateText: document.querySelector("#camera-state-text"),
  liveIndicator: document.querySelector("#live-indicator"),
  stageLabel: document.querySelector("#stage-label"),
  status: document.querySelector("#status-message"),
  recognitionTag: document.querySelector("#recognition-tag"),
  common: document.querySelector("#common-gesture"),
  commonConfidence: document.querySelector("#common-confidence"),
  asl: document.querySelector("#asl-gesture"),
  aslConfidence: document.querySelector("#asl-confidence"),
  confidence: document.querySelector("#confidence-value"),
  confidenceBar: document.querySelector("#confidence-bar"),
  latency: document.querySelector("#latency-value"),
  fps: document.querySelector("#fps-value"),
  detector: document.querySelector("#detector-value"),
  detectorDot: document.querySelector("#detector-dot"),
  backend: document.querySelector("#backend-label"),
  gestureIcon: document.querySelector("#gesture-icon"),
};

let active = false;
let busy = false;
let frameId = 0;
let frameNumber = 0;
let lastVideoTime = -1;
let stream = null;
let recognizer = null;
let yoloSession = null;
let classifierSession = null;
let ort = null;
let modelPromise = null;
let modelBackend = "WebAssembly";
let yoloCanvas = null;
let yoloContext = null;
let lastYoloBoxes = [];
let recentPoses = [];
let previousFrameAt = 0;
let smoothedFps = 0;

function setStatus(message, kind = "") {
  ui.status.textContent = message;
  ui.status.className = `inline-message ${kind}`.trim();
}

function setCameraState(text, state) {
  ui.cameraStateText.textContent = text;
  ui.cameraState.className = `camera-state ${state || ""}`.trim();
  ui.liveIndicator.className = `corner-live ${state === "on" ? "on" : ""}`.trim();
  ui.stageLabel.textContent = state === "on" ? "LIVE INFERENCE" : state === "error" ? "CAMERA ERROR" : "STANDBY";
  ui.recognitionTag.textContent = state === "on" ? "LIVE" : state === "error" ? "ERROR" : "WAITING";
  ui.recognitionTag.className = `live-tag ${state === "on" ? "on" : ""}`.trim();
}

function stopTracks() {
  if (stream) {
    for (const track of stream.getTracks()) track.stop();
    stream = null;
  }
  ui.video.pause();
  ui.video.srcObject = null;
  ui.stage.classList.remove("active");
  ui.canvas.width = 2;
  ui.canvas.height = 2;
  ui.canvas.getContext("2d").clearRect(0, 0, 2, 2);
}

function stopCamera(message = "Camera off · your camera stream has stopped.") {
  active = false;
  if (frameId) cancelAnimationFrame(frameId);
  frameId = 0;
  stopTracks();
  ui.start.disabled = false;
  ui.stop.disabled = true;
  ui.start.innerHTML = '<span class="button-play" aria-hidden="true">▶</span> Start camera';
  setCameraState("CAMERA OFF", "");
  setStatus(message);
  ui.common.textContent = "Waiting for a hand";
  ui.commonConfidence.textContent = "—";
  ui.asl.textContent = "—";
  ui.aslConfidence.textContent = "Trained on the Numero alphabet images";
  ui.confidence.textContent = "—";
  ui.confidenceBar.style.width = "0%";
  ui.latency.innerHTML = "— <small>ms</small>";
  ui.fps.innerHTML = "— <small>fps</small>";
  ui.detector.textContent = "MediaPipe · idle";
  ui.detectorDot.classList.remove("on");
  ui.gestureIcon.textContent = "✋";
  recentPoses = [];
  lastYoloBoxes = [];
}

async function loadOrtRuntime() {
  try {
    return await import(`https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort.webgpu.min.mjs`);
  } catch (error) {
    console.warn("WebGPU runtime module unavailable; trying the WebAssembly build.", error);
    return await import(`https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/ort.min.mjs`);
  }
}

async function createRecognizer() {
  const vision = await FilesetResolver.forVisionTasks(MP_WASM);
  const options = {
    runningMode: "VIDEO",
    numHands: 1,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
    baseOptions: { modelAssetPath: GESTURE_MODEL, delegate: "GPU" },
  };
  try {
    return { task: await GestureRecognizer.createFromOptions(vision, options), delegate: "GPU" };
  } catch (gpuError) {
    console.warn("MediaPipe GPU delegate unavailable; switching to CPU.", gpuError);
    delete options.baseOptions.delegate;
    return { task: await GestureRecognizer.createFromOptions(vision, options), delegate: "CPU" };
  }
}

async function createOnnxSession(modelUrl, preferredProviders) {
  let lastError;
  for (const provider of preferredProviders) {
    try {
      const session = await ort.InferenceSession.create(modelUrl, {
        executionProviders: [provider],
        graphOptimizationLevel: "all",
      });
      return { session, provider };
    } catch (error) {
      lastError = error;
      console.warn(`${provider} could not load ${modelUrl}; trying the next backend.`, error);
    }
  }
  throw lastError || new Error("No ONNX backend could load the model.");
}

async function loadModels() {
  if (modelPromise) return modelPromise;
  modelPromise = (async () => {
    setStatus("Loading browser vision and gesture models… first start may take a moment.", "loading");
    const ortPromise = loadOrtRuntime();
    const recognizerPromise = createRecognizer();
    [ort] = await Promise.all([ortPromise]);
    ort.env.wasm.wasmPaths = ORT_DIST;
    // GitHub Pages does not set COOP/COEP headers, so use the single-threaded WASM bundle.
    ort.env.wasm.numThreads = 1;

    const [recognizerResult] = await Promise.all([recognizerPromise]);
    recognizer = recognizerResult.task;

    const yoloUrl = new URL("./models/numero_yolov8_hand.onnx", import.meta.url).href;
    const classifierUrl = new URL("./models/numero_keypoint_mlp_int8.onnx", import.meta.url).href;
    const yoloProviders = navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
    const [yoloResult, classifierResult] = await Promise.all([
      createOnnxSession(yoloUrl, yoloProviders),
      createOnnxSession(classifierUrl, ["wasm"]),
    ]);
    yoloSession = yoloResult.session;
    classifierSession = classifierResult.session;
    modelBackend = yoloResult.provider === "webgpu" ? "WebGPU + WASM" : "WebAssembly";
    ui.backend.textContent = `YOLO ${yoloResult.provider.toUpperCase()} · PTQ WASM`;
    return { delegate: recognizerResult.delegate };
  })().catch((error) => {
    modelPromise = null;
    throw error;
  });
  return modelPromise;
}

async function startCamera() {
  if (active) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    setCameraState("HTTPS REQUIRED", "error");
    setStatus("Camera access needs HTTPS or localhost. Open the GitHub Pages HTTPS link or run app.py locally.", "error");
    return;
  }
  active = true;
  ui.start.disabled = true;
  ui.stop.disabled = false;
  ui.start.textContent = "Starting…";
  setCameraState("STARTING", "");
  setStatus("Requesting camera permission…", "loading");

  try {
    const cameraStream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: "user",
        width: { ideal: 640 },
        height: { ideal: 480 },
        frameRate: { ideal: 30, max: 30 },
      },
    });
    if (!active) {
      for (const track of cameraStream.getTracks()) track.stop();
      return;
    }
    stream = cameraStream;
    ui.video.srcObject = stream;
    await ui.video.play();
    await loadModels();
    if (!active) return;

    ui.stage.classList.add("active");
    if (ui.video.videoWidth && ui.video.videoHeight) {
      ui.stage.style.aspectRatio = `${ui.video.videoWidth} / ${ui.video.videoHeight}`;
      ui.canvas.width = ui.video.videoWidth;
      ui.canvas.height = ui.video.videoHeight;
    }
    ui.start.innerHTML = '<span class="button-play" aria-hidden="true">●</span> Camera is on';
    setCameraState("CAMERA ON", "on");
    setStatus("Camera is on · show one hand in the preview to verify it.");
    lastVideoTime = -1;
    previousFrameAt = 0;
    smoothedFps = 0;
    loop();
  } catch (error) {
    const detail = error?.name === "NotAllowedError"
      ? "Camera permission was denied. Allow camera access in the browser address bar and try again."
      : error?.name === "NotFoundError"
        ? "No webcam was found. Connect a camera and try again."
        : `Could not start the camera: ${error?.message || error}`;
    stopTracks();
    active = false;
    ui.start.disabled = false;
    ui.stop.disabled = true;
    ui.start.innerHTML = '<span class="button-play" aria-hidden="true">▶</span> Start camera';
    setCameraState("CAMERA ERROR", "error");
    setStatus(detail, "error");
  }
}

function preprocessYolo(video) {
  const size = 320;
  if (!yoloCanvas) {
    yoloCanvas = document.createElement("canvas");
    yoloCanvas.width = size;
    yoloCanvas.height = size;
    yoloContext = yoloCanvas.getContext("2d", { willReadFrequently: true });
  }
  const width = video.videoWidth;
  const height = video.videoHeight;
  const ratio = Math.min(size / width, size / height);
  const resizedWidth = Math.round(width * ratio);
  const resizedHeight = Math.round(height * ratio);
  const padX = Math.floor((size - resizedWidth) / 2);
  const padY = Math.floor((size - resizedHeight) / 2);
  yoloContext.fillStyle = "rgb(114,114,114)";
  yoloContext.fillRect(0, 0, size, size);
  yoloContext.drawImage(video, padX, padY, resizedWidth, resizedHeight);
  const pixels = yoloContext.getImageData(0, 0, size, size).data;
  const plane = size * size;
  const input = new Float32Array(plane * 3);
  for (let i = 0; i < plane; i++) {
    const source = i * 4;
    input[i] = pixels[source] / 255;
    input[plane + i] = pixels[source + 1] / 255;
    input[2 * plane + i] = pixels[source + 2] / 255;
  }
  return { input, ratio, padX, padY, width, height };
}

function intersectionOverUnion(a, b) {
  const x1 = Math.max(a.x, b.x), y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.width, b.x + b.width);
  const y2 = Math.min(a.y + a.height, b.y + b.height);
  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const union = a.width * a.height + b.width * b.height - intersection;
  return union > 0 ? intersection / union : 0;
}

async function detectYolo(video) {
  if (!yoloSession) return [];
  const prep = preprocessYolo(video);
  const tensor = new ort.Tensor("float32", prep.input, [1, 3, 320, 320]);
  const result = await yoloSession.run({ [yoloSession.inputNames[0]]: tensor });
  const output = result[yoloSession.outputNames[0]];
  const candidates = [];
  const count = output.dims.at(-1);
  const values = output.data;
  for (let i = 0; i < count; i++) {
    const score = values[4 * count + i];
    if (score < 0.20) continue;
    const cx = values[i], cy = values[count + i];
    const bw = values[2 * count + i], bh = values[3 * count + i];
    const x1 = Math.max(0, (cx - bw / 2 - prep.padX) / prep.ratio);
    const y1 = Math.max(0, (cy - bh / 2 - prep.padY) / prep.ratio);
    const x2 = Math.min(prep.width, (cx + bw / 2 - prep.padX) / prep.ratio);
    const y2 = Math.min(prep.height, (cy + bh / 2 - prep.padY) / prep.ratio);
    if (x2 > x1 && y2 > y1) candidates.push({ x: x1, y: y1, width: x2 - x1, height: y2 - y1, score });
  }
  candidates.sort((a, b) => b.score - a.score);
  const kept = [];
  for (const candidate of candidates) {
    if (!kept.some((item) => intersectionOverUnion(item, candidate) > 0.45)) kept.push(candidate);
    if (kept.length === 4) break;
  }
  return kept;
}

function normalizeFeatures(landmarks) {
  const points = landmarks.map((point) => [1 - point.x, point.y]);
  const wristX = points[0][0], wristY = points[0][1];
  let scale = 1e-6;
  for (const point of points) {
    point[0] -= wristX;
    point[1] -= wristY;
    scale = Math.max(scale, Math.hypot(point[0], point[1]));
  }
  const features = new Float32Array(42);
  points.forEach((point, index) => {
    features[index * 2] = point[0] / scale;
    features[index * 2 + 1] = point[1] / scale;
  });
  return features;
}

async function classifyPose(landmarks) {
  if (!classifierSession) return null;
  const input = new ort.Tensor("float32", normalizeFeatures(landmarks), [1, 42]);
  const result = await classifierSession.run({ [classifierSession.inputNames[0]]: input });
  const logits = result[classifierSession.outputNames[0]].data;
  let maxIndex = 0;
  for (let i = 1; i < logits.length; i++) if (logits[i] > logits[maxIndex]) maxIndex = i;
  const exponentials = Array.from(logits, (value) => Math.exp(value - logits[maxIndex]));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return { label: LETTERS[maxIndex], score: exponentials[maxIndex] / total };
}

function smoothedPose(prediction) {
  recentPoses.push(prediction);
  if (recentPoses.length > 3) recentPoses.shift();
  const counts = new Map();
  for (const item of recentPoses) counts.set(item.label, (counts.get(item.label) || 0) + item.score);
  return [...counts.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] || prediction.label;
}

function handBox(landmarks, width, height) {
  const xs = landmarks.map((point) => point.x * width);
  const ys = landmarks.map((point) => point.y * height);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const padX = Math.max(8, (maxX - minX) * 0.22);
  const padY = Math.max(8, (maxY - minY) * 0.22);
  const x1 = Math.max(0, minX - padX), y1 = Math.max(0, minY - padY);
  const x2 = Math.min(width, maxX + padX), y2 = Math.min(height, maxY + padY);
  return { x: x1, y: y1, width: x2 - x1, height: y2 - y1 };
}

function drawOverlay(landmarks, box, label, width, height) {
  const canvas = ui.canvas;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, width, height);
  if (!landmarks) return;

  const mirroredX = (point) => (1 - point.x) * width;
  context.lineWidth = Math.max(2, width / 320);
  context.strokeStyle = "rgba(133, 230, 196, .77)";
  for (const [start, end] of HAND_CONNECTIONS) {
    const a = landmarks[start], b = landmarks[end];
    context.beginPath();
    context.moveTo(mirroredX(a), a.y * height);
    context.lineTo(mirroredX(b), b.y * height);
    context.stroke();
  }
  for (const point of landmarks) {
    context.beginPath();
    context.arc(mirroredX(point), point.y * height, Math.max(2.2, width / 260), 0, Math.PI * 2);
    context.fillStyle = "#b7ffe9";
    context.fill();
  }
  if (box) {
    const x = width - box.x - box.width;
    context.strokeStyle = "#85e6c4";
    context.lineWidth = Math.max(2, width / 320);
    context.strokeRect(x, box.y, box.width, box.height);
    const caption = `${label} · verified hand`;
    context.font = `600 ${Math.max(12, width / 42)}px DM Sans, sans-serif`;
    const textWidth = context.measureText(caption).width;
    const top = Math.max(0, box.y - 30);
    context.fillStyle = "rgba(8, 14, 22, .82)";
    context.fillRect(x, top, textWidth + 16, 25);
    context.fillStyle = "#aef4df";
    context.fillText(caption, x + 8, top + 17);
  }
}

function displayCommonGesture(result) {
  const category = result?.gestures?.[0]?.[0];
  if (!category || category.categoryName === "None" || category.score < 0.35) {
    ui.common.textContent = "Hand detected · pose unclear";
    ui.commonConfidence.textContent = category ? `Top class · ${Math.round(category.score * 100)}%` : "Waiting for a clear pose";
    ui.gestureIcon.textContent = "✋";
    return;
  }
  const name = COMMON_NAMES[category.categoryName] || category.categoryName.replaceAll("_", " ");
  ui.common.textContent = name;
  ui.commonConfidence.textContent = `MediaPipe confidence · ${Math.round(category.score * 100)}%`;
  ui.gestureIcon.textContent = ({
    Closed_Fist: "✊", Open_Palm: "✋", Victory: "✌", Thumb_Up: "👍",
    Thumb_Down: "👎", Pointing_Up: "☝", ILoveYou: "🤟",
  })[category.categoryName] || "✋";
}

function updateFps(now) {
  if (previousFrameAt) {
    const instant = 1000 / Math.max(1, now - previousFrameAt);
    smoothedFps = smoothedFps ? smoothedFps * 0.82 + instant * 0.18 : instant;
    ui.fps.innerHTML = `${smoothedFps.toFixed(1)} <small>fps</small>`;
  }
  previousFrameAt = now;
}

async function processFrame() {
  if (!active || ui.video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
  const started = performance.now();
  const result = recognizer.recognizeForVideo(ui.video, started);
  const landmarks = result.landmarks?.[0] || null;
  const width = ui.video.videoWidth, height = ui.video.videoHeight;
  if (!width || !height) return;

  if (landmarks) {
    if (classifierSession) {
      const prediction = await classifyPose(landmarks);
      if (prediction) {
        const selected = smoothedPose(prediction);
        ui.asl.textContent = `${selected} · ${POSE_NAMES[selected] || "ASL pose"}`;
        ui.aslConfidence.textContent = `INT8 PTQ confidence · ${Math.round(prediction.score * 100)}%`;
        ui.confidence.textContent = `${Math.round(prediction.score * 100)}%`;
        ui.confidenceBar.style.width = `${Math.min(100, prediction.score * 100)}%`;
      }
    }
    displayCommonGesture(result);
    ui.detector.textContent = "MediaPipe confirmed hand";
    ui.detectorDot.classList.add("on");
  } else {
    recentPoses = [];
    ui.common.textContent = "No hand detected";
    ui.commonConfidence.textContent = "Place one hand in view";
    ui.asl.textContent = "—";
    ui.aslConfidence.textContent = "Waiting for a verified hand";
    ui.confidence.textContent = "—";
    ui.confidenceBar.style.width = "0%";
    ui.gestureIcon.textContent = "✋";
    ui.detector.textContent = "No verified hand";
    ui.detectorDot.classList.remove("on");
  }

  frameNumber++;
  if (yoloSession && frameNumber % 3 === 1) {
    try {
      lastYoloBoxes = await detectYolo(ui.video);
    } catch (error) {
      console.warn("YOLOv8 could not process this frame.", error);
    }
  }

  let box = null;
  let boxLabel = "MediaPipe";
  if (landmarks) {
    const mpBox = handBox(landmarks, width, height);
    const matching = lastYoloBoxes
      .map((item) => ({ item, overlap: intersectionOverUnion(item, mpBox) }))
      .filter((item) => item.overlap >= 0.08)
      .sort((a, b) => b.item.score * b.overlap - a.item.score * a.overlap)[0];
    if (matching) {
      box = matching.item;
      boxLabel = `YOLOv8 ${Math.round(matching.item.score * 100)}%`;
      ui.detector.textContent = `YOLOv8 + MediaPipe · ${Math.round(matching.item.score * 100)}%`;
    } else {
      box = mpBox;
      boxLabel = "MediaPipe";
    }
  }
  drawOverlay(landmarks, box, boxLabel, width, height);

  const elapsed = performance.now() - started;
  ui.latency.innerHTML = `${elapsed.toFixed(1)} <small>ms</small>`;
  updateFps(performance.now());
}

function loop() {
  if (!active) return;
  frameId = requestAnimationFrame(loop);
  if (busy || ui.video.currentTime === lastVideoTime) return;
  lastVideoTime = ui.video.currentTime;
  busy = true;
  processFrame()
    .catch((error) => {
      console.error(error);
      setStatus(`Browser inference stopped: ${error?.message || error}`, "error");
    })
    .finally(() => { busy = false; });
}

ui.start.addEventListener("click", startCamera);
ui.stop.addEventListener("click", () => stopCamera());
window.addEventListener("pagehide", stopTracks);

