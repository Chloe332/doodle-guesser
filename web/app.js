// Doodle Guesser: canvas -> preprocessing -> ONNX Runtime Web -> top-3 guesses.
//
// URL flags:
//   ?model=int8   load the INT8-quantised model instead of FP32
//   ?collect=1    real-user test mode: shows a prompt, saves the 28x28 input + label
"use strict";

const params = new URLSearchParams(location.search);
const MODEL_URL = params.get("model") === "int8" ? "doodle_int8.onnx" : "doodle.onnx";
const COLLECT = params.has("collect");

const PEN = 14;              // on-screen pen width (canvas pixels, 280x280 canvas)
const MODEL_LINE = 18;       // stroke width when re-rendered at 10x model scale (~1.8 px at 28x28)
const INK_BOX = 260;         // longest side of the drawing fills 26 of 28 px, like the dataset
const CONFIDENT = 0.5;       // say "I think it's a…" above this probability
const LIVE_EVERY_MS = 300;   // also predict while drawing

const pad = document.getElementById("pad");
const ctx = pad.getContext("2d");
const preview = document.getElementById("preview");
const pctx = preview.getContext("2d");
const verdictEl = document.getElementById("verdict");
const guessesEl = document.getElementById("guesses");
const timingEl = document.getElementById("timing");

// Off-screen 280x280 canvas where strokes are re-rendered white-on-black, normalised.
const work = document.createElement("canvas");
work.width = work.height = 280;
const wctx = work.getContext("2d", { willReadFrequently: true });

let session = null;
let classes = [];
let strokes = [];      // [[ [x,y], [x,y], ... ], ...] in canvas coordinates
let current = null;    // stroke being drawn
let lastLive = 0;
let busy = false;
let pending = false;   // a prediction was requested while one was running
let lastInput = null;  // Float32Array(784) most recently sent to the model

// ---------- 1. drawing ----------

function canvasPoint(e) {
  const r = pad.getBoundingClientRect();
  return [(e.clientX - r.left) * (pad.width / r.width), (e.clientY - r.top) * (pad.height / r.height)];
}

function strokePath(c, pts) {
  c.beginPath();
  c.moveTo(pts[0][0], pts[0][1]);
  if (pts.length === 1) c.lineTo(pts[0][0] + 0.01, pts[0][1]); // a dot still gets a round cap
  for (let i = 1; i < pts.length; i++) c.lineTo(pts[i][0], pts[i][1]);
  c.stroke();
}

function redraw() {
  ctx.fillStyle = "#fffdf7";
  ctx.fillRect(0, 0, pad.width, pad.height);
  ctx.strokeStyle = "#1d1b26";
  ctx.lineWidth = PEN;
  ctx.lineCap = ctx.lineJoin = "round";
  for (const s of strokes) strokePath(ctx, s);
}

pad.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  try { pad.setPointerCapture(e.pointerId); } catch { /* not a live pointer (e.g. synthetic) */ }
  current = [canvasPoint(e)];
  strokes.push(current);
  redraw();
});

pad.addEventListener("pointermove", (e) => {
  if (!current) return;
  // Coalesced events give smoother lines on fast pen/touch input.
  const co = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
  for (const ev of co.length ? co : [e]) current.push(canvasPoint(ev));
  redraw();
  const now = performance.now();
  if (now - lastLive > LIVE_EVERY_MS) { lastLive = now; predict(); }
});

function endStroke() {
  if (!current) return;
  current = null;
  predict();
}
pad.addEventListener("pointerup", endStroke);
pad.addEventListener("pointercancel", endStroke);

document.getElementById("undo").onclick = () => { strokes.pop(); redraw(); predict(); };
document.getElementById("clear").onclick = () => { strokes = []; redraw(); predict(); };
document.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === "z") { e.preventDefault(); document.getElementById("undo").click(); }
});

// ---------- 2. preprocessing: make the canvas look like a Quick, Draw! bitmap ----------
//
// Dataset bitmaps: white strokes on black, the drawing's longest side spans 26 of 28 px,
// centred, strokes ~2 px wide. We re-render the stroke *points* (not the screen pixels)
// so stroke width is the same however big or small the person drew.

function preprocess() {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const s of strokes) for (const [x, y] of s) {
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
  }
  // a. crop to the bounding box, b. scale the longest side to fit, keeping aspect ratio
  const size = Math.max(maxX - minX, maxY - minY, 1);
  const scale = Math.min((INK_BOX - MODEL_LINE) / size, 12);
  // c. centre it
  const ox = (280 - (maxX - minX) * scale) / 2 - minX * scale;
  const oy = (280 - (maxY - minY) * scale) / 2 - minY * scale;

  wctx.fillStyle = "#000";
  wctx.fillRect(0, 0, 280, 280);
  wctx.strokeStyle = "#fff";
  wctx.lineWidth = MODEL_LINE;
  wctx.lineCap = wctx.lineJoin = "round";
  for (const s of strokes) strokePath(wctx, s.map(([x, y]) => [x * scale + ox, y * scale + oy]));

  // d. downsample 280 -> 28 by averaging each 10x10 block (exact area averaging;
  //    a single drawImage to 28x28 would alias at a 10x reduction)
  // e. one grayscale channel in [0, 1], shape [1, 1, 28, 28]
  const px = wctx.getImageData(0, 0, 280, 280).data;
  const out = new Float32Array(28 * 28);
  for (let by = 0; by < 28; by++) for (let bx = 0; bx < 28; bx++) {
    let sum = 0;
    for (let y = by * 10; y < by * 10 + 10; y++) {
      let i = (y * 280 + bx * 10) * 4;
      for (let x = 0; x < 10; x++, i += 4) sum += px[i]; // red channel = gray
    }
    out[by * 28 + bx] = sum / (100 * 255);
  }
  return out;
}

function drawPreview(input) {
  const img = pctx.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const v = input ? Math.round(input[i] * 255) : 0;
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v;
    img.data[i * 4 + 3] = 255;
  }
  pctx.putImageData(img, 0, 0);
}

// ---------- 3. inference ----------

function softmax(logits) {
  const m = Math.max(...logits);
  const e = logits.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

async function runModel(input) {
  const tensor = new ort.Tensor("float32", input, [1, 1, 28, 28]);
  const out = await session.run({ input: tensor });
  return Array.from(out.logits.data);
}

async function predict() {
  if (!session) return;
  if (busy) { pending = true; return; }
  if (strokes.length === 0) { lastInput = null; drawPreview(null); showIdle(); return; }
  busy = true;
  try {
    const input = preprocess();
    lastInput = input;
    drawPreview(input);
    const t0 = performance.now();
    const probs = softmax(await runModel(input));
    const ms = performance.now() - t0;
    timingEl.textContent = `${ms.toFixed(1)} ms per prediction`;
    showGuesses(probs);
  } finally {
    busy = false;
    if (pending) { pending = false; predict(); }
  }
}

// ---------- 4. UI ----------

function showIdle() {
  verdictEl.textContent = COLLECT ? "Draw the prompt above." : "Start drawing…";
  guessesEl.innerHTML = "";
}

function showGuesses(probs) {
  const top = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  const [p0, i0] = top[0];
  const name = classes[i0];
  verdictEl.textContent = p0 >= CONFIDENT ? `I think it's ${article(name)} ${name}!` : "Hmm… keep going";
  guessesEl.innerHTML = top.map(([p, i]) => `
    <li>
      <span class="label">${classes[i]}</span>
      <span class="bar"><span style="width:${(p * 100).toFixed(1)}%"></span></span>
      <span class="pct">${Math.round(p * 100)}%</span>
    </li>`).join("");
}

function article(w) { return /^[aeiou]/i.test(w) ? "an" : "a"; }

// Latency benchmark: median of 100 runs on the current (or a blank) input.
document.getElementById("bench").onclick = async () => {
  if (!session) return;
  const input = lastInput || new Float32Array(784);
  const times = [];
  for (let i = 0; i < 150; i++) await runModel(input); // warm-up: WASM is slow for the first ~100 runs
  for (let i = 0; i < 100; i++) {
    const t0 = performance.now();
    await runModel(input);
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  document.getElementById("bench-out").textContent =
    `median ${times[50].toFixed(2)} ms, p90 ${times[90].toFixed(2)} ms (${MODEL_URL}, ${navigator.userAgent.match(/(Firefox|Edg|Chrome|Safari)\/[\d.]+/)?.[0] || "browser"})`;
};

// ---------- 5. collect mode: the real-user test ----------

const STORE = "doodle-collect";
let target = null;

function nextPrompt() {
  target = classes[Math.floor(Math.random() * classes.length)];
  const el = document.getElementById("prompt");
  el.hidden = false;
  el.innerHTML = `Draw ${article(target)} <strong>${target}</strong>`;
  strokes = []; redraw(); predict();
}

function saved() { return JSON.parse(localStorage.getItem(STORE) || "[]"); }

function setupCollect() {
  document.getElementById("collect").hidden = false;
  document.getElementById("collect-count").textContent = saved().length;
  document.getElementById("save").onclick = () => {
    if (!lastInput || strokes.length === 0) return;
    const all = saved();
    all.push({ label: target, pixels: Array.from(lastInput, (v) => +v.toFixed(4)),
               model: MODEL_URL, ts: new Date().toISOString() });
    localStorage.setItem(STORE, JSON.stringify(all));
    document.getElementById("collect-count").textContent = all.length;
    nextPrompt();
  };
  document.getElementById("skip").onclick = nextPrompt;
  document.getElementById("download").onclick = () => {
    const blob = new Blob([JSON.stringify(saved())], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `real_user_${Date.now()}.json`;
    a.click();
  };
  nextPrompt();
}

// ---------- start-up ----------

async function init() {
  redraw();
  drawPreview(null);
  try {
    ort.env.wasm.numThreads = 1; // GitHub Pages can't enable cross-origin isolation for threads
    const [txt, sess] = await Promise.all([
      fetch("classes.txt").then((r) => r.text()),
      ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] }),
    ]);
    classes = txt.split("\n").map((s) => s.trim()).filter(Boolean);
    session = sess;
    document.getElementById("class-list").textContent = classes.join(" · ");
    showIdle();
    if (COLLECT) setupCollect();
  } catch (err) {
    verdictEl.textContent = "Couldn't load the model. Serve this folder over HTTP (e.g. python -m http.server).";
    console.error(err);
  }
}

init();
