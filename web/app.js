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
let activePointer = null; // pointerId that owns `current`; other fingers are ignored mid-stroke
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
  if (current) return; // a second finger while one stroke is in progress
  try { pad.setPointerCapture(e.pointerId); } catch { /* not a live pointer (e.g. synthetic) */ }
  activePointer = e.pointerId;
  current = [canvasPoint(e)];
  strokes.push(current);
  redraw();
});

pad.addEventListener("pointermove", (e) => {
  if (!current || e.pointerId !== activePointer) return;
  // Coalesced events give smoother lines on fast pen/touch input.
  const co = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
  for (const ev of co.length ? co : [e]) current.push(canvasPoint(ev));
  redraw();
  const now = performance.now();
  if (now - lastLive > LIVE_EVERY_MS) { lastLive = now; predict(); }
});

function endStroke(e) {
  if (!current || e.pointerId !== activePointer) return;
  current = null;
  activePointer = null;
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

// ONNX Runtime Web rejects overlapping run() calls on one session ("Session already
// started"), so every caller (live prediction, benchmark, start-up check) goes through
// this queue: at most one run is in flight at a time.
let runQueue = Promise.resolve();
function runModel(input) {
  const run = runQueue.then(async () => {
    const tensor = new ort.Tensor("float32", input, [1, 1, 28, 28]);
    const out = await session.run({ input: tensor });
    return Array.from(out.logits.data);
  });
  runQueue = run.catch(() => {}); // one failed run must not block the ones after it
  return run;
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
  } catch (err) {
    // Don't leave the previous drawing's guesses on screen as if they were current.
    console.error(err);
    verdictEl.textContent = "Something went wrong while guessing. Try Clear.";
    guessesEl.replaceChildren();
  } finally {
    busy = false;
    if (pending) { pending = false; predict(); }
  }
}

// ---------- 4. UI ----------

function showIdle() {
  verdictEl.textContent = COLLECT ? "Draw the prompt above." : "Start drawing…";
  guessesEl.replaceChildren();
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function showGuesses(probs) {
  const top = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  const [p0, i0] = top[0];
  const name = classes[i0];
  verdictEl.textContent = p0 >= CONFIDENT ? `I think it's ${article(name)} ${name}!` : "Hmm… keep going";
  // Labels go in as text, never as HTML.
  guessesEl.replaceChildren(...top.map(([p, i]) => {
    const li = el("li");
    const bar = el("span", "bar");
    const fill = el("span");
    fill.style.width = `${(p * 100).toFixed(1)}%`;
    bar.append(fill);
    li.append(el("span", "label", classes[i]), bar, el("span", "pct", `${Math.round(p * 100)}%`));
    return li;
  }));
}

function article(w) { return /^[aeiou]/i.test(w) ? "an" : "a"; }

// Latency benchmark: median of 100 runs on the current (or a blank) input.
// Runs share the queue in runModel, so drawing during a benchmark is safe (those runs
// just wait their turn, and a run that waited shows up as a slower time).
const benchBtn = document.getElementById("bench");
const benchOut = document.getElementById("bench-out");
benchBtn.onclick = async () => {
  if (!session || benchBtn.disabled) return;
  benchBtn.disabled = true;
  benchOut.textContent = "running…";
  try {
    const input = lastInput || new Float32Array(784);
    const times = [];
    for (let i = 0; i < 150; i++) await runModel(input); // warm-up: WASM is slow for the first ~100 runs
    for (let i = 0; i < 100; i++) {
      const t0 = performance.now();
      await runModel(input);
      times.push(performance.now() - t0);
    }
    times.sort((a, b) => a - b);
    benchOut.textContent =
      `median ${times[50].toFixed(2)} ms, p90 ${times[90].toFixed(2)} ms (${MODEL_URL}, ${navigator.userAgent.match(/(Firefox|Edg|Chrome|Safari)\/[\d.]+/)?.[0] || "browser"})`;
  } catch (err) {
    console.error(err);
    benchOut.textContent = "benchmark failed (see console)";
  } finally {
    benchBtn.disabled = false;
  }
};

// ---------- 5. collect mode: the real-user test ----------

const STORE = "doodle-collect";
let target = null;

function nextPrompt() {
  target = classes[Math.floor(Math.random() * classes.length)];
  const el = document.getElementById("prompt");
  el.hidden = false;
  el.replaceChildren(`Draw ${article(target)} `, Object.assign(document.createElement("strong"), { textContent: target }));
  strokes = []; redraw(); predict();
}

// Throws if the stored value isn't a JSON list: callers must not overwrite it then,
// or a corrupt store would silently replace every drawing collected so far.
function saved() {
  const raw = localStorage.getItem(STORE);
  if (raw === null) return [];
  const all = JSON.parse(raw);
  if (!Array.isArray(all)) throw new Error("stored drawings are not a list");
  return all;
}

function setupCollect() {
  const status = document.getElementById("collect-status");
  const countEl = document.getElementById("collect-count");
  const saveBtn = document.getElementById("save");
  document.getElementById("collect").hidden = false;
  try {
    countEl.textContent = saved().length;
  } catch (err) {
    console.error(err);
    saveBtn.disabled = true;
    status.textContent = "Saved drawings can't be read, so saving is off to avoid overwriting them. Download JSON to keep what's there.";
  }
  saveBtn.onclick = () => {
    if (current || strokes.length === 0) return;
    // Preprocess the strokes on screen now. lastInput can be one prediction behind
    // (e.g. the final stroke's prediction is still queued), which would save a
    // drawing with strokes missing.
    const pixels = preprocess();
    let all;
    try {
      all = saved();
      all.push({ label: target, pixels: Array.from(pixels, (v) => +v.toFixed(4)),
                 model: MODEL_URL, ts: new Date().toISOString() });
      localStorage.setItem(STORE, JSON.stringify(all));
    } catch (err) {
      console.error(err);
      status.textContent = err.name === "QuotaExceededError"
        ? "Not saved: browser storage is full. Download JSON, then clear this site's data to keep going."
        : "Not saved: stored drawings can't be read. Download JSON to keep what's there.";
      return; // keep the drawing on screen; nothing was written
    }
    status.textContent = "";
    countEl.textContent = all.length;
    nextPrompt();
  };
  document.getElementById("skip").onclick = nextPrompt;
  document.getElementById("download").onclick = () => {
    // Exactly what's stored, even if it doesn't parse, so nothing is lost.
    const blob = new Blob([localStorage.getItem(STORE) ?? "[]"], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `real_user_${Date.now()}.json`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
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
      // fetch() doesn't reject on 404: without this check an error page would become the labels
      fetch("classes.txt").then((r) => {
        if (!r.ok) throw new Error(`classes.txt: HTTP ${r.status}`);
        return r.text();
      }),
      ort.InferenceSession.create(MODEL_URL, { executionProviders: ["wasm"] }),
    ]);
    classes = txt.split("\n").map((s) => s.trim()).filter(Boolean);
    session = sess;
    // The model and the label list are exported separately: a mismatch would show wrong
    // names with no error. Check it with one blank run (which also warms up WASM).
    const outputs = (await runModel(new Float32Array(784))).length;
    if (outputs !== classes.length) {
      throw new Error(`${MODEL_URL} has ${outputs} outputs but classes.txt lists ${classes.length} labels`);
    }
  } catch (err) {
    session = null; // not ready: predict() and the benchmark stay off
    console.error(err);
    verdictEl.textContent = location.protocol === "file:"
      ? "Couldn't load the model. Serve this folder over HTTP (e.g. python -m http.server)."
      : "Couldn't load the model. See the browser console for details.";
    return;
  }
  document.getElementById("class-list").textContent = classes.join(" · ");
  showIdle();
  if (COLLECT) setupCollect();
  else if (strokes.length) predict(); // drew while the model was loading
}

init();
