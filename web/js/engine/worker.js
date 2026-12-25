// ProbStrip's in-browser engine, run in a worker so the page stays responsive.
// Pyodide (Python compiled to WebAssembly) runs the same analysis, report, triage,
// and calculator code as the server; ONNX Runtime Web runs the neural networks.
// Everything happens on this device: images are never uploaded.

const SITE = new URL("../../", import.meta.url);
// The build copies both runtimes into the site (tools/browser_runtime.json pins them),
// so nothing loads from another server.
const PYODIDE_URL = new URL("vendor/pyodide/", SITE).href;
const ORT_URL = new URL("vendor/onnxruntime/", SITE).href;

const MODEL_LABELS = { retina: "retinal vessel model", chest: "chest X-ray model", bone: "fracture model" };
// Models are kept in Cache Storage, keyed by version, so each downloads once.
const MODEL_CACHE = "probstrip-models";
const IMAGING = ["numpy", "opencv-python"];

let pyodidePromise;
let enginePromise;
let manifestPromise;
const loaded = new Set();
const sessions = new Map();
const cancelled = new Set();

class EngineError extends Error {
  constructor(detail, status = 500) {
    super(detail);
    this.status = status;
  }
}

const abortError = () => new DOMException("Analysis cancelled.", "AbortError");
const megabytes = (bytes) => (bytes / 1e6).toFixed(0);

function unwrap(text) {
  const reply = JSON.parse(text);
  if (!reply.ok) throw new EngineError(reply.detail, reply.status);
  return reply;
}

async function fetchOk(url, what) {
  let response;
  try {
    response = await fetch(url);
  } catch {
    throw new EngineError(`The ${what} couldn't be downloaded. Check your connection and try again.`, 503);
  }
  if (!response.ok) throw new EngineError(`The ${what} couldn't be downloaded (${response.status}).`, 503);
  return response;
}

function manifest() {
  manifestPromise ??= fetchOk(new URL("py/manifest.json", SITE), "engine manifest").then((r) => r.json());
  return manifestPromise;
}

function python(status) {
  pyodidePromise ??= (async () => {
    status("Loading the analysis engine. This happens once; later visits are faster.");
    let loadPyodide;
    try {
      ({ loadPyodide } = await import(`${PYODIDE_URL}pyodide.mjs`));
    } catch {
      throw new EngineError("The analysis engine couldn't be downloaded. Check your connection and try again.", 503);
    }
    const py = await loadPyodide({ indexURL: PYODIDE_URL });
    const code = await fetchOk(new URL("py/probstrip.zip", SITE), "analysis code");
    py.unpackArchive(await code.arrayBuffer(), "zip", { extractDir: "/home/pyodide/probstrip" });
    py.runPython("import sys; sys.path.insert(0, '/home/pyodide/probstrip')");
    return py;
  })().catch((error) => {
    pyodidePromise = undefined;
    throw error;
  });
  return pyodidePromise;
}

async function engine(status) {
  const py = await python(status);
  enginePromise ??= Promise.resolve(py.pyimport("server.browser_engine"));
  return { py, engine: await enginePromise };
}

async function packages(py, names, status, message) {
  const missing = names.filter((name) => !loaded.has(name));
  if (!missing.length) return;
  status(message);
  await py.loadPackage(missing, { messageCallback: () => {}, errorCallback: (m) => console.warn(m) });
  missing.forEach((name) => loaded.add(name));
}

async function imaging(py, status) {
  await packages(py, IMAGING, status, "Loading image tools (NumPy and OpenCV). This happens once.");
}

async function pdfWriter(py, status) {
  if (loaded.has("reportlab")) return;
  await packages(py, ["micropip", "pillow", "charset-normalizer"], status, "Loading the PDF writer.");
  const { reportlab } = await manifest();
  const micropip = py.pyimport("micropip");
  try {
    await micropip.install.callKwargs(new URL(`py/${reportlab}`, SITE).href, { deps: false });
  } finally {
    micropip.destroy();
  }
  loaded.add("reportlab");
}

// Threads need cross-origin isolation (sw.js provides it on hosts that can't set the
// headers). Past four, threads mostly add overhead for these models.
const THREADS = self.crossOriginIsolated ? Math.min(4, Math.ceil((navigator.hardwareConcurrency || 2) / 2)) : 1;

// Two builds of ONNX Runtime: the plain WebAssembly one runs the X-ray models, and
// the WebGPU one runs the retina model on the graphics chip, several times faster.
const ORT_BUILDS = { wasm: "ort.wasm.min.mjs", webgpu: "ort.webgpu.min.mjs" };
const ortPromises = {};

function onnx(build = "wasm") {
  ortPromises[build] ??= import(`${ORT_URL}${ORT_BUILDS[build]}`)
    .then((module) => {
      const ort = module.default ?? module;
      ort.env.wasm.wasmPaths = ORT_URL;
      ort.env.wasm.numThreads = THREADS;
      return ort;
    })
    .catch(() => {
      delete ortPromises[build];
      throw new EngineError("The model runtime couldn't be downloaded. Check your connection and try again.", 503);
    });
  return ortPromises[build];
}

// Whether this browser can run models on the graphics chip. Set to false for the
// rest of the visit if WebGPU fails, so the CPU takes over.
let gpuPromise;
function gpuAvailable() {
  gpuPromise ??= (async () => {
    try {
      const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
      // A "fallback" adapter emulates the GPU on the CPU, slower than plain WebAssembly.
      return Boolean(adapter) && !(adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter);
    } catch {
      return false;
    }
  })();
  return gpuPromise;
}
function disableGpu(error) {
  console.warn("WebGPU failed; the retina model will run on the CPU.", error);
  gpuPromise = Promise.resolve(false);
}

async function download(url, label, status) {
  const response = await fetchOk(url, label);
  const total = Number(response.headers.get("content-length")) || 0;
  if (!response.body || !total) return new Uint8Array(await response.arrayBuffer());
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  let shown = -1;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    const step = Math.floor((Math.min(received, total) / total) * 20);
    if (step !== shown) {
      shown = step;
      status(`Downloading the ${label}: ${megabytes(Math.min(received, total))} of ${megabytes(total)} MB. This happens once.`);
    }
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.length;
  }
  return bytes;
}

async function openCache(current) {
  try {
    const cache = await caches.open(MODEL_CACHE);
    // Drop superseded versions of the models.
    const keys = await cache.keys();
    await Promise.all(keys.filter((request) => !current.has(request.url)).map((request) => cache.delete(request)));
    return cache;
  } catch {
    return null; // private browsing or an insecure origin: download each visit
  }
}

let cachePromise;
async function modelBytes(task, status) {
  const { models } = await manifest();
  const model = models[task];
  const label = MODEL_LABELS[task];
  if (!model || !label) throw new EngineError(`Unknown model task '${task}'.`);
  const url = (name) => new URL(`models/${models[name].file}?v=${models[name].version}`, SITE).href;
  cachePromise ??= openCache(new Set(Object.keys(models).map(url)));
  const cache = await cachePromise;
  const hit = await cache?.match(url(task));
  if (hit) return { label, bytes: new Uint8Array(await hit.arrayBuffer()) };
  const bytes = await download(url(task), label, status);
  try {
    await cache?.put(url(task), new Response(bytes, { headers: { "Content-Type": "application/octet-stream" } }));
  } catch { /* storage full: the model still works this visit */ }
  return { label, bytes };
}

// The retina model takes its dropout masks as inputs (tools/export_onnx.py), named
// like mask3_c256_p0.2: drop each of 256 channels with probability 0.2.
function maskSpecs(model) {
  return model.inputNames.filter((name) => name.startsWith("mask")).map((name) => {
    const [, channels, p] = name.match(/_c(\d+)_p([\d.]+)$/);
    return { name, channels: Number(channels), p: Number(p) };
  });
}

// A fresh set of masks makes each pass a different sample of the network.
function retinaFeeds(ort, model, input, sample = true) {
  const feeds = { [model.inputNames[0]]: input };
  for (const { name, channels, p } of maskSpecs(model)) {
    const mask = new Float32Array(channels);
    for (let i = 0; i < channels; i++) mask[i] = !sample ? 1 : Math.random() >= p ? 1 / (1 - p) : 0;
    feeds[name] = new ort.Tensor("float32", mask, [1, channels, 1, 1]);
  }
  return feeds;
}

// The retina pipeline resizes every image to 256 x 256 (clinical/analysis.resize_scan).
const RETINA_SHAPE = [1, 1, 256, 256];

async function createSession(task, status) {
  const { label, bytes } = await modelBytes(task, status);
  status(`Starting the ${label}.`);
  const options = { graphOptimizationLevel: "all" };
  if (task === "retina" && (await gpuAvailable())) {
    let model;
    try {
      const ort = await onnx("webgpu");
      model = await ort.InferenceSession.create(bytes, { ...options, executionProviders: ["webgpu"] });
      // The first run compiles the GPU programs; do it now rather than mid-analysis.
      const input = new ort.Tensor("float32", new Float32Array(RETINA_SHAPE[2] * RETINA_SHAPE[3]), RETINA_SHAPE);
      await model.run(retinaFeeds(ort, model, input, false));
      return { ort, model, gpu: true };
    } catch (error) {
      disableGpu(error);
      await model?.release().catch(() => {});
    }
  }
  const ort = await onnx("wasm");
  return { ort, model: await ort.InferenceSession.create(bytes, { ...options, executionProviders: ["wasm"] }), gpu: false };
}

function session(task, status) {
  if (!sessions.has(task)) {
    sessions.set(task, createSession(task, status).catch((error) => {
      sessions.delete(task);
      throw error;
    }));
  }
  return sessions.get(task);
}

async function retinaPasses(id, task, input, passes, status) {
  const [, , height, width] = input.dims;
  const data = new Float32Array(passes * height * width);
  for (let attempt = 0; ; attempt++) {
    const { ort, model, gpu } = await session(task, status);
    const where = gpu ? " on the graphics chip" : "";
    try {
      const tensor = new ort.Tensor("float32", input.data, input.dims);
      for (let pass = 0; pass < passes; pass++) {
        if (cancelled.has(id)) throw abortError();
        status(`Running the vessel model${where}: pass ${pass + 1} of ${passes}.`);
        const output = await model.run(retinaFeeds(ort, model, tensor));
        data.set(output[model.outputNames[0]].data, pass * height * width);
      }
      return data;
    } catch (error) {
      // A GPU that fails mid-run (a lost device, say) hands over to the CPU once.
      if (!gpu || attempt > 0 || error?.name === "AbortError") throw error;
      disableGpu(error);
      sessions.delete(task);
      await model.release().catch(() => {});
    }
  }
}

const MODALITY_TASK = { retina: "retina", chest: "chest", bone: "bone" };

async function prepare(modality, status) {
  const { py } = await engine(status);
  await imaging(py, status);
  if (MODALITY_TASK[modality]) await session(MODALITY_TASK[modality], status);
  return true;
}

async function analyze(id, buffer, modality, options, status) {
  const { py, engine: bridge } = await engine(status);
  await imaging(py, status);
  if (cancelled.has(id)) throw abortError();
  const run = bridge.start_analysis(new Uint8Array(buffer), modality, JSON.stringify(options || {}));
  if (typeof run === "string") unwrap(run);
  try {
    status("Checking image quality.");
    let reply = unwrap(run.advance());
    while (reply.request) {
      const { task, shape, passes } = reply.request;
      const { ort, model } = await session(task, status);
      if (cancelled.has(id)) throw abortError();
      const raw = run.input_bytes();
      const bytes = raw.toJs();
      raw.destroy();
      const input = { data: new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4), dims: shape };
      let data;
      let dims;
      if (task === "retina") {
        data = await retinaPasses(id, task, input, passes, status);
        dims = [passes, shape[2], shape[3]];
      } else {
        status(task === "bone" ? "Looking for fracture patterns." : "Scoring the chest X-ray.");
        const feeds = { [model.inputNames[0]]: new ort.Tensor("float32", input.data, shape) };
        const output = (await model.run(feeds))[model.outputNames[0]];
        data = output.data;
        dims = Array.from(output.dims);
      }
      status("Writing the report.");
      reply = unwrap(run.advance(data, dims));
    }
    return reply.value;
  } finally {
    run.destroy();
  }
}

async function pdf(requestJson, status) {
  const { py, engine: bridge } = await engine(status);
  await imaging(py, status);
  await pdfWriter(py, status);
  status("Writing the PDF.");
  const { value } = unwrap(bridge.pdf_report(requestJson));
  const raw = bridge.take_pdf();
  const bytes = raw.toJs();
  raw.destroy();
  return { filename: value.filename, bytes: bytes.buffer };
}

async function assess(body, status) {
  const { engine: bridge } = await engine(status);
  return unwrap(bridge.assess(JSON.stringify(body))).value;
}

async function calculate(calculatorId, inputs, status) {
  const { engine: bridge } = await engine(status);
  return unwrap(bridge.calculate(calculatorId, JSON.stringify(inputs || {}))).value;
}

function describe(error) {
  if (error instanceof EngineError) return { status: error.status, detail: error.message };
  // An unexpected Python exception: keep the last line, which names the problem.
  const lines = String(error?.message || error).trim().split("\n");
  console.error(error);
  return { status: 500, detail: `The in-browser analysis failed: ${lines[lines.length - 1]}` };
}

self.onmessage = async ({ data }) => {
  if (data.cancel) {
    cancelled.add(data.cancel);
    return;
  }
  const { id, method, args } = data;
  const status = (text) => self.postMessage({ id, status: text });
  try {
    let value;
    const transfer = [];
    if (method === "analyze") value = await analyze(id, ...args, status);
    else if (method === "pdf") {
      value = await pdf(args[0], status);
      transfer.push(value.bytes);
    } else if (method === "assess") value = await assess(args[0], status);
    else if (method === "calculate") value = await calculate(args[0], args[1], status);
    else if (method === "prepare") value = await prepare(args[0], status);
    else if (method === "warm") value = Boolean(await engine(status));
    else throw new EngineError(`Unknown engine method '${method}'.`);
    self.postMessage({ id, ok: true, value }, transfer);
  } catch (error) {
    if (error?.name === "AbortError") self.postMessage({ id, ok: false, aborted: true });
    else self.postMessage({ id, ok: false, ...describe(error) });
  } finally {
    cancelled.delete(id);
  }
};
