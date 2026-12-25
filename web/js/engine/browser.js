// The in-browser engine's page side: the same methods as the server client in
// api.js, answered by a worker that runs ProbStrip's Python code and models locally.

import { ApiError } from "../api.js";

const SITE = new URL("../../", import.meta.url);
const VERSION = "2.0.0";

let worker;
let nextId = 1;
const pending = new Map();

const cancelledError = () => new DOMException("Analysis cancelled.", "AbortError");

function spawn() {
  worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }) => {
    const job = pending.get(data.id);
    if (!job) return;
    if ("status" in data && !("ok" in data)) {
      job.onStatus?.(data.status);
      return;
    }
    pending.delete(data.id);
    if (data.ok) job.resolve(data.value);
    else if (data.aborted) job.reject(cancelledError());
    else job.reject(new ApiError(data.detail, data.status));
  };
  worker.onerror = (event) => {
    event.preventDefault();
    const error = new ApiError("The in-browser engine stopped unexpectedly. Reload the page and try again.", 500);
    pending.forEach((job) => job.reject(error));
    pending.clear();
    worker.terminate();
    worker = undefined;
  };
}

function call(method, args, { onStatus, signal, transfer = [] } = {}) {
  if (signal?.aborted) return Promise.reject(cancelledError());
  if (!worker) spawn();
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, onStatus });
    signal?.addEventListener("abort", () => {
      worker?.postMessage({ cancel: id });
      if (pending.delete(id)) reject(cancelledError());
    }, { once: true });
    worker.postMessage({ id, method, args }, transfer);
  });
}

const catalogs = new Map();
function catalog(name) {
  if (!catalogs.has(name)) {
    catalogs.set(name, fetch(new URL(`data/${name}.json`, SITE))
      .then((response) => {
        if (!response.ok) throw new Error(String(response.status));
        return response.json();
      })
      .catch(() => {
        catalogs.delete(name);
        throw new ApiError("ProbStrip's files couldn't be loaded. Check your connection and reload the page.", 0);
      }));
  }
  return catalogs.get(name);
}

export const browserApi = {
  engine: "browser",

  async health() {
    const modalities = await catalog("modalities");
    return {
      status: "ok",
      version: VERSION,
      device: "browser",
      engine: "browser",
      models: Object.fromEntries(modalities.map((m) => [m.id, true])),
      explanations: "built-in",
    };
  },
  modalities: () => catalog("modalities"),
  symptoms: () => catalog("symptoms"),
  calculators: () => catalog("calculators"),

  // Start loading Python in the background so the first answer comes quickly.
  warm: () => call("warm", []).catch(() => {}),
  // Download the engine and the model a workflow needs before it's used.
  prepare: (modality, onStatus) => call("prepare", [modality], { onStatus }),

  async analyze(file, modality, options = {}, signal, onStatus) {
    const buffer = await file.arrayBuffer();
    return call("analyze", [buffer, modality, options], { onStatus, signal, transfer: [buffer] });
  },

  assessSymptoms: (body) => call("assess", [body]),
  calculate: (id, inputs) => call("calculate", [id, inputs]),

  async reportPdf(record) {
    const request = JSON.stringify({
      kind: record.kind,
      payload: record.payload,
      original: record.images.original,
      overlay: record.images.overlay || null,
    });
    const { bytes } = await call("pdf", [request]);
    return new Blob([bytes], { type: "application/pdf" });
  },
};
