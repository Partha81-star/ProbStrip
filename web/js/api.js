// ProbStrip's data layer. With a ProbStrip server present, requests go to its
// JSON API; on a static host (GitHub Pages) the same methods run in the browser
// (engine/browser.js). The page's <meta name="probstrip-engine"> chooses:
// "server", "browser", or "auto" (use the server when one answers).
// Errors carry a plain explanation so the interface can tell people how to fix the problem.

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function parse(response) {
  if (response.ok) {
    const type = response.headers.get("content-type") || "";
    return type.includes("application/json") ? response.json() : response.blob();
  }
  let message = `The server returned an error (${response.status}).`;
  try {
    const body = await response.json();
    if (typeof body.detail === "string") message = body.detail;
    else if (Array.isArray(body.detail) && body.detail[0]?.msg) message = body.detail[0].msg;
  } catch { /* keep the generic message */ }
  throw new ApiError(message, response.status);
}

// Paths are relative so the app also works from a sub-path such as /ProbStrip/.
async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError("ProbStrip's server can't be reached. Check your connection and try again.", 0);
  }
  return parse(response);
}

const cache = new Map();
function cached(path) {
  if (!cache.has(path)) cache.set(path, request(path).catch((error) => { cache.delete(path); throw error; }));
  return cache.get(path);
}

const serverApi = {
  engine: "server",
  health: () => request("api/health"),
  modalities: () => cached("api/modalities"),
  symptoms: () => cached("api/symptoms"),
  calculators: () => cached("api/calculators"),
  warm: async () => {},
  prepare: async () => true,

  analyze(file, modality, options = {}, signal) {
    const form = new FormData();
    form.append("file", file, file.name || "image.png");
    form.append("modality", modality);
    Object.entries(options).forEach(([key, value]) => form.append(key, String(value)));
    return request("api/analyze", { method: "POST", body: form, signal });
  },

  assessSymptoms(body) {
    return request("api/symptoms/assess", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
  },

  calculate(id, inputs) {
    return request(`api/calculators/${encodeURIComponent(id)}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ inputs }),
    });
  },

  reportPdf(record) {
    return request("api/report/pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        kind: record.kind,
        payload: record.payload,
        original: record.images.original,
        overlay: record.images.overlay || null,
      }),
    });
  },
};

async function serverAnswers() {
  try {
    const response = await fetch("api/health", { cache: "no-store" });
    return response.ok && (response.headers.get("content-type") || "").includes("application/json");
  } catch {
    return false;
  }
}

let chosen;
function engine() {
  chosen ??= (async () => {
    const mode = document.querySelector('meta[name="probstrip-engine"]')?.content || "auto";
    if (mode === "server" || (mode === "auto" && await serverAnswers())) return serverApi;
    return (await import("./engine/browser.js")).browserApi;
  })();
  return chosen;
}

const forward = (method) => async (...args) => (await engine())[method](...args);

export const api = {
  // "server" or "browser": where analysis runs.
  engine: async () => (await engine()).engine,
  health: forward("health"),
  modalities: forward("modalities"),
  symptoms: forward("symptoms"),
  calculators: forward("calculators"),
  warm: forward("warm"),
  prepare: forward("prepare"),
  analyze: forward("analyze"),
  assessSymptoms: forward("assessSymptoms"),
  calculate: forward("calculate"),
  reportPdf: forward("reportPdf"),
};
