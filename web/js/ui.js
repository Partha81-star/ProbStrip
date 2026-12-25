// Small DOM helpers. `html` escapes every interpolated value unless it is
// wrapped with raw(), so server text can never inject markup.

class Raw {
  constructor(value) { this.value = value; }
  toString() { return this.value; }
}

export const raw = (value) => new Raw(String(value));

const ESCAPES = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
export const esc = (value) => String(value).replace(/[&<>"']/g, (ch) => ESCAPES[ch]);

function renderValue(value) {
  if (value === null || value === undefined || value === false) return "";
  if (value instanceof Raw) return value.value;
  if (Array.isArray(value)) return value.map(renderValue).join("");
  return esc(value);
}

export function html(strings, ...values) {
  let out = "";
  strings.forEach((chunk, index) => {
    out += chunk;
    if (index < values.length) out += renderValue(values[index]);
  });
  return new Raw(out);
}

export const $ = (selector, root = document) => root.querySelector(selector);
export const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

export function mount(element, template) {
  element.innerHTML = renderValue(template);
}

export function toast(message, kind = "info", timeout = 4200) {
  const region = $(".toast-region");
  if (!region) return;
  const node = document.createElement("div");
  node.className = `toast ${kind === "error" ? "error" : ""}`;
  node.setAttribute("role", kind === "error" ? "alert" : "status");
  node.textContent = message;
  region.append(node);
  setTimeout(() => node.remove(), timeout);
}

export function formatDate(iso, withTime = true) {
  if (!iso) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    day: "numeric", month: "short", year: "numeric",
    ...(withTime ? { hour: "2-digit", minute: "2-digit" } : {}),
  });
}

export const riskClass = (level) =>
  ({ High: "high", Moderate: "moderate", Low: "low" }[level] || "neutral");

export function riskChip(level, label) {
  const text = label || { High: "Higher concern", Moderate: "Needs review", Low: "Lower concern" }[level] || "Not rated";
  return html`<span class="chip chip-${riskClass(level)}">${text}</span>`;
}

export const levelClass = (level) =>
  ({ high: "high", moderate: "moderate", low: "low", ok: "low" }[level] || "neutral");

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

export const prefersReducedMotion = () =>
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;
