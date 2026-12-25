import { api } from "./api.js";
import { store } from "./store.js";
import { $, $$, html, mount, prefersReducedMotion, raw, toast } from "./ui.js";

const ICONS = {
  home: '<path d="M3 11l9-7 9 7v9a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/>',
  scan: '<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3M4 12h16"/>',
  pulse: '<path d="M3 12h4l2-5 4 10 2-5h6"/>',
  tools: '<rect x="5" y="3" width="14" height="18" rx="2"/><path d="M9 7h6M9 11h2M13 11h2M9 15h2M13 15h2"/>',
  file: '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4M9 12h6M9 16h6"/>',
  shield: '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/>',
  list: '<path d="M9 6h11M9 12h11M9 18h11M4 6h1M4 12h1M4 18h1"/>',
};

const NAV = {
  patient: [
    { route: "home", href: "#/", label: "Home", icon: "home" },
    { route: "scan", href: "#/scan", label: "Scan an image", short: "Scan", icon: "scan" },
    { route: "symptoms", href: "#/symptoms", label: "Check symptoms", short: "Symptoms", icon: "pulse" },
    { route: "tools", href: "#/tools", label: "Health tools", short: "Tools", icon: "tools" },
    { route: "reports", href: "#/reports", label: "My reports", short: "Reports", icon: "file" },
    { route: "safety", href: "#/safety", label: "Safety and privacy", icon: "shield", desktopOnly: true },
  ],
  clinician: [
    { route: "home", href: "#/", label: "Home", icon: "home" },
    { route: "clinic", href: "#/clinic", label: "Worklist", icon: "list" },
    { route: "scan", href: "#/scan", label: "New scan", short: "Scan", icon: "scan" },
    { route: "calculators", href: "#/calculators", label: "Calculators", icon: "tools" },
    { route: "symptoms", href: "#/symptoms", label: "Symptom triage", short: "Triage", icon: "pulse" },
    { route: "safety", href: "#/safety", label: "Model facts", icon: "shield", desktopOnly: true },
  ],
};

const ROUTES = {
  home: () => import("./pages/home.js"),
  scan: () => import("./pages/scan.js"),
  case: () => import("./pages/case.js"),
  symptoms: () => import("./pages/symptoms.js"),
  tools: () => import("./pages/tools.js"),
  calculators: () => import("./pages/tools.js"),
  reports: () => import("./pages/reports.js"),
  clinic: () => import("./pages/clinic.js"),
  safety: () => import("./pages/safety.js"),
};

const state = {
  role: localStorage.getItem("probstrip.role") === "clinician" ? "clinician" : "patient",
  motionOff: localStorage.getItem("probstrip.motion") === "off" || prefersReducedMotion(),
  scene: null,
  busy: false,
  cleanup: null,
  renderToken: 0,
  firstRender: true,
};

const main = $("#main");

function parseHash() {
  const parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean).map(decodeURIComponent);
  const name = parts[0] || "home";
  return { name: ROUTES[name] ? name : "missing", params: parts.slice(1) };
}

function renderNav(active) {
  const items = NAV[state.role];
  const link = (item, compact) => html`
    <li><a href="${item.href}" ${active === item.route ? html`aria-current="page"` : ""}>
      ${compact ? html`<svg viewBox="0 0 24 24" aria-hidden="true">${raw(ICONS[item.icon])}</svg>` : ""}
      <span>${compact ? item.short || item.label : item.label}</span>
    </a></li>`;
  mount($("#nav-links"), items.map((item) => link(item, false)));
  mount($("#tab-links"), items.filter((item) => !item.desktopOnly).map((item) => link(item, true)));
}

function setRole(role) {
  state.role = role;
  localStorage.setItem("probstrip.role", role);
  document.documentElement.dataset.role = role;
  $$("[data-role-choice]").forEach((button) => button.setAttribute("aria-checked", String(button.dataset.roleChoice === role)));
}

function setSceneMode(name) {
  const hero = name === "home";
  document.documentElement.dataset.scene = state.scene ? (hero ? "hero" : "ambient") : "off";
  state.scene?.setMode(hero ? "hero" : "ambient");
  main.classList.toggle("full-bleed", hero);
}

export const app = {
  api,
  store,
  get role() { return state.role; },
  navigate(hash) {
    if (location.hash === hash) route();
    else location.hash = hash;
  },
  setTitle(title) {
    document.title = title ? `${title} | ProbStrip` : "ProbStrip | Medical image screening";
  },
  // The background animation holds still during an analysis, leaving the graphics
  // chip and the CPU to the models.
  setBusy(busy) {
    state.busy = busy;
    applyScenePause();
  },
};

async function route() {
  const token = ++state.renderToken;
  const { name, params } = parseHash();
  if ((name === "clinic" || name === "calculators") && state.role !== "clinician") setRole("clinician");
  if (name === "tools" && state.role !== "patient") setRole("patient");
  renderNav(name === "case" ? (state.role === "clinician" ? "clinic" : "reports") : name);
  setSceneMode(name);
  if (typeof state.cleanup === "function") state.cleanup();
  state.cleanup = null;

  if (name === "missing") {
    app.setTitle("Page not found");
    mount(main, html`<section class="empty"><h2>This page doesn't exist</h2>
      <p>The link may be out of date.</p><div class="btn-row"><a class="btn btn-primary" href="#/">Go to the home page</a></div></section>`);
    return;
  }
  try {
    const page = await ROUTES[name]();
    if (token !== state.renderToken) return;
    state.cleanup = await page.render({ main, params, app, route: name });
  } catch (error) {
    if (token !== state.renderToken) return;
    console.error(error);
    mount(main, html`<section class="empty"><h2>This page couldn't load</h2>
      <p>${error.message || "Something went wrong."}</p>
      <div class="btn-row"><button class="btn btn-ghost" type="button" data-retry>Try again</button></div></section>`);
    $("[data-retry]", main)?.addEventListener("click", route);
  }
  if (!state.firstRender) {
    window.scrollTo({ top: 0, behavior: "instant" in document.documentElement.style ? "instant" : "auto" });
    main.focus({ preventScroll: true });
  }
  state.firstRender = false;
}

function setMotion(off) {
  state.motionOff = off;
  localStorage.setItem("probstrip.motion", off ? "off" : "on");
  const button = $("#motion-toggle");
  button.setAttribute("aria-pressed", String(off));
  const label = off ? "Play background animation" : "Pause background animation";
  button.title = label;
  button.querySelector(".visually-hidden").textContent = label;
  applyScenePause();
}

function applyScenePause() {
  state.scene?.setPaused(state.motionOff || state.busy);
}

async function startScene() {
  try {
    const { createVesselScene } = await import("./scene/vessels.js");
    state.scene = createVesselScene($("#scene"), { reducedMotion: prefersReducedMotion() });
  } catch (error) {
    console.warn("3D scene unavailable", error);
    state.scene = null;
  }
  applyScenePause();
  // Without a GPU the scene is a still image, so the pause button has nothing to do.
  if (state.scene?.stillOnly) $("#motion-toggle").hidden = true;
  setSceneMode(parseHash().name);
}

$$("[data-role-choice]").forEach((button) => {
  button.addEventListener("click", () => {
    if (button.dataset.roleChoice === state.role) return;
    setRole(button.dataset.roleChoice);
    toast(state.role === "clinician" ? "Clinician view: technical detail and sign-off are shown." : "Patient view: plain-language results are shown.");
    route();
  });
});
$("#motion-toggle").addEventListener("click", () => setMotion(!state.motionOff));
window.addEventListener("hashchange", route);

// GitHub Pages can't send the headers that let the on-device engine use several CPU
// threads, so sw.js adds them. Headers only apply to a page as it loads, so the
// first visit reloads once, early, before anyone has started using the page.
function isolate() {
  const engine = document.querySelector('meta[name="probstrip-engine"]')?.content;
  if (engine !== "browser" || window.crossOriginIsolated || !window.isSecureContext) return;
  if (!("serviceWorker" in navigator)) return;
  const uncontrolled = !navigator.serviceWorker.controller;
  let touched = false;
  for (const type of ["pointerdown", "keydown"]) {
    window.addEventListener(type, () => { touched = true; }, { once: true, capture: true });
  }
  navigator.serviceWorker.register("sw.js")
    .then(() => navigator.serviceWorker.ready)
    .then(() => {
      // Already controlled yet not isolated means this browser can't be: don't retry.
      if (!uncontrolled || touched || performance.now() > 8000) return;
      if (sessionStorage.getItem("probstrip.isolation-reload")) return;
      sessionStorage.setItem("probstrip.isolation-reload", "1");
      location.reload();
    })
    .catch(() => {}); // private browsing and some embedded browsers have no service workers
}

setRole(state.role);
setMotion(state.motionOff);
route();
requestAnimationFrame(() => startScene());
isolate();
