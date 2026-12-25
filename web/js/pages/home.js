import { modalityArt } from "../art.js";
import { html, mount, raw } from "../ui.js";

export async function render({ main, app }) {
  app.setTitle("");
  const clinician = app.role === "clinician";
  let modalities = [];
  try {
    modalities = await app.api.modalities();
  } catch {
    modalities = [];
  }

  mount(main, html`
    <section class="hero" aria-labelledby="hero-title">
      <div class="hero-copy">
        <h1 id="hero-title">${clinician
          ? "Screen the image, see the model's doubt, sign the report."
          : "See what your scan shows, and where the software isn't sure."}</h1>
        <p class="hero-sub">${clinician
          ? "Six screening workflows with uncertainty maps, a priority worklist, bedside scores, and a sign-off step before anything reaches a patient."
          : "Upload a retinal photo, X-ray, ultrasound, skin photo, or blood smear. ProbStrip screens it, marks uncertain areas, and writes a plain-language report to take to your doctor."}</p>
        <div class="btn-row">
          <a class="btn btn-primary" href="#/scan">${clinician ? "Start a new scan" : "Scan an image"}</a>
          <a class="btn btn-ghost" href="${clinician ? "#/clinic" : "#/symptoms"}">${clinician ? "Open the worklist" : "Check my symptoms"}</a>
        </div>
        <div class="hero-legend" aria-label="What the colours mean">
          <span class="legend-key">Mapped by the model</span>
          <span class="legend-key amber">Model is unsure</span>
          <span class="legend-key cell">Red blood cells</span>
        </div>
      </div>
      <p class="hud-frame" aria-hidden="true"><strong>Retinal vessel tree</strong><br>Monte Carlo dropout, 10 passes</p>
    </section>

    <section class="band" aria-labelledby="types-title">
      <h2 class="section-title" id="types-title">What can I scan?</h2>
      <p class="section-lede">Each workflow says how it works. A trained network learned from labelled images; classical image analysis follows hand-written rules and is less reliable.</p>
      <div class="tiles">
        ${modalities.map((m) => html`
          <a class="tile" href="#/scan/${m.id}">
            <div class="tile-art">${raw(modalityArt(m.id))}</div>
            <span class="engine engine-${m.engine}">${m.engine_label}</span>
            <h3>${m.title}</h3>
            <p>${m.summary}</p>
          </a>`)}
      </div>
    </section>

    <section class="band" aria-labelledby="who-title">
      <h2 class="section-title" id="who-title">Built for both sides of the appointment</h2>
      <div class="audience">
        <div class="audience-card">
          <h3>For patients</h3>
          <ul>
            <li>Results in plain language, with what to do next</li>
            <li>Questions to ask your doctor about each result</li>
            <li>A symptom checker that flags emergencies first</li>
            <li>Diabetes risk and BMI tools</li>
            <li>Reports stay in your browser; download them as PDF</li>
          </ul>
          <a class="btn btn-ghost btn-small" href="#/symptoms">Check symptoms</a>
        </div>
        <div class="audience-card">
          <h3>For clinicians</h3>
          <ul>
            <li>Worklist sorted by priority, with review status</li>
            <li>Uncertainty maps and a 3D relief view of each scan</li>
            <li>Image-quality checks, measurements, and model facts</li>
            <li>NEWS2, CURB-65, qSOFA, CHA₂DS₂-VA, and eGFR</li>
            <li>Sign-off that is printed on the PDF report</li>
          </ul>
          <a class="btn btn-ghost btn-small" href="#/clinic">Open the worklist</a>
        </div>
      </div>
    </section>
  `);
}
