import { $, html, mount, toast } from "../ui.js";

export async function render({ main, app }) {
  const clinician = app.role === "clinician";
  app.setTitle(clinician ? "Model facts" : "Safety and privacy");
  const [modalities, health] = await Promise.all([app.api.modalities(), app.api.health().catch(() => null)]);

  mount(main, html`
    <header class="page-head">
      <h1>${clinician ? "Model facts and limits" : "Safety and privacy"}</h1>
      <p>What each workflow is built on, how well it performs where that has been measured, and what it can't do.</p>
    </header>
    <div class="two-col">
      <div class="sheet">
        <h2>Before you rely on a result</h2>
        <ul class="plain" style="margin-top:12px">
          <li>ProbStrip is a research and education tool. It does not diagnose disease or prescribe treatment.</li>
          <li>A clear result can't rule a condition out. Several models miss real findings.</li>
          <li>Model scores describe how an image resembles training patterns, not your chance of disease.</li>
          <li>Three workflows use hand-written image rules rather than a trained network; treat them as the least reliable.</li>
        </ul>
        <div class="callout danger" style="margin-top:18px">
          <strong>Get emergency help</strong> for chest pain, trouble breathing, stroke signs, sudden vision loss, heavy bleeding, or thoughts of self-harm. In India call 112 (emergency) or Tele-MANAS on 14416.
        </div>
        <h3>Your privacy</h3>
        <ul class="plain">
          <li>${health?.engine === "browser"
            ? "Images are analysed on this device. They're never uploaded."
            : "Images are analysed in memory and are not saved on the server."}</li>
          <li>Reports are stored only in this browser. Clearing browser data removes them.</li>
          <li>${health?.explanations === "language-model"
            ? "Plain-language wording is generated from the model's text output only. Images and identifiers are never sent."
            : "Plain-language explanations are written by built-in templates; nothing is sent to other services."}</li>
          <li>Remove names, dates of birth, and ID numbers from images before analysing them.</li>
        </ul>
        <div class="btn-row" style="margin-top:18px">
          <button class="btn btn-danger" type="button" id="wipe">Delete all reports from this browser</button>
        </div>
      </div>
      <div class="sheet">
        <h2>Workflows</h2>
        ${modalities.map((m) => html`
          <section style="padding:16px 0;border-bottom:1px solid var(--rule)">
            <h3 style="margin:0 0 6px">${m.title} <span class="chip ${m.engine === "trained" ? "chip-low" : "chip-moderate"}" style="margin-left:6px">${m.engine_label}</span></h3>
            <p class="small">${m.model}. ${m.dataset}.</p>
            ${m.metrics.length ? html`<p class="small" style="margin-top:6px"><strong>Measured:</strong> ${m.metrics.map((x) => `${x.name} ${x.value} (${x.source})`).join("; ")}.</p>` : html`<p class="small muted" style="margin-top:6px">No external validation metrics are available.</p>`}
            <ul class="plain small" style="margin-top:6px">${m.limits.map((l) => html`<li>${l}</li>`)}</ul>
          </section>`)}
        ${health ? html`<p class="muted small" style="margin-top:14px">${health.engine === "browser"
          ? `Version ${health.version}, running in this browser.`
          : `Server version ${health.version}, running on ${health.device.toUpperCase()}.`}</p>` : ""}
      </div>
    </div>
  `);

  $("#wipe", main).addEventListener("click", async () => {
    if (!window.confirm("Delete every report saved in this browser? This can't be undone.")) return;
    await app.store.clear();
    toast("All reports deleted from this browser.");
  });
}
