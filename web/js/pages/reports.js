import { $, downloadBlob, formatDate, html, mount, riskClass, toast } from "../ui.js";

export async function render({ main, app }) {
  app.setTitle("My reports");
  const records = await app.store.list();

  mount(main, html`
    <header class="page-head">
      <h1>My reports</h1>
      <p>Reports are saved only in this browser on this device. Nothing is kept on ProbStrip's server.</p>
    </header>
    ${records.length ? html`
      <div class="toolbar">
        <span class="muted">${records.length} saved report${records.length > 1 ? "s" : ""}</span>
        <div class="btn-row">
          <button class="btn btn-ghost btn-small" type="button" id="export-all">Download all as a file</button>
          <button class="btn btn-danger btn-small" type="button" id="clear-all">Delete all</button>
        </div>
      </div>
      <div class="slips">
        ${records.map((r) => html`
          <a class="slip risk-${riskClass(r.finding?.risk_level)}" href="#/case/${encodeURIComponent(r.case_id)}">
            <img src="${r.images?.overlay || r.images?.original}" alt="">
            <div>
              <p>${r.modality.title}</p>
              <h3>${r.finding.primary_condition}</h3>
              <p>${formatDate(r.created_at, false)}</p>
              <p>${r.payload?.clinician_review ? `Reviewed by ${r.payload.clinician_review.reviewer}` : "Not yet reviewed by a clinician"}</p>
            </div>
          </a>`)}
      </div>` : html`
      <section class="empty">
        <h2>No reports yet</h2>
        <p>When you scan an image, the report is saved here so you can come back to it or download it for your doctor.</p>
        <div class="btn-row"><a class="btn btn-primary" href="#/scan">Scan an image</a><a class="btn btn-ghost" href="#/symptoms">Check symptoms</a></div>
      </section>`}
  `);

  $("#export-all", main)?.addEventListener("click", () => {
    const data = records.map(({ images, ...rest }) => rest);
    downloadBlob(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }), "probstrip-reports.json");
  });
  $("#clear-all", main)?.addEventListener("click", async () => {
    if (!window.confirm(`Delete all ${records.length} reports from this browser? This can't be undone.`)) return;
    await app.store.clear();
    toast("All reports deleted.");
    app.navigate("#/reports");
  });
}
