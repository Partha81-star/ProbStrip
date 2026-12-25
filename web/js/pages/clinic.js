import { $, $$, formatDate, html, mount, riskChip } from "../ui.js";

function analytics(records, modalities) {
  const byType = modalities.map((m) => {
    const rows = records.filter((r) => r.modality.id === m.id);
    const count = (level) => rows.filter((r) => r.finding.risk_level === level).length;
    return { title: m.title, total: rows.length, high: count("High"), moderate: count("Moderate"), low: count("Low") };
  }).filter((row) => row.total > 0);
  const max = Math.max(1, ...byType.map((row) => row.total));
  return html`
    <section class="panel" aria-labelledby="mix-title">
      <h2 class="section-title" id="mix-title">Findings by image type</h2>
      ${byType.length ? html`
        <div class="bars">
          ${byType.map((row) => html`
            <div class="bar-row">
              <span>${row.title}</span>
              <div class="bar-track" role="img" aria-label="${row.title}: ${row.high} higher concern, ${row.moderate} needs review, ${row.low} lower concern">
                <span class="bar-seg high" style="width:${(row.high / max) * 100}%"></span>
                <span class="bar-seg moderate" style="width:${(row.moderate / max) * 100}%"></span>
                <span class="bar-seg low" style="width:${(row.low / max) * 100}%"></span>
              </div>
              <span class="hud">${row.total}</span>
            </div>`)}
        </div>
        <div class="legend-row"><span class="high">Higher concern</span><span class="moderate">Needs review</span><span class="low">Lower concern</span></div>
      ` : html`<p class="muted">Charts appear after the first scan.</p>`}
    </section>`;
}

export async function render({ main, app }) {
  app.setTitle("Worklist");
  const [records, modalities] = await Promise.all([app.store.list(), app.api.modalities()]);
  const filters = { status: "pending", modality: "all" };

  const pending = records.filter((r) => !r.payload?.clinician_review);
  const reviewFirst = pending.filter((r) => r.priority?.rank === 3);
  const avgQuality = records.length
    ? Math.round(records.reduce((sum, r) => sum + (r.quality?.score || 0), 0) / records.length)
    : null;

  mount(main, html`
    <header class="page-head">
      <h1>Worklist</h1>
      <p>Every scan from this browser, highest priority first. Priority comes from the model's risk level and image quality; it isn't a diagnosis.</p>
    </header>
    <dl class="stat-row">
      <div class="stat"><dt>Waiting for review</dt><dd>${pending.length}</dd></div>
      <div class="stat"><dt>Marked review first</dt><dd>${reviewFirst.length}</dd></div>
      <div class="stat"><dt>Signed off</dt><dd>${records.length - pending.length}</dd></div>
      <div class="stat"><dt>Average image quality</dt><dd>${avgQuality === null ? "None yet" : `${avgQuality}/100`}</dd></div>
    </dl>
    <section class="panel" style="margin-bottom:24px" aria-labelledby="queue-title">
      <div class="toolbar">
        <h2 class="section-title" id="queue-title" style="margin:0">Cases</h2>
        <div class="btn-row">
          <div class="seg" role="group" aria-label="Review status">
            <button type="button" data-status="pending" aria-pressed="true">Waiting</button>
            <button type="button" data-status="signed" aria-pressed="false">Signed</button>
            <button type="button" data-status="all" aria-pressed="false">All</button>
          </div>
          <select class="input" id="modality-filter" aria-label="Image type" style="width:auto;min-height:40px">
            <option value="all">All image types</option>
            ${modalities.map((m) => html`<option value="${m.id}">${m.title}</option>`)}
          </select>
          <a class="btn btn-primary btn-small" href="#/scan">New scan</a>
        </div>
      </div>
      <div id="queue"></div>
    </section>
    ${analytics(records, modalities)}
  `);

  function renderQueue() {
    const rows = records
      .filter((r) => filters.status === "all" || (filters.status === "signed") === Boolean(r.payload?.clinician_review))
      .filter((r) => filters.modality === "all" || r.modality.id === filters.modality)
      .sort((a, b) => (b.priority?.rank || 0) - (a.priority?.rank || 0) || b.created_at.localeCompare(a.created_at));
    mount($("#queue", main), rows.length ? html`
      <div style="overflow-x:auto">
      <table class="worklist">
        <thead><tr><th>Priority</th><th class="hide-sm">Image</th><th>Finding</th><th class="hide-sm">Type</th><th class="hide-sm">Quality</th><th>Status</th><th class="hide-sm">Created</th></tr></thead>
        <tbody>${rows.map((r) => html`
          <tr data-case="${r.case_id}" tabindex="0">
            <td>${riskChip(r.finding.risk_level, r.priority?.label)}</td>
            <td class="hide-sm"><img class="thumb" src="${r.images?.overlay || r.images?.original}" alt=""></td>
            <td><a href="#/case/${encodeURIComponent(r.case_id)}">${r.finding.primary_condition}</a>${r.finding.model_score != null ? html`<br><span class="muted small">${r.finding.score_label} ${r.finding.model_score}%</span>` : ""}</td>
            <td class="hide-sm">${r.modality.title}</td>
            <td class="hide-sm">${r.quality?.score ?? ""}</td>
            <td>${r.payload?.clinician_review ? html`<span class="chip chip-low">Signed</span>` : html`<span class="chip chip-neutral">Waiting</span>`}</td>
            <td class="hide-sm">${formatDate(r.created_at)}</td>
          </tr>`)}</tbody>
      </table></div>` : html`
      <div class="empty" style="border:0">
        <h2>${records.length ? "Nothing matches these filters" : "No cases yet"}</h2>
        <p>${records.length ? "Change the filters to see other cases." : "Scans you run in this browser appear here, ordered by priority."}</p>
        ${records.length ? "" : html`<div class="btn-row"><a class="btn btn-primary" href="#/scan">Start a scan</a></div>`}
      </div>`);
    $$("tr[data-case]", main).forEach((row) => {
      const open = () => app.navigate(`#/case/${encodeURIComponent(row.dataset.case)}`);
      row.addEventListener("click", (event) => { if (!event.target.closest("a")) open(); });
      row.addEventListener("keydown", (event) => { if (event.key === "Enter") open(); });
    });
  }

  $$("[data-status]", main).forEach((button) => button.addEventListener("click", () => {
    filters.status = button.dataset.status;
    $$("[data-status]", main).forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
    renderQueue();
  }));
  $("#modality-filter", main).addEventListener("change", (event) => {
    filters.modality = event.target.value;
    renderQueue();
  });
  renderQueue();
}
