import { $, $$, downloadBlob, formatDate, html, mount, riskChip, toast } from "../ui.js";

const THRESHOLDS = { chest: { value: 29, label: "Operating threshold 29%" }, bone: { value: 25, label: "Detection threshold 25%" } };

const MEASURE_LABELS = {
  visible_vessel_coverage_percent: ["Visible vessel coverage", "%"],
  central_vessel_coverage_percent: ["Central vessel coverage", "%"],
  low_confidence_area_percent: ["Area needing review", "%"],
  fractal_dimension: ["Fractal dimension", ""],
  estimated_mean_width_pixels: ["Mean vessel width", " px"],
  branch_region_count: ["Branch regions", ""],
  endpoint_region_count: ["Endpoint regions", ""],
  vessel_component_count: ["Vessel components", ""],
  skeleton_density_percent: ["Skeleton density", "%"],
  mean_model_variance: ["Mean model variance", ""],
};

function layersFor(record) {
  const images = record.images || {};
  const layers = [];
  if (images.overlay) layers.push({ id: "overlay", label: "Findings" });
  if (images.overlay) layers.push({ id: "wipe", label: "Compare" });
  layers.push({ id: "original", label: "Original" });
  if (images.uncertainty) layers.push({ id: "uncertainty", label: "Uncertainty" });
  if (images.enhanced) layers.push({ id: "enhanced", label: "Enhanced" });
  if (images.height) layers.push({ id: "relief", label: "3D relief" });
  return layers;
}

function scoreMeter(record) {
  const finding = record.finding;
  const score = finding.model_score;
  if (score === null || score === undefined) {
    return html`<p class="muted" style="margin-top:12px"><strong>${finding.score_label || "Status"}:</strong> ${finding.score_text || "Screening completed"}</p>`;
  }
  const threshold = THRESHOLDS[record.modality.id];
  return html`
    <div class="meter" role="img" aria-label="${finding.score_label}: ${score}%">
      <div class="meter-bar">
        <span class="meter-fill" style="width:${Math.max(0, Math.min(100, score))}%"></span>
        ${threshold ? html`<span class="meter-threshold" style="left:${threshold.value}%" title="${threshold.label}"></span>` : ""}
      </div>
      <div class="meter-labels"><span>${finding.score_label}: <strong>${score}%</strong></span><span>${threshold ? threshold.label : "0–100%"}</span></div>
    </div>
    <p class="muted small">A model score is not the chance you have the condition. It shows how strongly the image resembles the pattern the model learned.</p>`;
}

function qualityBlock(record, clinician) {
  const quality = record.quality || {};
  const chip = quality.checks?.some((c) => c.status === "fail") ? "high" : quality.checks?.some((c) => c.status === "review") ? "moderate" : "low";
  return html`
    <h3>Image quality</h3>
    <p><span class="chip chip-${chip}">${quality.status || "Not assessed"}</span></p>
    <p class="muted" style="margin-top:8px">${quality.summary || ""}</p>
    ${clinician && quality.checks?.length ? html`
      <table class="data-table" style="margin-top:12px">
        <thead><tr><th>Check</th><th class="num">Value</th><th>Result</th></tr></thead>
        <tbody>${quality.checks.map((c) => html`<tr>
          <td>${c.name}${c.guidance && c.status !== "pass" ? html`<br><span class="muted small">${c.guidance}</span>` : ""}</td>
          <td class="num">${c.value} ${c.unit}</td>
          <td class="status-${c.status}">${{ pass: "Pass", review: "Review", fail: "Retake" }[c.status]}</td></tr>`)}</tbody>
      </table>` : ""}`;
}

function measuresBlock(record, clinician) {
  const measures = record.measures || {};
  if (record.kind === "retinal") {
    const keys = clinician ? Object.keys(MEASURE_LABELS) : ["visible_vessel_coverage_percent", "low_confidence_area_percent"];
    const rows = keys.filter((k) => measures[k] !== undefined);
    if (!rows.length) return "";
    return html`
      <h3>Vessel measurements</h3>
      <table class="data-table"><tbody>${rows.map((k) => html`<tr><td>${MEASURE_LABELS[k][0]}</td><td class="num">${Number(measures[k]).toFixed(k.includes("variance") ? 5 : 2)}${MEASURE_LABELS[k][1]}</td></tr>`)}</tbody></table>
      <p class="muted small" style="margin-top:8px">These describe the vessel map and the model's uncertainty. They are not disease scores.</p>`;
  }
  const counts = measures.cell_counts || record.finding.cell_counts;
  if (counts) {
    return html`
      <h3>Cells counted in this image</h3>
      <table class="data-table"><tbody>
        <tr><td>Red blood cells</td><td class="num">${counts.rbc_in_frame}</td></tr>
        <tr><td>White blood cells</td><td class="num">${counts.wbc_in_frame}</td></tr>
        <tr><td>Platelets</td><td class="num">${counts.platelet_in_frame}</td></tr>
      </tbody></table>
      <p class="muted small" style="margin-top:8px">Counts are for this image only, not per microlitre of blood.</p>`;
  }
  return "";
}

function differentialBlock(record, clinician) {
  const rows = record.finding.differential_diagnoses || [];
  const detections = (record.finding.detections || []).filter((d) => d.box);
  if (!rows.length && !(clinician && detections.length)) return "";
  const table = rows.length ? html`
    <table class="data-table">
      <thead><tr><th>Pattern</th><th class="num">Score</th><th>Evidence</th></tr></thead>
      <tbody>${rows.map((d) => html`<tr><td>${d.condition}</td><td class="num">${d.probability_percent}%</td><td>${d.evidence}</td></tr>`)}</tbody>
    </table>` : "";
  const boxes = clinician && detections.length ? html`
    <p class="small" style="margin-top:10px"><strong>Detections:</strong> ${detections.map((d, i) => `#${i + 1} at [${d.box.map((v) => Math.round(v)).join(", ")}] confidence ${(d.confidence * 100).toFixed(1)}%`).join("; ")}</p>` : "";
  return clinician
    ? html`<h3>Pattern assessment</h3>${table}${boxes}`
    : html`<details style="margin-top:22px"><summary><strong>Pattern assessment details</strong></summary><div style="margin-top:10px">${table}</div></details>`;
}

function reviewBlock(record, clinician) {
  const review = record.payload?.clinician_review;
  const stamp = review ? html`
    <div class="signed-stamp">Reviewed by ${review.reviewer}<small>${formatDate(review.reviewed_at)}</small></div>
    ${review.impression ? html`<p style="margin-top:12px"><strong>Clinical impression:</strong> ${review.impression}</p>` : ""}
    ${review.recommendation ? html`<p style="margin-top:6px"><strong>Recommended next step:</strong> ${review.recommendation}</p>` : ""}
    ${review.note && clinician ? html`<p style="margin-top:6px" class="muted"><strong>Note:</strong> ${review.note}</p>` : ""}` : "";
  if (!clinician) {
    return review ? html`<section class="signoff"><h3 style="margin-top:0">Clinician review</h3>${stamp}</section>` : "";
  }
  return html`
    <section class="signoff no-print" aria-labelledby="signoff-title">
      <h3 id="signoff-title" style="margin-top:0">Clinician sign-off</h3>
      ${review ? html`<div style="margin-bottom:18px">${stamp}</div>` : html`<p class="muted" style="margin-bottom:14px">This report is preliminary until a qualified clinician reviews the original image and signs below.</p>`}
      <form id="signoff-form" class="form-grid">
        <label class="field"><span>Reviewer name</span><input class="input" name="reviewer" required maxlength="80" value="${review?.reviewer || ""}" autocomplete="name"></label>
        <label class="field"><span>Clinical impression</span><input class="input" name="impression" maxlength="200" value="${review?.impression || ""}"></label>
        <label class="field span-2"><span>Recommended next step</span><input class="input" name="recommendation" maxlength="240" value="${review?.recommendation || ""}"></label>
        <label class="field span-2"><span>Note (image limitations, corrections)</span><textarea class="input" name="note" rows="3" maxlength="800">${review?.note || ""}</textarea></label>
        <label class="check span-2"><input type="checkbox" name="confirm" required><span>I reviewed the original image and the patient context, not only the AI output.</span></label>
        <div class="span-2"><button class="btn btn-primary" type="submit">${review ? "Update sign-off" : "Sign report"}</button></div>
      </form>
    </section>`;
}

export async function render({ main, params, app }) {
  const id = params[0];
  const record = id ? await app.store.get(id) : null;
  if (!record) {
    app.setTitle("Report not found");
    mount(main, html`<section class="empty"><h2>This report isn't in this browser</h2>
      <p>Reports are stored only on the device that created them, and clearing browser data removes them.</p>
      <div class="btn-row"><a class="btn btn-primary" href="#/scan">Scan an image</a><a class="btn btn-ghost" href="#/reports">See saved reports</a></div></section>`);
    return;
  }
  const clinician = app.role === "clinician";
  const modalities = await app.api.modalities().catch(() => []);
  const facts = modalities.find((m) => m.id === record.modality.id) || {};
  const finding = record.finding;
  const explanation = finding.patient_explanation || {};
  const guidance = record.guidance || {};
  const layers = layersFor(record);
  app.setTitle(`${finding.primary_condition}`);

  mount(main, html`
    <p class="no-print" style="margin-bottom:18px"><a href="${clinician ? "#/clinic" : "#/reports"}">${clinician ? "Back to the worklist" : "Back to my reports"}</a></p>
    <div class="case-layout">
      <section class="viewer" aria-label="Image viewer">
        <div class="viewer-frame">
          <div class="viewer-stage" id="stage"></div>
          <div class="viewer-hud"><span>${record.modality.title}<br>${record.modality.engine_label}</span><span>${record.source_note || record.case_id}</span></div>
        </div>
        <div class="viewer-toolbar">
          <div class="seg" role="group" aria-label="Image layer">
            ${layers.map((layer, index) => html`<button type="button" data-layer="${layer.id}" aria-pressed="${String(index === 0)}">${layer.label}</button>`)}
          </div>
          <label id="slider-wrap"><span id="slider-label">Overlay</span><input type="range" id="layer-slider" min="0" max="100" value="100"></label>
        </div>
      </section>

      <article class="sheet" aria-labelledby="finding-title">
        <header class="sheet-head">
          <div class="letterhead"><img src="/img/mark.svg" alt="" width="26" height="26">ProbStrip screening report</div>
          <div class="sheet-meta">Reference <span class="nowrap">${record.case_id}</span><br>${formatDate(record.created_at)}<br>${record.modality.label}</div>
        </header>
        <div class="finding-head">${riskChip(finding.risk_level)}${clinician && record.priority ? html`<span class="chip chip-neutral">${record.priority.label}</span>` : ""}</div>
        <h2 class="finding-title" id="finding-title">${finding.primary_condition}</h2>
        ${scoreMeter(record)}

        <h3>What this means</h3>
        <p>${explanation.patient_summary || finding.summary}</p>
        <h3>What to do next</h3>
        <p>${explanation.next_steps || finding.recommendation}</p>
        ${guidance.timing ? html`<p class="muted" style="margin-top:6px">${guidance.timing}</p>` : ""}
        <div class="callout danger" style="margin-top:18px"><strong>Don't wait for this report.</strong> ${guidance.seek_care_now_if || explanation.urgent_warning || "Seek urgent care if symptoms are severe or getting worse."}</div>

        ${guidance.questions?.length ? html`
          <h3>Questions to ask your doctor</h3>
          <ul class="plain">${guidance.questions.map((q) => html`<li>${q}</li>`)}</ul>
          <p class="muted small" style="margin-top:8px">${guidance.what_happens_next}</p>` : ""}

        ${measuresBlock(record, clinician)}
        ${differentialBlock(record, clinician)}
        ${qualityBlock(record, clinician)}

        <h3>About this result</h3>
        <dl class="facts">
          <dt>How it works</dt><dd>${facts.engine_label || record.modality.engine_label}: ${facts.model || record.modality.model}</dd>
          <dt>Trained or tuned on</dt><dd>${facts.dataset || "See model facts"}</dd>
          ${facts.metrics?.length ? html`<dt>Measured performance</dt><dd>${facts.metrics.map((m) => `${m.name} ${m.value}`).join(", ")}</dd>` : ""}
          <dt>Limits</dt><dd>${(facts.limits || []).join(". ")}${facts.limits?.length ? "." : ""}</dd>
        </dl>

        ${reviewBlock(record, clinician)}

        <hr>
        <div class="btn-row no-print">
          <button class="btn btn-primary" type="button" id="pdf-btn">Download PDF</button>
          <button class="btn btn-ghost" type="button" id="print-btn">Print</button>
          ${clinician ? html`<button class="btn btn-ghost" type="button" id="json-btn">Export data</button>` : ""}
          <button class="btn btn-danger" type="button" id="delete-btn">Delete</button>
        </div>
        <p class="muted small" style="margin-top:14px">${record.payload?.safety_notice || "This screening result is not a final diagnosis."}</p>
      </article>
    </div>
  `);

  // ---------------------------------------------------------------- viewer
  const stage = $("#stage", main);
  const slider = $("#layer-slider", main);
  const sliderWrap = $("#slider-wrap", main);
  const sliderLabel = $("#slider-label", main);
  let relief = null;
  let reliefToken = 0;
  let layer = layers[0].id;

  function imageEl(src, alt, className = "") {
    const img = new Image();
    img.src = src;
    img.alt = alt;
    if (className) img.className = className;
    return img;
  }

  function disposeRelief() {
    reliefToken++;
    relief?.dispose();
    relief = null;
  }

  async function showLayer(next) {
    layer = next;
    $$("[data-layer]", main).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.layer === next)));
    disposeRelief();
    stage.innerHTML = "";
    const images = record.images;
    sliderWrap.hidden = !["overlay", "wipe", "relief"].includes(next);
    if (next === "overlay") {
      sliderLabel.textContent = "Overlay strength";
      slider.value = 100;
      stage.append(imageEl(images.original, "Original image"), imageEl(images.overlay, "Model findings overlaid on the image", "layer-top"));
    } else if (next === "wipe") {
      sliderLabel.textContent = "Compare position";
      slider.value = 50;
      const top = imageEl(images.overlay, "Findings overlay, left of the divider", "layer-top");
      const handle = document.createElement("div");
      handle.className = "wipe-handle";
      stage.append(imageEl(images.original, "Original image, right of the divider"), top, handle);
    } else if (next === "relief") {
      sliderLabel.textContent = "Relief depth";
      slider.value = 55;
      const holder = document.createElement("div");
      holder.style.cssText = "position:absolute;inset:0;display:grid;place-items:center";
      holder.innerHTML = '<p class="empty-stage" data-loading>Building the 3D view…</p>';
      stage.append(holder);
      const token = ++reliefToken;
      try {
        const { createRelief } = await import("../scene/relief.js");
        const instance = await createRelief(holder, {
          heightUrl: images.height,
          textureUrl: images.overlay || images.original,
          depth: 0.55,
        });
        if (token !== reliefToken) { instance.dispose(); return; }
        holder.querySelector("[data-loading]")?.remove();
        relief = instance;
        toast("Drag to rotate the scan, scroll or pinch to zoom.");
      } catch (error) {
        holder.innerHTML = `<p class="empty-stage">${error.message}</p>`;
      }
    } else {
      const src = images[next];
      const alt = { original: "Original image", uncertainty: "Uncertainty heat map", enhanced: "Contrast-enhanced view" }[next];
      stage.append(imageEl(src, alt));
    }
    applySlider();
  }

  function applySlider() {
    const value = Number(slider.value);
    const top = $(".layer-top", stage);
    if (layer === "overlay" && top) top.style.opacity = value / 100;
    if (layer === "wipe" && top) {
      top.style.clipPath = `inset(0 ${100 - value}% 0 0)`;
      const handle = $(".wipe-handle", stage);
      if (handle) handle.style.left = `${value}%`;
    }
    if (layer === "relief" && relief) relief.setDepth((value / 100) * 1.2);
  }

  slider.addEventListener("input", applySlider);
  stage.addEventListener("pointermove", (event) => {
    if (layer !== "wipe" || (event.pointerType === "mouse" && event.buttons !== 1)) return;
    const rect = stage.getBoundingClientRect();
    slider.value = Math.round(((event.clientX - rect.left) / rect.width) * 100);
    applySlider();
  });
  stage.addEventListener("pointerdown", (event) => {
    if (layer !== "wipe") return;
    const rect = stage.getBoundingClientRect();
    slider.value = Math.round(((event.clientX - rect.left) / rect.width) * 100);
    applySlider();
  });
  $$("[data-layer]", main).forEach((button) => button.addEventListener("click", () => showLayer(button.dataset.layer)));
  showLayer(layer);

  // --------------------------------------------------------------- actions
  $("#pdf-btn", main).addEventListener("click", async (event) => {
    const button = event.currentTarget;
    button.disabled = true;
    button.textContent = "Preparing PDF…";
    try {
      const blob = await app.api.reportPdf(record);
      downloadBlob(blob, `${record.case_id}-report.pdf`);
    } catch (error) {
      toast(error.message, "error");
    } finally {
      button.disabled = false;
      button.textContent = "Download PDF";
    }
  });
  $("#print-btn", main).addEventListener("click", () => window.print());
  $("#json-btn", main)?.addEventListener("click", () => {
    const data = { case_id: record.case_id, modality: record.modality, finding: record.finding, quality: record.quality, measures: record.measures, priority: record.priority, payload: record.payload };
    downloadBlob(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }), `${record.case_id}.json`);
  });
  $("#delete-btn", main).addEventListener("click", async () => {
    if (!window.confirm("Delete this report from this browser? This can't be undone.")) return;
    await app.store.remove(record.case_id);
    toast("Report deleted.");
    app.navigate(clinician ? "#/clinic" : "#/reports");
  });
  $("#signoff-form", main)?.addEventListener("submit", async (event) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const review = {
      status: "reviewed",
      reviewer: String(form.get("reviewer")).trim(),
      impression: String(form.get("impression") || "").trim(),
      recommendation: String(form.get("recommendation") || "").trim(),
      note: String(form.get("note") || "").trim(),
      reviewed_at: new Date().toISOString(),
    };
    if (!review.reviewer) { toast("Enter the reviewer's name.", "error"); return; }
    await app.store.update(record.case_id, (current) => {
      current.payload = { ...current.payload, clinician_review: review };
      current.review = review;
      return current;
    });
    toast("Report signed. The sign-off is included in new PDF downloads.");
    app.navigate(`#/case/${encodeURIComponent(record.case_id)}`);
  });

  return () => disposeRelief();
}
