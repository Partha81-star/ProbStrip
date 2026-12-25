import { modalityArt } from "../art.js";
import { $, $$, html, mount, raw, toast } from "../ui.js";

const SAMPLES = {
  retina: { label: "Use a sample retinal photo", note: "Sample fundus photograph" },
  skin: { label: "Use a synthetic skin photo", note: "Synthetic demo image" },
  blood: { label: "Use a synthetic blood smear", note: "Synthetic demo image" },
  breast: { label: "Use a synthetic ultrasound", note: "Synthetic demo image" },
};

const STAGES = ["Checking image quality", "Running the screening model", "Writing your report"];

function noise(ctx, w, h, amount) {
  const image = ctx.getImageData(0, 0, w, h);
  for (let i = 0; i < image.data.length; i += 4) {
    const n = (Math.random() - 0.5) * amount;
    image.data[i] += n; image.data[i + 1] += n; image.data[i + 2] += n;
  }
  ctx.putImageData(image, 0, 0);
}

// Synthetic images let people try a workflow without a real medical image.
function syntheticSample(kind) {
  const canvas = document.createElement("canvas");
  canvas.width = 480; canvas.height = 360;
  const ctx = canvas.getContext("2d");
  if (kind === "skin") {
    ctx.fillStyle = "#c99f84"; ctx.fillRect(0, 0, 480, 360);
    noise(ctx, 480, 360, 18);
    ctx.fillStyle = "#4a2c20";
    ctx.beginPath(); ctx.ellipse(240, 180, 70, 50, 0.35, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#2a160e";
    ctx.beginPath(); ctx.arc(262, 166, 26, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#7a3a2c";
    ctx.beginPath(); ctx.arc(206, 200, 22, 0, Math.PI * 2); ctx.fill();
  } else if (kind === "blood") {
    ctx.fillStyle = "#f1d6dc"; ctx.fillRect(0, 0, 480, 360);
    for (let i = 0; i < 70; i++) {
      const x = 20 + Math.random() * 440; const y = 20 + Math.random() * 320;
      ctx.fillStyle = "#cf7f8d"; ctx.beginPath(); ctx.arc(x, y, 17, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#e7aab5"; ctx.beginPath(); ctx.arc(x, y, 7, 0, Math.PI * 2); ctx.fill();
    }
    ctx.fillStyle = "#d4c0e6"; ctx.beginPath(); ctx.arc(250, 170, 26, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#5a2d91"; ctx.beginPath(); ctx.arc(244, 166, 15, 0, Math.PI * 2); ctx.arc(258, 176, 11, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#7e57c2";
    for (let i = 0; i < 8; i++) { ctx.beginPath(); ctx.arc(30 + Math.random() * 420, 30 + Math.random() * 300, 3, 0, Math.PI * 2); ctx.fill(); }
  } else {
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, 480, 360);
    ctx.save();
    ctx.beginPath(); ctx.moveTo(240, 10); ctx.lineTo(470, 330); ctx.arc(240, 10, 400, 0.95, Math.PI - 0.95); ctx.closePath(); ctx.clip();
    ctx.fillStyle = "#7d7d7d"; ctx.fillRect(0, 0, 480, 360);
    noise(ctx, 480, 360, 120);
    ctx.fillStyle = "#151515"; ctx.beginPath(); ctx.ellipse(250, 210, 52, 32, 0.05, 0, Math.PI * 2); ctx.fill();
    ctx.restore();
  }
  return new Promise((resolve) => canvas.toBlob((blob) => resolve(new File([blob], `synthetic-${kind}.png`, { type: "image/png" })), "image/png"));
}

async function sampleFile(kind) {
  if (kind === "retina") {
    const response = await fetch("samples/retina-sample.png");
    return new File([await response.blob()], "retina-sample.png", { type: "image/png" });
  }
  return syntheticSample(kind);
}

export async function render({ main, params, app }) {
  const clinician = app.role === "clinician";
  app.setTitle(clinician ? "New scan" : "Scan an image");
  const [modalities, engine] = await Promise.all([app.api.modalities(), app.api.engine()]);
  const byId = Object.fromEntries(modalities.map((m) => [m.id, m]));
  const onDevice = engine === "browser";
  const state = {
    modality: byId[params[0]] ? params[0] : null,
    file: null,
    previewUrl: null,
    sampleNote: null,
    busy: false,
    controller: null,
    prepared: new Set(),
  };

  mount(main, html`
    <header class="page-head">
      <h1>${clinician ? "Start a new scan" : "Scan an image"}</h1>
      <p>${clinician
        ? "Choose the workflow, add a de-identified export, and the result opens with its uncertainty map and sign-off form."
        : "Three steps. Your image is analysed and the report is saved only in this browser."}</p>
    </header>
    <div class="flow">
      <div>
        <section class="step" aria-labelledby="step1">
          <h2 class="step-title" id="step1"><span class="step-num">1</span>Choose the image type</h2>
          <div class="tiles compact" role="group" aria-label="Image type">
            ${modalities.map((m) => html`
              <button type="button" class="tile" data-modality="${m.id}" aria-pressed="${String(state.modality === m.id)}" ${m.available ? "" : "disabled"}>
                <div class="tile-art">${raw(modalityArt(m.id))}</div>
                <h3>${m.title}</h3>
              </button>`)}
          </div>
          <div id="modality-info" aria-live="polite"></div>
        </section>
        <section class="step" aria-labelledby="step2">
          <h2 class="step-title" id="step2"><span class="step-num">2</span>Add the image</h2>
          <label class="dropzone" id="dropzone">
            <input type="file" id="file-input" accept="image/png,image/jpeg,image/tiff" class="visually-hidden">
            <strong>Drop an image here, or choose a file</strong>
            <p>PNG, JPEG, or TIFF up to 20 MB. Remove names and IDs from the image first.</p>
          </label>
          <div class="btn-row" style="margin-top:12px">
            <label class="btn btn-ghost btn-small">
              <input type="file" id="camera-input" accept="image/*" capture="environment" class="visually-hidden">
              Take a photo
            </label>
            <button type="button" class="btn btn-quiet" id="sample-btn" hidden></button>
          </div>
          <div id="guidance"></div>
        </section>
      </div>
      <div>
        <div class="viewer" id="viewer">
          <div class="viewer-stage" id="stage">
            <p class="empty-stage">Your image preview appears here so you can check it's the right way up and in focus.</p>
          </div>
          <div class="viewer-hud"><span id="hud-left">No image</span><span id="hud-right"></span></div>
        </div>
        <section class="step" aria-labelledby="step3" style="margin-top:22px">
          <h2 class="step-title" id="step3"><span class="step-num">3</span>Check and analyse</h2>
          <label class="check">
            <input type="checkbox" id="consent">
            <span>${clinician
              ? "This image is de-identified, and I will review the output before it informs care."
              : "I understand this is a screening aid, not a diagnosis, and that urgent symptoms need medical care."}</span>
          </label>
          <details class="advanced" ${clinician ? "open" : ""}>
            <summary>Model settings</summary>
            <div id="settings"></div>
          </details>
          <div class="btn-row" style="margin-top:18px">
            <button type="button" class="btn btn-primary" id="analyze-btn" disabled>Analyse image</button>
            <button type="button" class="btn btn-ghost" id="cancel-btn" hidden>Cancel</button>
          </div>
          <ol class="progress-steps" id="progress" hidden>${STAGES.map((s) => html`<li>${s}</li>`)}</ol>
          <p class="engine-status" id="engine-status" role="status" aria-live="polite" ${onDevice ? "" : "hidden"}>
            Analysis runs on this device. Your image isn't uploaded.
          </p>
        </section>
      </div>
    </div>
  `);

  const analyzeBtn = $("#analyze-btn", main);
  const consent = $("#consent", main);

  function settingsMarkup(modality) {
    const range = (name, label, min, max, step, value, digits = 2) => html`
      <label class="range-field">
        <span>${label}</span><output id="${name}-out">${Number(value).toFixed(digits)}</output>
        <input type="range" name="${name}" min="${min}" max="${max}" step="${step}" value="${value}" data-digits="${digits}">
      </label>`;
    if (modality === "retina") {
      return html`<div class="form-grid">
        ${range("mc_samples", "Repeated model passes", 5, 20, 5, 10, 0)}
        ${range("decision_threshold", "Vessel threshold", 0.2, 0.9, 0.01, 0.5)}
        <div class="span-2">${range("uncertainty_threshold", "Uncertainty flag threshold", 0.001, 0.1, 0.001, 0.02, 3)}</div>
      </div>`;
    }
    return html`<div class="form-grid">
      ${range("clip_limit", "Contrast enhancement", 1, 5, 0.5, 2.5, 1)}
      ${range("edge_sensitivity", "Edge sensitivity", 0.5, 2, 0.1, 1, 1)}
      <label class="check span-2"><input type="checkbox" name="invert"><span>Invert black and white (for exports with reversed display)</span></label>
    </div>`;
  }

  function updateReady() {
    analyzeBtn.disabled = state.busy || !state.modality || !state.file || !consent.checked;
    prepare();
  }

  function setStatus(text) {
    const status = $("#engine-status", main);
    if (status) status.textContent = text;
  }

  // On-device analysis downloads the engine and the workflow's model once. Start
  // as soon as the workflow is chosen, while the person finds their image.
  function prepare() {
    const id = state.modality;
    if (!onDevice || !id || state.prepared.has(id)) return;
    state.prepared.add(id);
    // Download progress shows even mid-analysis: the analysis waits on the same download.
    app.api.prepare(id, setStatus)
      .then(() => { if (!state.busy) setStatus("Ready. Analysis runs on this device. Your image isn't uploaded."); })
      .catch((error) => {
        state.prepared.delete(id);
        if (!state.busy) setStatus(error.message);
      });
  }

  function selectModality(id) {
    state.modality = id;
    const m = byId[id];
    $$("[data-modality]", main).forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.modality === id)));
    mount($("#modality-info", main), html`
      <div style="margin-top:14px">
        <span class="engine engine-${m.engine}">${m.engine_label}</span>
        <p style="margin-top:8px">${m.summary}</p>
        <p class="muted small" style="margin-top:6px">It can't: ${m.limits[0].charAt(0).toLowerCase() + m.limits[0].slice(1)}.</p>
      </div>`);
    mount($("#guidance", main), html`<p class="guidance-note">${m.guidance}</p>`);
    mount($("#settings", main), settingsMarkup(id));
    $$("#settings input[type=range]", main).forEach((input) => {
      input.addEventListener("input", () => {
        $(`#${input.name}-out`, main).textContent = Number(input.value).toFixed(Number(input.dataset.digits));
      });
    });
    const sample = SAMPLES[id];
    const sampleBtn = $("#sample-btn", main);
    sampleBtn.hidden = !sample;
    if (sample) sampleBtn.textContent = sample.label;
    $("#hud-right", main).textContent = m.title;
    if (location.hash !== `#/scan/${id}`) history.replaceState(null, "", `#/scan/${id}`);
    updateReady();
  }

  function setFile(file, note = null) {
    if (!file) return;
    if (!file.type.startsWith("image/") && !/\.(tiff?|png|jpe?g)$/i.test(file.name)) {
      toast("That file isn't an image. Choose a PNG, JPEG, or TIFF.", "error");
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      toast("That image is larger than 20 MB. Export a smaller copy.", "error");
      return;
    }
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.file = file;
    state.sampleNote = note;
    state.previewUrl = URL.createObjectURL(file);
    const stage = $("#stage", main);
    stage.innerHTML = "";
    const img = new Image();
    img.alt = "Preview of the selected image";
    img.onload = () => {
      $("#hud-left", main).textContent = `${note || file.name}, ${img.naturalWidth} × ${img.naturalHeight} px`;
    };
    img.onerror = () => {
      stage.innerHTML = '<p class="empty-stage">This browser can\'t preview the file (TIFF previews need Safari), but it can still be analysed.</p>';
      $("#hud-left", main).textContent = file.name;
    };
    img.src = state.previewUrl;
    stage.append(img);
    updateReady();
  }

  $$("[data-modality]", main).forEach((button) => button.addEventListener("click", () => selectModality(button.dataset.modality)));
  $("#file-input", main).addEventListener("change", (e) => setFile(e.target.files[0]));
  $("#camera-input", main).addEventListener("change", (e) => setFile(e.target.files[0], "Camera photo"));
  consent.addEventListener("change", updateReady);
  $("#sample-btn", main).addEventListener("click", async () => {
    try {
      setFile(await sampleFile(state.modality), SAMPLES[state.modality].note);
    } catch {
      toast("The sample image couldn't be loaded.", "error");
    }
  });

  const dropzone = $("#dropzone", main);
  ["dragenter", "dragover"].forEach((type) => dropzone.addEventListener(type, (e) => { e.preventDefault(); dropzone.classList.add("dragging"); }));
  ["dragleave", "drop"].forEach((type) => dropzone.addEventListener(type, () => dropzone.classList.remove("dragging")));
  dropzone.addEventListener("drop", (e) => { e.preventDefault(); setFile(e.dataTransfer.files[0]); });

  function settingsValues() {
    const values = {};
    $$("#settings input", main).forEach((input) => {
      values[input.name] = input.type === "checkbox" ? input.checked : input.value;
    });
    return values;
  }

  function showProgress(active) {
    const list = $("#progress", main);
    list.hidden = active < 0;
    $$("li", list).forEach((li, index) => {
      li.classList.toggle("active", index === active);
      li.classList.toggle("done", index < active);
    });
  }

  $("#cancel-btn", main).addEventListener("click", () => state.controller?.abort());

  analyzeBtn.addEventListener("click", async () => {
    state.busy = true;
    app.setBusy(true);
    updateReady();
    state.controller = new AbortController();
    $("#cancel-btn", main).hidden = false;
    $("#viewer", main).classList.add("scanning");
    showProgress(0);
    // The server can't report progress, so its steps advance on a timer;
    // the on-device engine says what it's doing.
    const timers = onDevice ? [] : [setTimeout(() => showProgress(1), 900), setTimeout(() => showProgress(2), 4200)];
    const onStatus = (text) => {
      setStatus(text);
      if (/^(Running|Scoring|Looking)/.test(text)) showProgress(1);
      else if (/^Writing/.test(text)) showProgress(2);
    };
    try {
      const result = await app.api.analyze(state.file, state.modality, settingsValues(), state.controller.signal, onStatus);
      showProgress(3);
      const record = { ...result, source_note: state.sampleNote, review: null };
      await app.store.save(record);
      toast("Report created and saved in this browser.");
      app.navigate(`#/case/${encodeURIComponent(result.case_id)}`);
    } catch (error) {
      if (error.name === "AbortError") toast("Analysis cancelled.");
      else toast(error.message, "error", 7000);
      showProgress(-1);
      if (onDevice) setStatus("Analysis runs on this device. Your image isn't uploaded.");
    } finally {
      timers.forEach(clearTimeout);
      state.busy = false;
      app.setBusy(false);
      $("#cancel-btn", main)?.setAttribute("hidden", "");
      $("#viewer", main)?.classList.remove("scanning");
      if (analyzeBtn.isConnected) updateReady();
    }
  });

  if (state.modality) selectModality(state.modality);
  else if (onDevice) app.api.warm(); // the engine itself is the same for every workflow
  return () => {
    state.controller?.abort();
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  };
}
