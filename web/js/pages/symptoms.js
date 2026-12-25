import { $, $$, html, mount, prefersReducedMotion, toast } from "../ui.js";

const SCAN_LABEL = {
  chest: "Screen a chest X-ray", bone: "Screen a bone X-ray", skin: "Screen a skin photo",
  breast: "Screen a breast ultrasound", blood: "Screen a blood smear", retina: "Map retinal vessels",
};

function resultMarkup(result) {
  const t = result.triage;
  return html`
    <div class="triage-banner triage-${t.level}" role="alert">
      <h2>${t.label}</h2>
      <p>${t.action}</p>
    </div>
    ${result.red_flags.length ? html`
      <div class="callout danger">
        <strong>Emergency warning signs you selected</strong>
        <ul class="plain" style="margin-top:6px">${result.red_flags.map((f) => html`<li><strong>${f.symptom}.</strong> ${f.advice}</li>`)}</ul>
      </div>` : ""}
    <p class="muted small" style="margin-top:12px">${result.reasons.join(" ")}</p>
    <h3>Conditions with a similar pattern</h3>
    ${result.conditions.length ? result.conditions.map((c) => html`
      <article class="condition">
        <div class="condition-head"><h3>${c.name}</h3><span class="strength">${c.strength}</span></div>
        <div class="strength-bar" aria-hidden="true"><span style="width:${c.score}%"></span></div>
        <p>${c.about}</p>
        <dl>
          <dt>You reported</dt><dd>${c.matched.join(", ")}</dd>
          ${c.usually_also.length ? html`<dt>Often also</dt><dd>${c.usually_also.join(", ")}</dd>` : ""}
          <dt>Usual care level</dt><dd>${c.triage_label}</dd>
          <dt>What helps</dt><dd>${c.care}</dd>
          ${c.tests ? html`<dt>Tests a doctor may use</dt><dd>${c.tests}</dd>` : ""}
        </dl>
        ${c.imaging || c.tool ? html`<div class="btn-row" style="margin-top:12px">
          ${c.imaging ? html`<a class="btn btn-ghost btn-small" href="#/scan/${c.imaging}">${SCAN_LABEL[c.imaging]}</a>` : ""}
          ${c.tool ? html`<a class="btn btn-ghost btn-small" href="#/tools/${c.tool}">Check your diabetes risk</a>` : ""}
        </div>` : ""}
      </article>`) : html`<p class="muted">No close matches. If you're worried or getting worse, talk to a doctor.</p>`}
    <p class="muted small" style="margin-top:16px">${result.disclaimer}</p>`;
}

export async function render({ main, app }) {
  const clinician = app.role === "clinician";
  app.setTitle(clinician ? "Symptom triage" : "Check symptoms");
  const catalog = await app.api.symptoms();
  app.api.warm();
  const selected = new Set();
  let severity = "moderate";

  mount(main, html`
    <header class="page-head">
      <h1>${clinician ? "Symptom triage" : "Check your symptoms"}</h1>
      <p>Choose everything you're feeling. Warning signs of an emergency are checked first, then your symptoms are compared with 40 common conditions.</p>
    </header>
    <div class="symptom-layout">
      <div class="sheet">
        <form id="symptom-form">
          ${catalog.groups.map((group) => html`
            <fieldset class="symptom-group" style="border:0;margin:0;padding-inline:0">
              <legend><h3>${group.label}</h3></legend>
              <div class="chips">
                ${group.symptoms.map((s) => html`<button type="button" class="toggle-chip ${s.red_flag ? "red-flag" : ""}" data-symptom="${s.id}" aria-pressed="false">${s.label}</button>`)}
              </div>
            </fieldset>`)}
          <div class="form-grid" style="margin-top:22px">
            <label class="field"><span>Age</span><div class="unit-input"><input class="input" type="number" name="age" min="0" max="120" inputmode="numeric" placeholder="Optional"><span class="unit">years</span></div></label>
            <label class="field"><span>How long</span><div class="unit-input"><input class="input" type="number" name="duration" min="0" max="3650" inputmode="numeric" placeholder="Optional"><span class="unit">days</span></div></label>
            <div class="field span-2"><span>How bad is it?</span>
              <div class="seg" role="group" aria-label="Severity">
                ${["mild", "moderate", "severe"].map((s) => html`<button type="button" data-severity="${s}" aria-pressed="${String(s === severity)}">${s[0].toUpperCase() + s.slice(1)}</button>`)}
              </div>
            </div>
          </div>
          <div class="btn-row" style="margin-top:24px">
            <button class="btn btn-primary" type="submit" id="assess-btn" disabled>Check symptoms</button>
            <button class="btn btn-quiet" type="button" id="clear-btn">Clear</button>
            <span class="muted small" id="count" aria-live="polite">No symptoms chosen</span>
          </div>
        </form>
      </div>
      <div class="sticky-col">
        <div class="sheet" id="result" aria-live="polite">
          <h2>Your result</h2>
          <p class="muted" style="margin-top:8px">Choose at least one symptom, then select Check symptoms. In an emergency, call your local emergency number straight away.</p>
        </div>
      </div>
    </div>
  `);

  const assessBtn = $("#assess-btn", main);
  const count = $("#count", main);
  function refresh() {
    assessBtn.disabled = selected.size === 0;
    count.textContent = selected.size ? `${selected.size} symptom${selected.size > 1 ? "s" : ""} chosen` : "No symptoms chosen";
  }
  $$("[data-symptom]", main).forEach((chip) => chip.addEventListener("click", () => {
    const id = chip.dataset.symptom;
    if (selected.has(id)) selected.delete(id); else selected.add(id);
    chip.setAttribute("aria-pressed", String(selected.has(id)));
    refresh();
  }));
  $$("[data-severity]", main).forEach((button) => button.addEventListener("click", () => {
    severity = button.dataset.severity;
    $$("[data-severity]", main).forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
  }));
  $("#clear-btn", main).addEventListener("click", () => {
    selected.clear();
    $$("[data-symptom]", main).forEach((chip) => chip.setAttribute("aria-pressed", "false"));
    refresh();
  });
  $("#symptom-form", main).addEventListener("submit", async (event) => {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const number = (value) => (value === "" || value === null ? null : Number(value));
    assessBtn.disabled = true;
    try {
      const result = await app.api.assessSymptoms({
        symptoms: [...selected], severity, age: number(form.get("age")), duration_days: number(form.get("duration")),
      });
      const target = $("#result", main);
      mount(target, resultMarkup(result));
      // A result taller than the screen can't stay pinned: release it and show its start.
      const column = target.parentElement;
      column.classList.toggle("unstick", target.offsetHeight > window.innerHeight - 120);
      if (window.innerWidth < 1020 || column.classList.contains("unstick") || target.getBoundingClientRect().top < 0) {
        target.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "start" });
      }
    } catch (error) {
      toast(error.message, "error");
    } finally {
      refresh();
    }
  });
}
