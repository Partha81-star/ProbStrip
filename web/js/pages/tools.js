import { $, $$, html, levelClass, mount, toast } from "../ui.js";

function fieldMarkup(calc, field) {
  const id = `${calc.id}-${field.name}`;
  if (field.type === "boolean") {
    return html`<label class="check span-2"><input type="checkbox" name="${field.name}" id="${id}"><span>${field.label}</span></label>`;
  }
  if (field.type === "select") {
    return html`<label class="field ${field.options.length > 2 ? "span-2" : ""}"><span>${field.label}</span>
      <select class="input" name="${field.name}" id="${id}" required>
        ${field.options.map((o) => html`<option value="${o.value}">${o.label}</option>`)}
      </select></label>`;
  }
  return html`<label class="field"><span>${field.label}</span>
    <div class="unit-input">
      <input class="input" type="number" name="${field.name}" id="${id}" inputmode="decimal"
        min="${field.min}" max="${field.max}" step="${field.step || 1}" ${field.optional ? "" : "required"}>
      ${field.unit ? html`<span class="unit">${field.unit}</span>` : ""}
    </div>
    ${field.help ? html`<small>${field.help}</small>` : ""}</label>`;
}

function resultMarkup(result) {
  return html`
    <div class="calc-score">
      <span class="value">${result.score}</span><span class="unit">${result.unit}</span>
      <span class="chip chip-${levelClass(result.level)}">${result.category}</span>
    </div>
    <p style="margin-top:12px">${result.interpretation}</p>
    ${result.components?.length ? html`
      <table class="data-table" style="margin-top:14px">
        <thead><tr><th>Item</th><th class="num">Points</th></tr></thead>
        <tbody>${result.components.map((c) => html`<tr><td>${c.label}</td><td class="num">${c.points}</td></tr>`)}</tbody>
      </table>` : ""}`;
}

export async function render({ main, app, route, params }) {
  const clinician = route === "calculators";
  app.setTitle(clinician ? "Calculators" : "Health tools");
  const all = await app.api.calculators();
  app.api.warm();
  const calculators = all.filter((c) => (clinician ? c.audience === "clinician" : c.audience === "patient"));

  mount(main, html`
    <header class="page-head">
      <h1>${clinician ? "Bedside calculators" : "Health tools"}</h1>
      <p>${clinician
        ? "Published scoring rules with the points behind each result. Decision support only: weigh them against the full clinical picture and local guidance."
        : "Two quick checks you can do at home. They estimate risk; they can't tell you whether you have a condition."}</p>
    </header>
    <div class="calc-grid">
      ${calculators.map((calc) => html`
        <section class="sheet" id="calc-${calc.id}" aria-labelledby="title-${calc.id}">
          <h2 id="title-${calc.id}">${calc.title}</h2>
          <p class="muted" style="margin:6px 0 18px">${calc.summary}</p>
          <form class="form-grid" data-calc="${calc.id}" novalidate>
            ${calc.fields.map((field) => fieldMarkup(calc, field))}
            <div class="span-2"><button class="btn btn-primary" type="submit">Calculate</button></div>
          </form>
          <div class="calc-result" aria-live="polite" hidden></div>
        </section>`)}
    </div>
    ${clinician ? "" : html`<p class="muted small" style="margin-top:24px">Clinicians: NEWS2, CURB-65, qSOFA, CHA₂DS₂-VA, and eGFR are in the <a href="#/calculators">clinician calculators</a>.</p>`}
  `);

  $$("form[data-calc]", main).forEach((form) => {
    const calc = calculators.find((c) => c.id === form.dataset.calc);
    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const inputs = {};
      for (const field of calc.fields) {
        const element = form.elements[field.name];
        if (field.type === "boolean") inputs[field.name] = element.checked;
        else if (field.type === "number") {
          if (element.value === "" && !field.optional) {
            toast(`Enter a value for ${field.label.toLowerCase()}.`, "error");
            element.focus();
            return;
          }
          inputs[field.name] = element.value === "" ? null : Number(element.value);
        } else inputs[field.name] = element.value;
      }
      const output = $(".calc-result", form.parentElement);
      try {
        const result = await app.api.calculate(calc.id, inputs);
        output.hidden = false;
        mount(output, resultMarkup(result));
      } catch (error) {
        toast(error.message, "error");
      }
    });
  });

  if (params[0]) $(`#calc-${CSS.escape(params[0])}`, main)?.scrollIntoView({ behavior: "smooth", block: "start" });
}
