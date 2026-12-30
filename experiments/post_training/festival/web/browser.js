// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

import { icon } from "./icons.js";

const $ = (id) => document.getElementById(id);
const number = (n) => n.toLocaleString("en-US");
const safe = (value) =>
  String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const pretty = (s) =>
  (s.charAt(0).toUpperCase() + s.slice(1).replaceAll("_", " ")).replace(/\b(crm|sku|id|usd)\b/gi, (x) =>
    x.toUpperCase(),
  );
const splitNames = {
  train: "Train",
  application: "Unseen app",
  family: "Unseen family",
  both: "Both unseen",
  transfer: "Transfer",
};
let rules = {
  combined: "Combined groups",
  larger: "Larger group",
  gap: "Group difference",
  delta: "Attendance change",
  regional: "Regional",
  paired: "Paired groups",
  cascade: "Capacity cascade",
};
const stopNames = { stop: "Normal stop", max_turns: "Turn limit", budget_reached: "Token limit" };
const groups = {
  application: "Unseen application",
  "family/paired": "Paired groups",
  "family/cascade": "Capacity cascade",
  "both/paired": "Unseen app + paired groups",
  "both/cascade": "Unseen app + cascade",
  "transfer/library": "Library",
  "transfer/board": "Project board",
  "transfer/playlist": "Playlist",
};
let environments = {
  Attendance: ["tickets", "staff", "hotel", "classes"],
  Services: [
    "audio",
    "kitchen",
    "transit",
    "press",
    "venue",
    "wardrobe",
    "water",
    "security",
    "lockers",
    "merch",
    "parking",
    "media",
  ],
  Transfer: ["library", "board", "playlist"],
};
let coverage, selectedCase, cases, records;
let appNames = Object.values(environments).flat().sort();
const title = (row) =>
  coverage
    ? safe(row.action) + " · " + safe(row.subject)
    : row.rule
      ? pretty(row.action)
      : pretty(row.apps[0]) + " " + row.action;
const badge = (split) => `<span class="badge ${split}">${splitNames[split]}</span>`;
const tile = (app) => `<span class="tile ${app}">${icon(app)}</span>`;
const workflowsPerPage = 30;
let catalog,
  scores,
  filtered,
  current,
  page = 0,
  searchVersion = 0,
  group = "",
  needle = "",
  matches = null;
let active,
  task,
  actions = [],
  outputs = [],
  grade = null,
  busy = false,
  loadVersion = 0;
const byId = new Map();
const filters = ["app", "rule", "split", "result"];
let noticeTimer;

function notice(text) {
  $("notice").textContent = text;
  $("notice").hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => ($("notice").hidden = true), 3600);
}

async function get(url, data) {
  const response = await fetch(
    url,
    data
      ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) }
      : {},
  );
  if (!response.ok) throw new Error("Request failed (" + response.status + "). Check the local server.");
  return response.json();
}

function clearFilters() {
  filters.forEach((id) => ($(id).value = ""));
  group = needle = $("query").value = "";
  matches = null;
  searchVersion++;
}

function filterRows() {
  const app = $("app").value,
    rule = $("rule").value,
    split = $("split").value,
    result = $("result").value;
  filtered = catalog.filter((row) => {
    if (
      (matches && !matches.has(row.id)) ||
      (group && group !== row.group) ||
      (app && !row.apps.includes(app)) ||
      (rule && rule !== row.rule) ||
      (split && split !== row.split)
    )
      return false;
    if (!result) return true;
    if (coverage) return row.ordered === (result === "ordered");
    if (result === "panel") return row.group;
    const pair = scores[row.id];
    if (!pair) return false;
    if (result === "limit") return pair[1].stop === "max_turns";
    const status = pair[0].pass ? (pair[1].pass ? "passed" : "lost") : pair[1].pass ? "gained" : "failed";
    return result === status;
  });
  $("count").textContent = number(filtered.length);
  $("scope").hidden = !(needle || group || app || split || rule || result);
  $("scope").innerHTML =
    `<span>${group ? groups[group] : number(filtered.length) + " of " + number(catalog.length)}</span>
    <button id="clear" class="link">Clear filters</button>`;
  $("clear").onclick = () => {
    clearFilters();
    apply();
  };
}

function renderList() {
  const start = page * workflowsPerPage;
  const subset = filtered.slice(start, start + workflowsPerPage);
  $("list").innerHTML =
    subset
      .map(
        (row) => `
    <a class="item ${row === current ? "chosen" : ""}" href="#workflows/${row.id}" ${row === current ? 'aria-current="true"' : ""}>
      ${tile(row.apps[0])}<div><b>${title(row)}</b><small>${coverage ? pretty(row.rule) : row.apps.map(pretty).join(" · ")}</small></div>
      ${row.group ? '<span class="panel-dot" title="Evaluation panel"></span>' : ""}
    </a>`,
      )
      .join("") || '<p class="empty">No workflows match these filters.</p>';
  $("back").disabled = page === 0;
  $("next").disabled = start + workflowsPerPage >= filtered.length;
  $("surprise").disabled = !filtered.length;
  $("range").textContent = subset.length
    ? `${number(start + 1)}–${number(start + subset.length)} of ${number(filtered.length)}`
    : "0 results";
  $("list").scrollTop = 0;
  const selected = $("list").querySelector(".chosen");
  if (selected && selected.offsetTop + selected.offsetHeight > $("list").clientHeight)
    $("list").scrollTop = selected.offsetTop - $("list").clientHeight / 2;
}

function apply() {
  filterRows();
  const row = filtered.includes(current) ? current : filtered[0];
  if (row && row === current && task && $("app").value && active !== $("app").value) {
    active = $("app").value;
    renderSandbox();
  }
  if (row && row !== current) {
    location.hash = "workflows/" + row.id;
    return;
  }
  page = Math.max(0, Math.floor(filtered.indexOf(row) / workflowsPerPage));
  renderList();
  $("detail").hidden = !row;
}

let debounce;
$("query").oninput = () => {
  const version = ++searchVersion;
  const text = $("query").value.trim();
  clearTimeout(debounce);
  debounce = setTimeout(async () => {
    if (version !== searchVersion) return;
    try {
      const ids = text ? new Set(await get("api/search?q=" + encodeURIComponent(text))) : null;
      if (version !== searchVersion) return;
      needle = text;
      matches = ids;
      apply();
    } catch (e) {
      notice(e.message);
    }
  }, 180);
};
filters.forEach((id) => ($(id).onchange = apply));
$("back").onclick = () => {
  page--;
  renderList();
};
$("next").onclick = () => {
  page++;
  renderList();
};
$("surprise").onclick = () => {
  location.hash = "workflows/" + filtered[Math.floor(Math.random() * filtered.length)].id;
};

function browse(app = "", cohort = "", outcome = "") {
  clearFilters();
  $("app").value = app;
  $("result").value = outcome;
  group = cohort;
  filterRows();
  location.hash = "workflows/" + filtered[0].id;
}

function renderEnvironments() {
  $("environments").innerHTML = `<h1>Environments</h1>
    <p>Browse ${appNames.length} applications by the work they perform. Counts include requested changes and exclude distractor tools.</p>
    ${Object.entries(environments)
      .map(
        ([category, apps]) => `
      <h2>${category}</h2><div class="cards">${apps
        .map((app) => {
          const tasks = catalog.filter((row) => row.apps.includes(app));
          const training = tasks.filter((row) => row.split === "train").length;
          return `<button class="card" data-app="${app}"><div class="row">${tile(app)}${icon("arrow")}</div>
          <h3>${pretty(app)}</h3><b>${number(tasks.length)} workflows</b>
          <small>${training ? number(training) + " train · " + number(tasks.length - training) + " held out" : "Held out entirely"}</small></button>`;
        })
        .join("")}</div>`,
      )
      .join("")}`;
  $("environments")
    .querySelectorAll("button")
    .forEach((el) => (el.onclick = () => browse(el.dataset.app)));
}

function renderEvaluation() {
  const rows = catalog.filter((row) => row.group);
  const pairs = rows.map((row) => scores[row.id]).filter(Boolean);
  const count = (i, cases) => cases.filter((p) => p[i].pass).length;
  const total = (i) => count(i, pairs);
  const percent = (n) => ((100 * n) / rows.length).toFixed(2) + "%";
  const card = (label, value, detail) =>
    `<div class="metric"><small>${label}</small><strong>${value}</strong>${detail}</div>`;
  const wins = pairs.filter((p) => !p[0].pass && p[1].pass).length;
  const losses = pairs.filter((p) => p[0].pass && !p[1].pass).length;
  $("evaluation").innerHTML =
    `<div class="row"><h1>Evaluation</h1><button id="panel">Browse panel ${icon("arrow")}</button></div>
    <p>Snowball · Matched baseline and four-update RL checkpoint on the same held-out workflows.</p>
    ${
      pairs.length
        ? `<div class="metrics">
      ${card("Baseline", percent(total(0)), total(0) + " of " + rows.length + " passed")}
      ${card("After RL", percent(total(1)), total(1) + " of " + rows.length + " passed")}
      ${card("Paired change", wins + " gained", losses + " regressions")}
      ${card("Turn limit", [0, 1].map((i) => pairs.filter((p) => p[i].stop === "max_turns").length).join(" → "), "Baseline → after RL")}
    </div>`
        : "<p>Scores unavailable. Place matched.json and candidate.json beside the archive and restart.</p>"
    }
    <section class="panel"><h2>Transfer groups</h2><div class="scroll"><table>
    <thead><tr><th>Condition</th><th>Cases</th><th>Baseline passes</th><th>RL passes</th><th>Gains</th><th>Regressions</th></tr></thead>
    <tbody>${Object.entries(groups)
      .map(([key, label]) => {
        const cases = rows.filter((r) => r.group === key),
          matches = cases.map((row) => scores[row.id]);
        const cells = pairs.length
          ? [
              count(0, matches),
              count(1, matches),
              matches.filter((p) => !p[0].pass && p[1].pass).length,
              matches.filter((p) => p[0].pass && !p[1].pass).length,
            ]
          : ["–", "–", "–", "–"];
        return `<tr><td><button class="link" data-group="${key}">${label} ${icon("arrow")}</button></td>
        <td>${cases.length}</td>${cells.map((n) => "<td>" + n + "</td>").join("")}</tr>`;
      })
      .join("")}</tbody></table></div></section>`;
  $("panel").onclick = () => browse("", "", "panel");
  $("evaluation")
    .querySelectorAll("[data-group]")
    .forEach((el) => (el.onclick = () => browse("", el.dataset.group)));
}
function display(value) {
  if (value === null || value === undefined) return "—";
  if (Array.isArray(value)) return value.length ? value.map(safe).join(" → ") : "—";
  return safe(value);
}

function configureOffice() {
  document.title = "Office · Workflow browser";
  document.body.classList.add("office");
  document.querySelector(".brand").lastChild.textContent = "Office";
  document.querySelector(".version span:last-child").textContent = "v1";
  document.querySelector('nav [href="#evaluation"]').lastChild.textContent = "Coverage";
  $("query").placeholder = "Search names, companies or requests";
  $("result").options[0].textContent = "All sequences";
  $("result").setAttribute("aria-label", "Filter by dependency between edits");
  $("rule").options[0].textContent = "All workflow families";
  $("rule").setAttribute("aria-label", "Filter by workflow family");
  delete splitNames.transfer;
  environments = Object.fromEntries(Object.entries(coverage.suites).map(([s, apps]) => [pretty(s), apps]));
  appNames = Object.values(environments).flat().sort();
  rules = Object.fromEntries(
    Object.keys(coverage.families)
      .sort()
      .map((f) => [f, pretty(f)]),
  );
}

function renderCoverage() {
  $("evaluation").innerHTML = `<h1>Coverage</h1>
 <p>GLM wrote each request and interpreted it in a separate pass. A matching interpretation can still miss ambiguity.</p>
 <div class="metrics">${Object.entries(splitNames)
   .map(
     ([s, label]) =>
       `<button class="metric" data-split="${s}"><small>${label}</small><strong>${number(catalog.filter((r) => r.split === s).length)}</strong>Browse workflows ${icon("arrow")}</button>`,
   )
   .join("")}</div>
 <section class="panel"><h2>Workflow families</h2>
 <div class="scroll"><table><thead><tr><th>Family</th>${Object.values(splitNames)
   .map((name) => "<th>" + name + "</th>")
   .join("")}<th>Total</th></tr></thead>
 <tbody>${Object.keys(rules)
   .map((f) => {
     const rows = catalog.filter((r) => r.rule === f);
     return `<tr><td><button class="link" data-family="${f}">${pretty(f)} ${icon("arrow")}</button></td>${Object.keys(
       splitNames,
     )
       .map((s) => "<td>" + number(rows.filter((r) => r.split === s).length) + "</td>")
       .join("")}<td>${number(rows.length)}</td></tr>`;
   })
   .join("")}</tbody></table></div></section>
 <h2>Order of operations</h2><p><button class="link" id="ordered">${number(coverage.ordered)} workflows ${icon("arrow")}</button> require a previous edit to unlock a later one. Other workflows combine independent edits on linked records.</p> <h2>CPU validation</h2><p>${number(coverage.rollouts)} rollouts. Every reference passed. Leaving the records unchanged, stopping early, making a different edit, editing a namesake, editing another contact at the same organization and changing an extra record all failed. Model performance is unmeasured.</p>`;
  for (const button of $("evaluation").querySelectorAll("button")) {
    button.onclick = () => {
      clearFilters();
      if (button.id === "ordered") $("result").value = "ordered";
      $("rule").value = button.dataset.family || "";
      $("split").value = button.dataset.split || "";
      filterRows();
      location.hash = "workflows/" + filtered[0].id;
    };
  }
}

function officeIndex() {
  cases = new Map();
  records = new Map();
  for (const [i, call] of task.reads.entries()) {
    if (call.name === "open_case") cases.set(call.arguments.case_id, task.records[i]);
    if (call.name === "read_record") records.set(call.arguments.record_id, task.records[i]);
  }
  selectedCase = cases.keys().next().value;
}

function casePicker() {
  return `<p class="case-tip">Choose a case by matching both the name and the organization or event.</p><div class="case-picker" aria-label="Linked cases">${Array.from(cases, ([id, c]) => `<button data-case="${safe(id)}" aria-pressed="${selectedCase === id}"><b>${safe(c.contact)}</b><span>${safe(c.subject)}</span><small>${safe(c.date)} · ${safe(id)}</small></button>`).join("")}</div>`;
}

function currentRecord(id) {
  let r = records.get(id);
  actions.forEach((a, i) => {
    if (a.arguments.record_id === id && !outputs[i].error) r = outputs[i];
  });
  return r;
}

function officeTable() {
  const c = cases.get(selectedCase),
    id = c.links[active],
    initial = records.get(id),
    record = currentRecord(id);
  return `<div class="metadata"><b>${safe(c.contact)} · ${safe(c.subject)}</b> ${safe(id)}</div><div class="scroll"><table><tbody>${Object.entries(
    record,
  )
    .map(([k, v]) => "<tr><td>" + pretty(k) + "</td>" + cell(v, initial[k]) + "</tr>")
    .join("")}</tbody></table></div>`;
}

function staffList() {
  const c = cases.get(selectedCase);
  return `<div class="team"><h3>${icon("directory")}Team directory</h3>${Object.entries(c.directory)
    .map(([role, person]) => `<div class="row"><span>${pretty(role)}</span><b>${safe(person)}</b></div>`)
    .join("")}</div>`;
}

function officeField(k, p) {
  const c = cases.get(selectedCase);
  if (k === "record_id")
    return `<label>Record ID<input name="record_id" readonly value="${safe(c.links[active])}"></label>`;
  const values = Object.entries(c.links).flatMap(([app, id]) =>
    Object.entries(currentRecord(id))
      .filter(([, v]) => typeof v === "string" && v.length)
      .map(([key, v]) => [pretty(app) + " · " + pretty(key), v]),
  );
  const opts = [...Object.entries(c.directory).map(([k, v]) => [pretty(k), v]), ...values];
  return (
    control(k, p).replace("<input", '<input list="options-' + k + '"') +
    `<datalist id="options-${k}">${opts.map(([label, v]) => `<option value="${safe(v)}">${safe(label)}</option>`).join("")}</datalist>`
  );
}

function recordsTable() {
  if (coverage) return officeTable();
  const read = "inspect_" + active;
  const records = new Map(),
    original = new Map();
  function add(action, result) {
    const app = appFor(action.name);
    if (app === active && !result.error) records.set(action.arguments.group || active, result);
  }
  task.reads.forEach((r, i) => {
    if (r.name === read) add(r, task.records[i]);
  });
  records.forEach((v, k) => original.set(k, v));
  actions.forEach((a, i) => add(a, outputs[i]));
  const field = { library: "books", board: "cards", playlist: "tracks" }[active];
  const one = records.get(active);
  let extra = "",
    headers,
    rows;
  if (field) {
    const base = original.get(active)[field];
    const meta = Object.keys(one).find((k) => k !== field && k !== "kind");
    extra = `<div class="metadata"><b>${pretty(meta)}</b> ${display(one[meta])}</div>`;
    const items = one[field],
      names = one.order || Object.keys(items);
    const props = Object.keys(Object.values(base)[0]);
    headers = [pretty(field), ...props.map(pretty)];
    rows = names.map((k) => [k, ...props.map((f) => cell(items[k][f], base[k]?.[f]))]);
  } else {
    const keys = [...records.keys()];
    headers = ["Field", ...(keys.length === 1 ? ["Value"] : keys)];
    rows = Object.keys(records.get(keys[0])).map((k) => [
      pretty(k),
      ...keys.map((group) => cell(records.get(group)[k], original.get(group)[k])),
    ]);
  }
  return (
    extra +
    `<div class="scroll"><table><thead><tr>${headers.map((h) => "<th>" + h + "</th>").join("")}</tr></thead>
    <tbody>${rows.map(([name, ...values]) => "<tr><td>" + safe(name) + "</td>" + values.join("") + "</tr>").join("")}</tbody></table></div>`
  );
}

function cell(value, before) {
  const change = JSON.stringify(value) !== JSON.stringify(before);
  return `<td${change ? ' class="changed"' : ""}>${change ? "<del>" + display(before) + "</del> " : ""}${display(value)}</td>`;
}

function appFor(name) {
  if (coverage) return task.tools.find((t) => t.name === name)?.app;
  let app;
  for (const tool of task.tools) {
    if (tool.name.startsWith("inspect_")) app = tool.name.slice(8);
    if (tool.name === name) return app;
  }
}

function control(name, schema) {
  const field = safe(name);
  const choices = schema.enum || (schema.type === "boolean" ? ["true", "false"] : null);
  const input = choices
    ? `<select name="${field}">${choices.map((v) => "<option>" + safe(v) + "</option>").join("")}</select>`
    : `<input required name="${field}" autocomplete="off" ${
        schema.type === "integer"
          ? `type="number" step="1" min="${schema.minimum ?? 0}" max="${schema.maximum ?? 1000000}"`
          : 'maxlength="100"'
      }>`;
  return `<label>${pretty(field)}${input}</label>`;
}

function renderFields() {
  const tool = task.tools.find((t) => t.name === $("tool").value);
  $("arguments").innerHTML = Object.entries(tool.parameters.properties)
    .map(([k, p]) => (coverage ? officeField(k, p) : control(k, p)))
    .join("");
}

function renderSandbox() {
  const apps = coverage
    ? Object.keys(cases.get(selectedCase).links)
    : [...new Set(task.reads.map((read) => read.name.slice(8)))];
  const tools = task.tools.filter((tool) => appFor(tool.name) === active);
  const selected = $("tool")?.value;
  $("sandbox").innerHTML = `
    <div class="row controls"><h2>Environment</h2>
      <div class="group"><button class="quiet" id="undo" ${!actions.length ? "disabled" : ""}>${icon("undo")}Undo</button>
      <button id="reset">${icon("reset")}Reset</button><button class="primary" id="check">${icon("check")}Check result</button></div>
    </div>
    ${coverage ? casePicker() : ""}<div class="tabs">${apps.map((a) => `<button data-env="${a}" aria-pressed="${active === a}">${icon(a)}${pretty(a)}</button>`).join("")}</div>
    ${grade === null ? "" : `<div role="status" class="grade ${grade ? "passed" : "failed"}">${grade ? "Passed. The final records match." : "Not passed. The records do not match the requested changes."}</div>`}
    <div class="workspace">
      <section class="panel records">
        <div class="row"><h3>${icon("data")}${pretty(active)} records</h3><span class="live"><span class="dot"></span>Live</span></div>
        ${recordsTable()}
      </section>
      <section class="panel tool-panel">
        <div class="row"><h3>${icon("run")}Run a tool</h3><span class="sub">${actions.length} / ${task.limit} calls</span></div>
        <form id="action">
          <label>Tool<select id="tool">${tools.map((t) => `<option value="${t.name}">${t.name}</option>`).join("")}</select></label>
          <div id="arguments"></div>
          <button class="run" ${actions.length >= task.limit ? "disabled" : ""}>${icon("run")}Run tool</button>
        </form>
        ${actions.length >= task.limit ? '<p class="hint">Call limit reached. Undo a call, reset or check the result.</p>' : ""}
        ${coverage ? staffList() : ""}<div class="history"><h3>${icon("activity")}Activity</h3>
          ${
            actions.length
              ? actions
                  .map(
                    (a, i) => `<details ${outputs[i].error && i === actions.length - 1 ? "open" : ""}>
            <summary>${i + 1}. ${a.name} <span class="${outputs[i].error ? "rejected" : "ok"}">${outputs[i].error ? "Rejected" : "OK"}</span></summary>
            <pre>${safe(JSON.stringify({ arguments: a.arguments, response: outputs[i] }, null, 2))}</pre></details>`,
                  )
                  .reverse()
                  .join("")
              : '<p class="hint">Run a tool to see its inputs and response here.</p>'
          }
        </div>
      </section>
    </div>`;
  if (tools.some((t) => t.name === selected)) $("tool").value = selected;
  renderFields();
  $("tool").onchange = renderFields;
  for (const btn of $("sandbox").querySelectorAll("[data-case]")) {
    btn.onclick = () => {
      selectedCase = btn.dataset.case;
      renderSandbox();
    };
  }
  $("sandbox")
    .querySelectorAll("[data-env]")
    .forEach(
      (button) =>
        (button.onclick = () => {
          active = button.dataset.env;
          renderSandbox();
        }),
    );
  $("reset").onclick = () => {
    actions = [];
    outputs = [];
    grade = null;
    renderSandbox();
    notice("Initial records restored");
  };
  $("undo").onclick = () => {
    const last = actions.pop();
    active = appFor(last.name);
    if (coverage) selectedCase = [...cases].find(([, c]) => c.links[active] === last.arguments.record_id)[0];
    outputs.pop();
    grade = null;
    renderSandbox();
  };
  $("check").onclick = () => replay(actions, true);
  $("action").onsubmit = (event) => {
    event.preventDefault();
    const tool = task.tools.find((t) => t.name === $("tool").value);
    const args = {};
    for (const [key, value] of new FormData(event.currentTarget)) {
      const kind = tool.parameters.properties[key].type;
      args[key] = kind === "integer" ? Number(value) : kind === "boolean" ? value === "true" : value;
    }
    replay([...actions, { name: tool.name, arguments: args }], false);
  };
}

async function replay(next, check) {
  if (busy) return;
  const version = loadVersion;
  busy = true;
  $("sandbox").inert = true;
  try {
    const data = await get("api/tasks/" + current.id, { actions: next, check });
    if (version !== loadVersion) return;
    actions = next;
    outputs = data.results;
    grade = data.passed;
    renderSandbox();
    if (!check)
      notice(outputs.at(-1).error ? "Rejected · " + pretty(outputs.at(-1).error) : "Tool completed");
  } catch (e) {
    notice(e.message);
  } finally {
    if (version === loadVersion) {
      busy = false;
      $("sandbox").inert = false;
    }
  }
}

function renderDetail() {
  const pair = scores[current.id];
  $("detail").innerHTML = `
    <div class="hero">
      <div class="group">${badge(current.split)}${current.rule ? '<span class="rule">' + rules[current.rule] + "</span>" : ""}</div>
      <h1>${title(current)}</h1>
      <div class="group app-line">${current.apps.map((a) => icon(a) + pretty(a)).join("<span>·</span>")}</div>
    </div>
    <section class="instruction"><div class="row"><h3>${icon("prompt")}Instruction</h3>
      <div class="group"><button class="quiet" id="inspect">${icon("data")}View data</button>
      <button class="quiet" id="copy" title="Copy a link to this workflow">${icon("link")}Copy link</button></div></div>
      <p>${safe(task.instruction)}</p>
      <details class="identity"><summary>Workflow ID</summary><code>${safe(current.id)}</code></details>
    </section>
    ${
      pair
        ? `<div class="scoreline"><b>${icon("chart")} Snowball</b>
      ${pair
        .map(
          (
            s,
            i,
          ) => `<span>${i ? "After RL" : "Baseline"} <strong class="${s.pass ? "ok" : "rejected"}">${s.pass ? "Pass" : "Fail"}</strong>
      · ${stopNames[s.stop] ?? safe(s.stop)}</span>`,
        )
        .join("")}</div>`
        : ""
    }
    <div id="sandbox"></div>`;
  $("inspect").onclick = () => {
    const observations = task.reads.map((call, i) => ({ ...call, response: task.records[i] }));
    $("json").textContent = JSON.stringify(
      {
        ...current,
        instruction: task.instruction,
        scores: scores[current.id]
          ? { baseline: scores[current.id][0], after_rl: scores[current.id][1] }
          : null,
        observations,
        tools: task.tools,
      },
      null,
      2,
    );
    $("data").showModal();
    $("json").scrollTop = 0;
  };
  $("copy").onclick = async () => {
    try {
      await navigator.clipboard.writeText(location.origin + location.pathname + "#workflows/" + current.id);
      notice("Link copied");
    } catch {
      $("detail").querySelector("details").open = true;
      notice("Copy the workflow ID shown below the instruction");
    }
  };
  renderSandbox();
}

async function route() {
  $("data").close();
  const [path, key] = location.hash.slice(1).split("/");
  const name = ["environments", "evaluation"].includes(path) ? path : "workflows";
  for (const el of document.querySelectorAll("main")) el.hidden = el.id !== name;
  for (const el of document.querySelectorAll("nav a")) el.classList.toggle("active", el.hash === "#" + name);
  if (name !== "workflows") {
    window.scrollTo(0, 0);
    return;
  }
  const requested = byId.get(key);
  if (requested && !filtered.includes(requested)) {
    clearFilters();
    filterRows();
  }
  if (!filtered.length) {
    clearFilters();
    filterRows();
  }
  const row = requested || (filtered.includes(current) ? current : filtered[0]);
  page = Math.floor(filtered.indexOf(row) / workflowsPerPage);
  $("detail").hidden = false;
  if (current === row && task) {
    if ($("app").value && active !== $("app").value) {
      active = $("app").value;
      renderSandbox();
    }
    renderList();
    return;
  }
  const version = ++loadVersion;
  current = row;
  renderList();
  task = null;
  actions = [];
  outputs = [];
  grade = null;
  busy = false;
  active = $("app").value || row.apps[0];
  $("detail").innerHTML = '<p class="empty">Opening workflow…</p>';
  $("detail").scrollTop = 0;
  try {
    const data = await get("api/tasks/" + row.id);
    if (version !== loadVersion) return;
    task = data;
    if (coverage) officeIndex();
    renderDetail();
    if (key && window.innerWidth <= 760 && !$("query").matches(":focus")) $("detail").scrollIntoView();
  } catch (e) {
    if (version === loadVersion) $("detail").textContent = e.message;
  }
}

function options(select, entries) {
  for (const [value, label] of Object.entries(entries)) $(select).add(new Option(label, value));
}

async function start() {
  document
    .querySelectorAll("[data-icon]")
    .forEach((e) => e.insertAdjacentHTML("afterbegin", icon(e.dataset.icon)));
  const payload = await get("api/catalog");
  ({ workflows: catalog, scores, coverage } = payload);
  if (payload.desk)
    document.querySelector("nav").insertAdjacentHTML("beforeend", '<a href="desk.html">Service desk</a>');
  if (coverage) configureOffice();
  for (const row of catalog) byId.set(row.id, row);
  options("app", Object.fromEntries(appNames.map((name) => [name, pretty(name)])));
  $("close").onclick = () => $("data").close();
  options(
    "split",
    Object.fromEntries(
      Object.entries(splitNames).map(([split, label]) => [
        split,
        label + " (" + number(catalog.filter((r) => r.split === split).length) + ")",
      ]),
    ),
  );
  options("rule", rules);
  options(
    "result",
    coverage
      ? { ordered: "Requires prior edit", independent: "Independent edits" }
      : { panel: "Evaluation panel" },
  );
  if (Object.keys(scores).length)
    options("result", {
      passed: "Both passed",
      failed: "Both failed",
      gained: "Gained",
      lost: "Regressed",
      limit: "RL turn limit",
    });
  filterRows();
  renderEnvironments();
  if (coverage) renderCoverage();
  else renderEvaluation();
  $("loading").hidden = true;
  window.addEventListener("hashchange", route);
  await route();
}
start().catch((e) => {
  $("loading").hidden = false;
  $("loading").textContent = e.message;
});
