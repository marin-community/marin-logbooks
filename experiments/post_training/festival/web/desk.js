// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0
import { icon } from "./icons.js";
const $ = (id) => document.getElementById(id);
const safe = (x) =>
  String(x)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const money = (n) => new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).format(n / 100);
const pretty = (x) => x.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
const sum = (rows, key) => rows.reduce((s, x) => s + x[key], 0);
const services = ["Zendesk", "Stripe", "Google Calendar"];
const defaults = ["update_ticket", "create_credit_note", "patch_event"];
let tasks,
  tools,
  current,
  data,
  actions = [],
  selected,
  service = 0,
  busy = false;
const op = () => tools.find((t) => t.name === $("endpoint").value);
const person = (id) => data.users.find((u) => u.id === id);
const ticket = () => data.tickets.find((t) => t.id === selected);
const bill = () => data.invoices.find((i) => i.id === ticket().external_id);
const table = (cols, rows) =>
  `<div class="scroll"><table><thead><tr>${cols.map((c) => "<th>" + safe(c) + "</th>").join("")}</tr></thead><tbody>${rows.map((row) => "<tr>" + row.map((c) => "<td>" + safe(c) + "</td>").join("") + "</tr>").join("")}</tbody></table></div>`;
function status(message = "", ok = false) {
  $("status").hidden = !message;
  $("status").textContent = message;
  $("status").className = ok ? "ok" : "";
}

function tickets(t) {
  const people = data.users.filter((u) => u.role === "agent").map((u) => [u.name, u.id, u.email]);
  const messages = data.comments[t.id] || [];
  return `<section><div class="row"><h3>#${t.id} · ${safe(t.subject)}</h3><span class="chip">${safe(t.status)}</span></div>
 <div class="dim">${safe(person(t.requester_id).name)} · ${safe(person(t.requester_id).email)}</div>
 ${messages.map((m) => '<div class="bubble">' + safe(m.body) + "</div>").join("")}</section>
 <section class="block">${[
   ["Assigned to", person(t.assignee_id).name],
   ["Priority", pretty(t.priority)],
   ["Invoice", t.external_id],
   ["Last update", t.updated_at],
 ]
   .map(
     ([label, value]) =>
       `<div class="row lines"><span class="dim">${label}</span><span>${safe(value)}</span></div>`,
   )
   .join("")}
 <div>${t.tags.map((tag) => '<span class="chip">' + safe(tag) + "</span>").join("")}</div></section>
 <section class="block"><h3>Agent directory</h3></section>${table(["Agent", "ID", "Email"], people)}`;
}

function billing(i) {
  const notes = data.notes.filter((n) => n.invoice === i.id);
  const charge = i.metadata.charge;
  const refunds = data.refunds.filter((r) => r.charge === charge);
  const items = i.lines.data.map((l) => [
    l.description,
    l.id,
    l.quantity,
    money(l.amount),
    money(sum(l.discount_amounts, "amount")),
    money(sum(l.taxes, "amount")),
  ]);
  const transactions = [
    ...notes.map((n) => [n.id, "Credit note", money(n.amount), money(n.credit_amount)]),
    ...refunds.map((r) => [r.id, "Card refund", money(r.amount), "—"]),
  ];
  const metrics = [
    ["Invoice total", i.total],
    ["Outstanding", i.amount_remaining],
    ["Refunded to card", sum(refunds, "amount")],
    ["Available credit", Math.max(0, -data.balances[i.customer])],
  ];
  return `<section><div class="row"><h3>${safe(i.number)} · ${safe(person(ticket().requester_id).name)}</h3><span class="chip">${safe(i.status)}</span></div>
 <p class="dim">Invoice ${safe(i.id)} · Customer ${safe(i.customer)} · Charge ${safe(charge)}</p></section>
 <section class="figures block">${metrics.map(([label, n]) => `<div><span class="dim">${label}</span><strong>${money(n)}</strong></div>`).join("")}</section>
 ${table(["Item", "Line ID", "Qty", "Gross", "Discount", "Tax"], items)}
 <section class="block"><h3>Payment history</h3>
 <p class="dim">Charged ${money(i.amount_paid)}. Refunds linked to a credit note are included in that note’s total.</p></section>
 ${table(["ID", "Transaction", "Total", "To balance"], transactions)}
 <section class="block dim">Amounts in API requests are USD cents. A credit first reduces the outstanding balance. Allocate the rest between a card refund and customer credit.</section>`;
}

function calendar(i) {
  const events = data.events
    .map(
      (
        e,
      ) => `<div class="slot ${e.id === i.metadata.event ? "selected" : ""}"><div class="dim">${safe(e.start.dateTime.slice(0, 10))}</div><div class="row"><b>${safe(e.summary)}</b><span>${safe(e.start.dateTime.slice(11, 16))}–${safe(e.end.dateTime.slice(11, 16))}</span></div>
 <div class="dim">${safe(e.id)} · ${safe(e.location)}</div>
 <div class="dim">${safe(e.attendees.map((a) => a.email).join(", "))}</div></div>`,
    )
    .join("");
  return `<section><h3>Appointments · UTC</h3>${events}</section>
 <section class="block"><h3>Calendars</h3><p class="dim">Check other calendars with the free/busy query.</p></section>
 ${table(
   ["Calendar", "ID"],
   data.calendars.map((c) => [c.summary, c.id]),
 )}`;
}

function fields() {
  const tool = op(),
    schema = tool.parameters;
  const invoice = bill();
  const ids = {
    invoice: invoice.id,
    charge: invoice.metadata.charge,
    customer: invoice.customer,
    ticket_id: selected,
    calendarId: invoice.metadata.calendar,
    eventId: invoice.metadata.event,
  };
  $("route").textContent = tool.method + " " + tool.path;
  $("description").hidden = !tool.description;
  $("description").textContent = tool.description || "";
  $("preview").hidden = tool.name !== "create_credit_note";
  const resolve = (node) => (node.$ref ? schema.$defs[node.$ref.split("/").pop()] : node);
  function field(k, v, path, required) {
    const node = resolve(v.anyOf?.[0] || v);
    const name = [...path, k].join(".");
    if (node.type === "object")
      return Object.entries(node.properties)
        .map(([child, def]) => field(child, def, [...path, k], required && node.required?.includes(child)))
        .join("");
    let input,
      help = "";
    let type = node.type;
    const attrs = `name="${name}" data-kind="${type}" ${required ? "required" : ""}`;
    if (node.enum || type === "boolean") {
      const opts = node.enum || ["true", "false"];
      input = `<select ${attrs}><option value="">—</option>${opts.map((s) => `<option>${safe(s)}</option>`).join("")}</select>`;
    } else if (type === "array") {
      const item = resolve(node.items);
      input = `<textarea ${attrs} placeholder="JSON array"></textarea>`;
      help =
        item.type === "object"
          ? "Object fields · " + Object.keys(item.properties).join(", ")
          : "Array of strings";
      if (k === "lines")
        help =
          'Use lines instead of amount. Each entry needs type "invoice_line_item", invoice_line_item (line ID), and either quantity or amount in cents.';
      if (k === "attendees" || (k === "tags" && tool.name === "update_ticket"))
        help += " · replaces the full list";
    } else {
      input = `<input ${attrs} type="${type === "integer" ? "number" : "text"}" value="${safe(ids[k] ?? "")}" autocomplete="off" ${node.minimum !== undefined ? 'min="' + node.minimum + '"' : ""}>`;
      if (k.includes("amount")) help = "USD cents";
      if (k === "amount" && tool.name === "create_refund") help = "USD cents · blank refunds all remaining";
      if (["timeMin", "timeMax", "dateTime"].includes(k)) help = "RFC 3339 with UTC offset";
    }
    return `<label class="${type === "array" ? "wide" : ""}">${safe(name)}${required ? " *" : ""}${input}${help ? "<small>" + safe(help) + "</small>" : ""}</label>`;
  }
  $("fields").innerHTML = Object.entries(schema.properties)
    .map(([k, v]) => field(k, v, [], schema.required?.includes(k)))
    .join("");
}

function draw(resetForm) {
  if (!data) return;
  $("work").hidden = false;
  $("undo").disabled = !actions.length;
  $("count").textContent = actions.length + " / " + data.limit + " calls";
  $("cases").innerHTML = data.tickets
    .map(
      (t) =>
        `<button data-ticket="${t.id}" aria-pressed="${selected === t.id}"><small>#${t.id} · ${safe(t.status)}</small><b>${safe(person(t.requester_id).name)}</b><small>${safe(t.subject)}</small></button>`,
    )
    .join("");
  $("services").innerHTML = services
    .map(
      (s, n) =>
        `<button data-service="${n}" aria-pressed="${service === n}">${icon(["support", "billing", "calendar"][n])}${s}</button>`,
    )
    .join("");
  $("view").innerHTML =
    service === 0 ? tickets(ticket()) : service === 1 ? billing(bill()) : calendar(bill());
  $("activity").innerHTML =
    "<h3>Activity</h3>" +
    (actions.length
      ? actions
          .map(
            (a, i) =>
              `<details ${i === actions.length - 1 ? "open" : ""}><summary>${i + 1}. ${a.name} · ${data.results[i].error ? "Rejected" : "OK"}</summary><pre>${safe(JSON.stringify({ request: a.arguments, response: data.results[i] }, null, 2))}</pre></details>`,
          )
          .reverse()
          .join("")
      : '<p class="dim">Requests run against local records. No changes reach a live account.</p>');
  if (resetForm) {
    $("endpoint").innerHTML = tools
      .filter((t) => t.service === services[service])
      .map((t) => `<option>${t.name}</option>`)
      .join("");
    $("endpoint").value = defaults[service];
    fields();
  }
}
async function replay(next, check = false, reset = false) {
  if (busy) return;
  busy = true;
  $("desk").inert = true;
  try {
    const response = await fetch("api/desk/" + current.id, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ actions: next, check }),
    });
    if (!response.ok) throw Error("Cannot run this request. Check the call limit or reset.");
    data = await response.json();
    actions = next;
    if (reset) {
      selected =
        data.tickets
          .filter((t) => current.message.includes(String(t.id)))
          .sort((a, b) => current.message.indexOf(String(a.id)) - current.message.indexOf(String(b.id)))[0]
          ?.id || data.tickets[0].id;
      service = current.apps.includes("Stripe") ? 1 : 2;
    }
    draw(reset);
    const last = data.results.at(-1);
    if (check)
      status(
        data.passed ? "Passed. The records match the request." : "Not passed. Check the record changes.",
        data.passed,
      );
    else if (last?.error) status(last.status + " · " + last.error + " " + (last.fields || []).join(", "));
    else if (last?.object === "credit_note") {
      const preview = next.at(-1)?.name === "preview_credit_note";
      status(
        (preview ? "Preview only" : "Credit note issued") +
          " · " +
          money(last.pre_payment_amount) +
          " off invoice · " +
          money(last.post_payment_amount - last.credit_amount) +
          " to card · " +
          money(last.credit_amount) +
          " to balance",
        true,
      );
    } else status();
  } catch (e) {
    status(e.message);
  } finally {
    busy = false;
    $("desk").inert = false;
    if (current.id !== $("goal").value) window.onhashchange();
  }
}

function run(preview) {
  if (!$("operation").reportValidity()) return;
  const args = {};
  try {
    for (const el of $("fields").querySelectorAll("[name]")) {
      const v = el.value.trim();
      if (!v) continue;
      const parts = el.name.split(".");
      let obj = args;
      const last = parts.pop();
      for (const k of parts) obj = obj[k] ??= {};
      obj[last] = el.dataset.kind === "string" ? v : JSON.parse(v);
    }
  } catch {
    status("Check the number or JSON array format.");
    return;
  }
  replay([...actions, { name: preview ? "preview_credit_note" : op().name, arguments: args }]);
}

const verdict = (r) => (r.passed ? "Passed" : "Failed");

function attempt(label, result) {
  const calls = result.calls.map((step, i) => {
    const label = !step.response ? "Not executed" : step.response.error ? "Rejected" : "OK";
    const details = { request: step.arguments, response: step.response };
    return `<details><summary>${i + 1}. ${safe(step.name)} · ${label}</summary><pre>${safe(JSON.stringify(details, null, 2))}</pre></details>`;
  });
  return (
    `<summary>${label} · ${verdict(result)} · ${result.turns} turns · ${calls.length} calls</summary>
    <div class="dim">Recorded attempt · ${safe(result.stop)} · Independent of your changes</div>
    ${result.original_passed !== result.passed ? `<p>Original grade · ${result.original_passed ? "Passed" : "Failed"}. Grade corrected after review. The recorded calls are unchanged.</p>` : ""}` +
    (calls.join("") || "<p>No tool calls.</p>")
  );
}

function modelRun(result) {
  const panel = $("model-run");
  panel.hidden = !result;
  if (!result) return;
  panel.open = false;
  const runs = conditions(result);
  panel.innerHTML =
    result.control || result.snowball
      ? `<summary>${result.snowball ? "" : "Snowball v0.25 · "}${runs.map(([label, run]) => label + " — " + verdict(run)).join(" · ")}</summary>
       <div class="comparison">
         ${runs.map(([label, run]) => `<details open>${attempt(label, run)}</details>`).join("")}
       </div>`
      : attempt(safe(result.model || "Snowball v0.25"), result);
}

function conditions(result) {
  if (result.snowball)
    return [
      ["Snowball v0.25", result.snowball],
      ["Big Mochi RL step 200", result],
    ];
  return result.full
    ? [
        ["Schema only", result.control],
        ["Brief docs", result],
        ["Full docs", result.full],
      ]
    : [
        ["Schema only", result.control],
        ["With API guidance", result],
      ];
}

function outcome(result) {
  if (!result.snowball) return verdict(result);
  if (result.passed === result.snowball.passed) return result.passed ? "Both passed" : "Both failed";
  return result.passed ? "Mochi only" : "Snowball only";
}

async function start() {
  ({ tasks, tools } = await (await fetch("api/desk")).json());
  if (!tasks.length) {
    $("request").textContent = "Start the local browser with the private desk release.";
    return;
  }
  const scored = tasks.filter((t) => t.result?.control);
  if (scored.length) {
    const count = (select) => scored.filter((t) => select(t.result)).length + "/" + scored.length;
    const totals = document.createElement("p");
    totals.className = "dim";
    totals.id = "paired-scores";
    const scores = conditions(scored[0].result).map(
      ([label], i) => label + " " + count((r) => conditions(r)[i][1].passed),
    );
    totals.textContent = "Snowball v0.25 across evaluated requests · " + scores.join(" · ");
    if (
      scored.some(
        ({ result: r }) => r.passed !== r.original_passed || r.control.passed !== r.control.original_passed,
      )
    ) {
      totals.textContent += ` · Before grader review ${count((r) => r.control.original_passed)} and ${count((r) => r.original_passed)}`;
    }
    $("model-run").before(totals);
  }
  const fresh = tasks.filter((t) => t.business);
  const original = tasks.filter((t) => !t.business);
  if (fresh.length && fresh.every((t) => t.result)) {
    const totals = document.createElement("p");
    totals.className = "dim";
    totals.id = "fresh-scores";
    const passed = fresh.filter((t) => t.result.passed).length;
    const baseline = fresh.filter((t) => t.result.snowball?.passed).length;
    const model = fresh[0].result.model || "Snowball v0.25";
    const paired = fresh[0].result.snowball ? `Snowball v0.25 ${baseline}/${fresh.length} · ` : "";
    totals.textContent = `New businesses · Brief docs · ${paired}${model} ${passed}/${fresh.length} passed`;
    $("model-run").before(totals);
  }
  for (const [label, rows] of [
    ["New businesses", fresh],
    ["Shutter Studio", original],
  ]) {
    if (!rows.length) continue;
    const group = document.createElement("optgroup");
    group.label = label + " · " + rows.length;
    rows.forEach((t, n) =>
      group.append(
        new Option(
          [n + 1, t.business, t.business && t.result && outcome(t.result), t.apps.replaceAll(",", " / ")]
            .filter(Boolean)
            .join(" · "),
          t.id,
        ),
      ),
    );
    $("goal").append(group);
  }
  $("back").onclick = () => {
    location.hash = tasks[$("goal").selectedIndex - 1].id;
  };
  $("next").onclick = () => {
    location.hash = tasks[$("goal").selectedIndex + 1].id;
  };
  $("goal").onchange = () => {
    location.hash = $("goal").value;
  };
  $("cases").onclick = (e) => {
    const b = e.target.closest("[data-ticket]");
    if (b) {
      selected = Number(b.dataset.ticket);
      draw(true);
    }
  };
  $("services").onclick = (e) => {
    const b = e.target.closest("[data-service]");
    if (b) {
      service = Number(b.dataset.service);
      draw(true);
    }
  };
  $("endpoint").onchange = fields;
  $("operation").onsubmit = (e) => {
    e.preventDefault();
    run(false);
  };
  $("preview").onclick = () => run(true);
  $("check").onclick = () => replay(actions, true);
  $("reset").onclick = () => replay([], false, true);
  $("undo").onclick = () => replay(actions.slice(0, -1));
  const load = () => {
    const task = tasks.find((t) => t.id === location.hash.slice(1)) || tasks[0];
    $("goal").value = task.id;
    if (busy) return;
    current = task;
    const n = $("goal").selectedIndex;
    $("position").textContent = n + 1 + " / " + tasks.length;
    $("back").disabled = n === 0;
    $("next").disabled = n === tasks.length - 1;
    $("shop").textContent = current.business || "Shutter Studio";
    if ($("paired-scores")) $("paired-scores").hidden = !current.result?.control;
    if ($("fresh-scores")) $("fresh-scores").hidden = !current.business;
    $("request").textContent = current.message;
    modelRun(current.result);
    replay([], false, true);
  };
  window.onhashchange = load;
  load();
}
start().catch((e) => status(e.message));
