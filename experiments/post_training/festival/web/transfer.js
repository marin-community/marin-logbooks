// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0
const $ = (id) => document.getElementById(id);
const names = {
  github: "GitHub Issues",
  woocommerce: "WooCommerce",
  dropbox: "Dropbox",
  slack: "Slack",
  todoist: "Todoist",
  spotify: "Spotify",
};
const { workflows, scores } = await (await fetch("/api/catalog")).json();
const shops = Boolean(workflows[0]?.asof);
if (shops) {
  document.title = "Company history · Marin";
  document.querySelector("header strong").textContent = "Marin  /  Company history";
  document.querySelector('label[for="app"]').textContent = "Company";
}
const continuing = Boolean(workflows[0]?.history);
if (continuing) {
  document.title = "Resume Snowball · Marin";
  document.querySelector("header strong").textContent = "Marin  /  Resume Snowball";
  document.querySelector('label[for="app"]').textContent = "Checkpoint";
  document.querySelector("aside .hint:last-child").textContent =
    "Reset keeps Snowball’s first two turns. Each call you add uses one turn.";
}
function title(w) {
  return shops ? w.service + " · " + w.asof : names[w.service];
}
let task,
  active,
  actions = [],
  outputs = [],
  busy = false;
function el(tag, text) {
  const n = document.createElement(tag);
  n.textContent = text;
  return n;
}
function status(text, passed = null) {
  $("status").textContent = text;
  $("status").dataset.pass = String(passed);
}
const channel = Boolean(workflows[0]?.variants?.dialogue);
let condition = channel ? "corrections" : "handoff";
function channelPosts(posts) {
  const speakers = new Map();
  return posts.map((post) => {
    const split = post.indexOf(": ");
    if (split < 1) return el("span", post);
    const name = post.slice(0, split);
    if (!speakers.has(name)) speakers.set(name, speakers.size);
    const line = el("span", "");
    line.dataset.speaker = String(speakers.get(name));
    const author = el("strong", name);
    const initials = name.split(/\s+/).map((part) => part[0]).join("").slice(0, 2);
    author.dataset.initials = initials;
    line.append(author, document.createTextNode(post.slice(split + 2)));
    return line;
  });
}
function variant(w) {
  return w.variants?.[condition];
}
function requestText(w) {
  return variant(w)?.messages.slice(1).join(" ") ?? w.request;
}
function result(w) {
  return variant(w) ? variant(w).scores : scores[w.id];
}
function priorTurns() {
  let offset = 0;
  return task.prior_turn_sizes.map((size, turn) => {
    const group = el("details", "");
    group.className = "history";
    const calls = task.reads.slice(offset, offset + size);
    group.append(el("summary", "Snowball · Turn " + (turn + 1) + " · " + calls.map((c) => c.name).join(", ")));
    for (const call of calls) {
      group.append(
        el("small", call.name),
        el("pre", JSON.stringify(call.arguments, null, 2)),
        el("pre", JSON.stringify(task.records[offset++], null, 2)),
      );
    }
    return group;
  });
}
function showRequest(w) {
  const pane = $("request");
  const context = w.history ? { messages: w.history } : variant(w);
  $("orientation")?.remove();
  if (context) {
    const [onboarding, ...posts] = context.messages;
    const details = el("details", "");
    details.id = "orientation";
    details.append(el("summary", "Standing instructions"), el("p", onboarding));
    pane.before(details);
    const multiple = continuing || ["dialogue", "interruptions", "corrections"].includes(condition);
    const lines = multiple ? channelPosts(posts) : posts.map((post) => el("span", post));
    if (continuing) {
      const update = lines.pop();
      lines.push(...priorTurns(), el("small", "New message · Your turn"), update);
    }
    pane.replaceChildren(...lines);
  } else pane.textContent = task.instruction;
  const pair = result(w);
  $("pair").textContent = pair
    ? "Release " + pair.release + "/4  ·  Step 32 " + pair.step32 + "/4"
    : "";
}
if (workflows[0]?.variants) {
  const select = el("select", "");
  select.id = "context";
  const label = el("label", "Conversation");
  label.htmlFor = select.id;
  select.append(
    new Option("Original request", "original"),
    new Option("Original + instructions", "orientation"),
    new Option("Single handoff", "handoff"),
    new Option("Slack thread", "thread"),
  );
  if (channel) {
    select.append(
      new Option("Two coworkers", "dialogue"),
      new Option("Busy channel", "interruptions"),
      new Option("Busy channel + correction", "corrections"),
    );
  }
  select.value = condition;
  $("app").after(label, select);
  select.onchange = () => {
    condition = select.value;
    showRequest(workflows.find((w) => w.id === active));
    drawList();
  };
}
function drawList() {
  const list = workflows.filter(
    (w) =>
      (!$("app").value || w.service === $("app").value) &&
      requestText(w).toLowerCase().includes($("query").value.toLowerCase()),
  );
  $("count").textContent = list.length;
  $("list").replaceChildren(
    ...list.map((w) => {
      const b = el("button", "");
      b.append(el("small", title(w)), el("span", requestText(w)));
      b.setAttribute("aria-current", w.id === active);
      b.onclick = () => openTask(w);
      return b;
    }),
  );
  if (!list.length) $("list").textContent = "No matching workflows";
  if (list.length && list.every(result)) {
    const rate = (arm) =>
      (
        (100 * list.reduce((n, w) => n + result(w)[arm], 0)) /
        (4 * list.length)
      ).toFixed(1) + "%";
    $("score").textContent =
      "Release " + rate("release") + "  ·  Step 32 " + rate("step32");
  } else $("score").textContent = "";
  return list;
}
function operation() {
  return task.tools[Number($("tool").value)];
}
function fields() {
  const t = operation(),
    schema = t.parameters;
  $("doc").textContent = t.description;
  $("schema").textContent = JSON.stringify(schema, null, 2);
  $("fields").replaceChildren();
  for (const [key, definition] of Object.entries(schema.properties)) {
    const rule = definition.anyOf?.find((x) => x.type !== "null") ?? definition;
    const type = rule.$ref ? "object" : rule.type;
    const opts = rule.enum ?? (rule.type === "boolean" ? [true, false] : null);
    const node = el(
      opts ? "select" : ["array", "object"].includes(type) ? "textarea" : "input",
      "",
    );
    const required = schema.required?.includes(key);
    if (opts)
      node.append(
        new Option("Choose…", ""),
        ...opts.map((o) => new Option(o, String(o))),
      );
    node.name = key;
    node.id = "param-" + key;
    node.dataset.type = type;
    node.required = !!required;
    node.placeholder = type === "array" ? "JSON array" : type === "object" ? "JSON object" : type;
    if (rule.type === "integer") node.type = "number";
    const label = el("label", key + (required ? " *" : ""));
    label.htmlFor = node.id;
    $("fields").append(label, node);
  }
}
function redraw() {
  $("used").textContent = actions.length + " / " + task.limit;
  $("undo").disabled = $("reset").disabled = !actions.length;
  $("run").disabled = actions.length >= task.limit;
  $("calls").replaceChildren();
  actions.forEach((call, i) => {
    const d = el("details", "");
    d.open = i === actions.length - 1;
    d.append(
      el(
        "summary",
        i + 1 + "  ·  " + call.name + (outputs[i]?.error ? "  ·  Error" : ""),
      ),
      el("pre", JSON.stringify(call.arguments, null, 2)),
      el("pre", JSON.stringify(outputs[i], null, 2)),
    );
    $("calls").prepend(d);
  });
  if (!actions.length)
    $("calls").append(
      el("p", continuing ? "Expand Snowball’s turns above to inspect its calls and the replies." : "Use a list operation to find the records you need."),
    );
}
async function interact(fn) {
  if (busy) return;
  busy = true;
  document.querySelector("main").inert = true;
  try {
    await fn();
  } catch (error) {
    status(error.message, false);
  } finally {
    busy = false;
    document.querySelector("main").inert = false;
  }
}
function openTask(w) {
  return interact(async () => {
    const response = await fetch("/api/tasks/" + w.id);
    if (!response.ok) throw Error("Could not load workflow");
    task = await response.json();
    active = w.id;
    actions = [];
    outputs = [];
    showRequest(w);
    $("service").textContent = title(w);
    $("tool").replaceChildren(
      ...task.tools.map((t, i) => new Option(t.name, String(i))),
    );
    status("");
    drawList();
    redraw();
    fields();
    history.replaceState(null, "", "#" + active);
  });
}
async function replay(next, check = false) {
  const response = await fetch("/api/tasks/" + active, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ actions: next, check }),
  });
  if (!response.ok) throw Error("Request failed (" + response.status + ")");
  const result = await response.json();
  actions = next;
  outputs = result.results;
  redraw();
  status(
    check ? (result.passed ? "Solved" : "Not solved yet") : "",
    result.passed,
  );
}
$("app").onchange = () => {
  const list = drawList();
  if (list.length) openTask(list[0]);
};
$("query").oninput = drawList;
$("tool").onchange = fields;
$("undo").onclick = () => interact(() => replay(actions.slice(0, -1)));
$("reset").onclick = () =>
  interact(async () => {
    await replay([]);
    fields();
  });
$("check").onclick = () => interact(() => replay(actions, true));
$("fields").onsubmit = (e) => {
  e.preventDefault();
  $("run").click();
};
$("run").onclick = () =>
  interact(async () => {
    const args = {};
    for (const node of $("fields").elements) {
      if (!node.value && !node.required) continue;
      if (!node.value && node.name !== "path")
        throw Error("Enter " + node.name);
      args[node.name] =
        node.dataset.type === "string" ? node.value : JSON.parse(node.value);
    }
    await replay([...actions, { name: operation().name, arguments: args }]);
  });
$("app").append(
  new Option(continuing ? "All checkpoints" : shops ? "All companies" : "All services", ""),
  ...(shops ? Array.from(new Set(workflows.map((w) => w.service)), (n) => [n, n]) : Object.entries(names)).map(([key, title]) => new Option(title, key)),
);
await openTask(
  workflows.find((w) => w.id === location.hash.slice(1)) ?? workflows[0],
);
