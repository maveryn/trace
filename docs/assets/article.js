"use strict";

const el = (id) => document.getElementById(id);
const value = (id) => el(id).value;
const unique = (entries) => [...new Set(entries)];
const nameOf = (key) =>
  ({
    three_d: "3D",
    graph: "Graphs",
    node_link: "Node-link",
    radial_sankey: "Radial Sankey",
    graph_paper: "Graph paper",
  })[key] || key.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
const parts = (id) => id.slice(5).split("__");
const spec = (id) =>
  "tasks/" + parts(id).slice(0, 2).join("/") + "/" + id + "/";
const text = (tag, label, cls = "") => {
  const node = document.createElement(tag);
  node.textContent = label;
  node.className = cls;
  return node;
};
const put = (id, content) => {
  el(id).textContent = content;
};
const base = "assets/article/";
async function read(file) {
  const r = await fetch(base + file + ".json");
  if (!r.ok) throw Error(String(r.status));
  return r.json();
}
function options(id, choices, selected, format = nameOf) {
  const select = el(id);
  select.replaceChildren(...choices.map((k) => new Option(format(k), k)));
  if (choices.includes(selected)) select.value = selected;
}
function images() {
  const dialog = el("zoom");
  document.querySelectorAll(".picture").forEach(
    (b) =>
      (b.onclick = () => {
        const im = b.querySelector("img"),
          full = dialog.querySelector("img");
        full.src = im.src;
        full.alt = im.alt;
        dialog.showModal();
      }),
  );
  dialog.onclick = (e) => {
    if (e.target === dialog) dialog.close();
  };
}

function challenge() {
  const box = el("metro"),
    input = el("answer").querySelector("input");
  function solved(active, message) {
    box.classList.toggle("solved", active);
    put("reveal", active ? "Hide route" : "Show route");
    el("feedback").firstChild.nodeValue = message + " ";
  }
  el("answer").onsubmit = (e) => {
    e.preventDefault();
    const right = input.valueAsNumber === 5;
    solved(
      right,
      right
        ? "Correct. Sak → Dec → Bir → Ona → Mox → Sah."
        : "Try again. Each link between adjacent stations counts once.",
    );
  };
  el("reveal").onclick = () =>
    box.classList.contains("solved")
      ? solved(false, "Redrawn from the metro task, seed 42.")
      : solved(true, "5 segments. Sak → Dec → Bir → Ona → Mox → Sah.");
  input.oninput = () => solved(false, "Redrawn from the metro task, seed 42.");
}

const metro = "task_graph__metro__shortest_path_length";
function explorer(examples) {
  const ids = unique(examples.map((r) => r.task)),
    domains = unique(ids.map((id) => parts(id)[0])).sort();
  let key = "",
    current,
    loaded;
  function updateImage(overlay) {
    el("sample").src = base + key + (overlay ? "-overlay" : "") + ".webp";
    el("sample").alt =
      nameOf(value("scene")) +
      " · " +
      nameOf(parts(current.task)[2]) +
      (overlay ? " with reference annotation" : "");
    el("overlay").setAttribute("aria-pressed", overlay);
    put("overlay", overlay ? "Hide annotation" : "Show annotation");
  }
  function update() {
    current = examples.find(
      (r) => r.task === value("task") && String(r.seed) === value("seed"),
    );
    key = current.task.slice(5) + "-" + current.seed;
    loaded = null;
    el("truth").hidden = true;
    el("truth").querySelector("details").open = false;
    el("prompt").parentElement.open = false;
    put("showAnswer", "Reveal answer");
    el("showAnswer").setAttribute("aria-expanded", false);
    updateImage(false);
    put("question", current.prompt.split("\n")[0]);
    put("prompt", current.prompt);
    el("taskLink").href = spec(current.task);
  }
  function choose(id, seed = "42") {
    const [d, scene] = parts(id);
    options("domain", domains, d);
    const group = ids.filter((k) => parts(k)[0] === d);
    options("scene", unique(group.map((k) => parts(k)[1])), scene);
    options(
      "task",
      group.filter((k) => parts(k)[1] === scene),
      id,
      (k) => nameOf(parts(k)[2]),
    );
    options(
      "seed",
      examples.filter((r) => r.task === id).map((r) => String(r.seed)),
      seed,
      (k) => k,
    );
    update();
  }
  el("domain").onchange = () =>
    choose(
      ids.find((k) => parts(k)[0] === value("domain")),
      value("seed"),
    );
  el("scene").onchange = () => {
    const group = ids.filter(
      (k) => parts(k)[0] === value("domain") && parts(k)[1] === value("scene"),
    );
    choose(
      group.find((k) => parts(k)[2] === parts(current.task)[2]) || group[0],
      value("seed"),
    );
  };
  el("task").onchange = () => choose(value("task"), value("seed"));
  el("seed").onchange = update;
  el("original").onclick = () => choose(metro);
  el("overlay").onclick = () =>
    updateImage(el("overlay").getAttribute("aria-pressed") !== "true");
  el("showAnswer").onclick = async () => {
    const visible = el("truth").hidden,
      selected = key;
    el("truth").hidden = !visible;
    el("showAnswer").setAttribute("aria-expanded", visible);
    put("showAnswer", visible ? "Hide answer" : "Reveal answer");
    if (!visible) return;
    put("target", String(current.answer.value));
    put("contract", "Loading verification…");
    put("receipt", "");
    try {
      const record = loaded || (await read(key));
      if (selected !== key) return;
      loaded = record;
      put(
        "contract",
        nameOf(current.answer.type) +
          " answer · " +
          nameOf(record.annotation.type).toLowerCase() +
          " annotation. Reference reward " +
          record.reward +
          " / 1.",
      );
      put("receipt", JSON.stringify(record, null, 2));
    } catch {
      if (selected === key)
        put(
          "contract",
          "Verification unavailable. Hide and reveal the answer to retry.",
        );
    }
  };
  choose(metro);
  return { choose, ids };
}

const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const fmt = (n, sign = false) =>
  (sign && n > 0 ? "+" : "") + n.toFixed(2).replace("-", "−");
const summary = (a, sign = false) =>
  fmt(mean(a), sign) +
  " ± " +
  fmt(
    Math.sqrt(
      a.reduce((sum, v) => sum + (v - mean(a)) ** 2, 0) / (a.length - 1),
    ),
  );
const across = (rows) => [0, 1, 2].map((i) => mean(rows.map((r) => r[i])));
const subtract = (a, b) => a.map((v, i) => v - b[i]);

function transfer(benchmarks) {
  const names = Object.keys(benchmarks[0].scores);
  function render() {
    const model = value("model"),
      baseline = value("scale") + " Base",
      change = value("metric") === "delta";
    const rows = benchmarks.filter(
      (b) => !value("category") || b.group === value("category"),
    );
    const a = across(rows.map((b) => b.scores[baseline])),
      b = across(rows.map((b) => b.scores[model]));
    el("averages").replaceChildren(
      ...[
        [baseline, summary(a)],
        [model, summary(b)],
        ["Change (pp)", summary(subtract(b, a), true)],
      ].map(([title, num]) => {
        const d = text("div", title);
        d.append(text("b", num));
        return d;
      }),
    );
    put(
      "legend",
      rows.length +
        " benchmarks · " +
        (change
          ? "Mean change in percentage points ± SD · zero at center"
          : "Mean score ± SD · 0 to 100 · gray marks the base score"),
    );
    const max = Math.ceil(
      Math.max(
        ...benchmarks.map((row) =>
          Math.abs(mean(subtract(row.scores[model], row.scores[baseline]))),
        ),
        1,
      ),
    );
    const chart = el("plot");
    chart.replaceChildren();
    for (const row of rows) {
      const start = row.scores[baseline],
        end = row.scores[model],
        diff = subtract(end, start);
      const scores = change ? diff : end,
        avg = mean(scores);
      const item = document.createElement("details"),
        head = text("summary", "", "plotRow");
      const track = text("span", "", change ? "track change" : "track"),
        bar = text("i", "", mean(diff) < 0 ? "negative" : "");
      bar.style.width = (change ? (50 * Math.abs(avg)) / max : avg) + "%";
      if (change)
        bar.style.left = (avg >= 0 ? 50 : 50 + (50 * avg) / max) + "%";
      track.append(bar);
      if (!change) {
        const tick = document.createElement("i");
        tick.className = "tick";
        tick.style.left = mean(start) + "%";
        track.append(tick);
      }
      head.append(
        text("span", row.name),
        track,
        text(
          "strong",
          summary(scores, change),
          mean(diff) < 0 ? "negative" : "",
        ),
      );
      const table = document.createElement("table");
      function cells(kind, entries) {
        const tr = table.insertRow();
        for (const v of entries) tr.append(text(kind, v));
      }
      cells("th", ["Seed", baseline, model, "Δ (pp)"]);
      diff.forEach((d, i) =>
        cells("td", [42 + i, fmt(start[i]), fmt(end[i]), fmt(d, true)]),
      );
      item.append(head, table);
      chart.append(item);
    }
  }
  function scales() {
    const group = names.filter(
      (n) => n.startsWith(value("scale")) && !n.endsWith(" Base"),
    );
    options("model", group, group[0], (k) => k.slice(3));
    render();
  }
  options(
    "category",
    ["", ...unique(benchmarks.map((b) => b.group))],
    "",
    (k) => k || "All categories",
  );
  el("scale").onchange = scales;
  for (const id of ["model", "category", "metric"]) el(id).onchange = render;
  scales();
}

function predictions(validation) {
  let group = "gain",
    examples;
  function display() {
    const row = examples[Number(value("pairChoice"))],
      scale = value("pairScale");
    el("example").src = base + row.image;
    el("example").alt =
      nameOf(row.domain) +
      " · " +
      nameOf(parts(row.task)[1]) +
      " validation example";
    put("validationQuestion", row.prompt.split("\n")[0]);
    put("inputText", row.prompt);
    el("inputText").parentElement.open = false;
    put("reference", String(row.target));
    el("pairTask").href = spec(row.task);
    put("instance", row.instance);
    el("responses").replaceChildren(
      ...["base", "trained"].map((k) => {
        const r = row[k],
          box = text("div", "", "response"),
          h = text("div", "", "between");
        h.append(
          text("b", scale + (k === "base" ? " Base" : " TRACE")),
          text(
            "strong",
            r.correct ? "✓ Correct" : "× Incorrect",
            r.correct ? "positive" : "negative",
          ),
        );
        box.append(
          h,
          text("p", r.text, "raw"),
          text("div", "Extracted answer", "label"),
          text("strong", String(r.answer)),
        );
        return box;
      }),
    );
  }
  function render() {
    const data = validation[value("pairScale")];
    const titles = {
      gain: "TRACE only",
      loss: "Base only",
      both: "Both correct",
      neither: "Both incorrect",
    };
    el("outcomes").replaceChildren(
      ...Object.entries(titles).map(([key, title]) => {
        const b = text("button", title);
        b.append(text("b", data.counts[key]));
        b.setAttribute("aria-pressed", key === group);
        b.onclick = () => {
          group = key;
          render();
          el("outcomes")
            .querySelector('[aria-pressed="true"]')
            .focus({ preventScroll: true });
        };
        return b;
      }),
    );
    examples = data.examples.filter((r) => r.outcome === group);
    const feature = {
      gain: "task_physics__graduated_cylinder__volume_readout_value",
      loss: "task_charts__uncertainty_band__band_overlap_count",
    }[group];
    const index =
      value("pairScale") === "7B"
        ? examples.findIndex((r) => r.task === feature)
        : -1;
    options(
      "pairChoice",
      examples.map((r, i) => String(i)),
      String(Math.max(0, index)),
      (i) =>
        nameOf(examples[i].domain) + " · " + nameOf(parts(examples[i].task)[1]),
    );
    display();
  }
  document.querySelectorAll("[data-outcome]").forEach((link) => {
    link.onclick = () => {
      el("pairScale").value = "7B";
      group = link.dataset.outcome;
      render();
    };
  });
  el("pairChoice").onchange = display;
  el("pairScale").onchange = render;
  render();
}

function registry(catalog, preview) {
  const tasks = Object.keys(catalog);
  const filters = {
    filterDomain: ["All domains", (k) => [parts(k)[0]]],
    operation: ["All operations", (k) => catalog[k][1]],
    schema: ["All types", (k) => [catalog[k][0]]],
  };
  const size = 8;
  let start = 0;
  function render() {
    const query = value("search")
      .toLowerCase()
      .trim()
      .replace(/[ _-]+/g, " ");
    const rows = tasks.filter(
      (k) =>
        Object.entries(filters).every(
          ([id, [, options]]) => !value(id) || options(k).includes(value(id)),
        ) && k.replace(/_+/g, " ").includes(query),
    );
    put("total", rows.length.toLocaleString("en-US") + " programs");
    put(
      "page",
      rows.length
        ? start +
            1 +
            "–" +
            Math.min(start + size, rows.length) +
            " of " +
            rows.length
        : "No matches",
    );
    el("prev").disabled = start === 0;
    el("next").disabled = start + size >= rows.length;
    el("list").replaceChildren(
      ...rows.slice(start, start + size).map((k) => {
        const [d, s, objective] = parts(k),
          row = text("div", "", "record"),
          title = text("a", nameOf(objective) + " ↗");
        title.href = spec(k);
        row.append(
          text("div", nameOf(d) + " · " + nameOf(s)),
          title,
          text("span", nameOf(catalog[k][0])),
        );
        if (preview.ids.includes(k)) {
          const link = text("a", "Preview");
          link.href = "#try-trace";
          link.onclick = () => preview.choose(k);
          row.append(link);
        }
        return row;
      }),
    );
  }
  function reset() {
    start = 0;
    render();
  }
  const inputs = ["search", ...Object.keys(filters)];
  for (const [id, [title, fn]] of Object.entries(filters))
    options(id, ["", ...unique(tasks.flatMap(fn)).sort()], "", (v) =>
      v ? nameOf(v) : title,
    );
  for (const id of inputs) el(id).oninput = reset;
  el("prev").onclick = () => {
    start -= size;
    render();
  };
  el("next").onclick = () => {
    start += size;
    render();
  };
  el("reset").onclick = () => {
    inputs.forEach((id) => (el(id).value = ""));
    reset();
  };
  reset();
}

challenge();
images();
async function init(files, ids, setup) {
  try {
    setup(...(await Promise.all(files.map(read))));
  } catch (error) {
    console.error(error);
    ids.forEach((id) =>
      put(
        id,
        "The interactive data could not load. Reload to retry or open the research archive below.",
      ),
    );
  }
}
const initialAnchor = location.hash;
const catalogReady = init(
  ["examples", "catalog"],
  ["explore", "registry"],
  (examples, catalog) => registry(catalog, explorer(examples)),
);
const resultsReady = init(["results"], ["transfer", "pairs"], (data) => {
  transfer(data.benchmarks);
  predictions(data.validation);
});

// The plots above an incoming section link expand after the JSON arrives.
if (initialAnchor) {
  const loaded =
    document.readyState === "complete"
      ? Promise.resolve()
      : new Promise((resolve) =>
          window.addEventListener("load", resolve, { once: true }),
        );
  Promise.all([catalogReady, resultsReady, loaded]).then(() => {
    if (location.hash === initialAnchor)
      el(initialAnchor.slice(1))?.scrollIntoView();
  });
}
