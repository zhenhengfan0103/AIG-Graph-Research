"use strict";

// Edit these fields before publishing. Keep personal details limited to what
// your course requires and your team agrees to publish.
const projectInfo = {
  ai: "本網站使用 OpenAI Codex 協助撰寫頁面、互動圖表、來源標示與資料整理。已透過程式檢查頁面資料來源及輸出檔案，圖表數值取自 results_final。組員仍須人工核對數值與研究結論。研究其他階段的 AI 使用情形請由組員補充。"
};

const data = window.RESEARCH_DATA;
const byId = id => document.getElementById(id);
const fmt = value => Number(value).toFixed(4);
const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

function bars(container, items, max) {
  container.replaceChildren();
  for (const item of items) {
    const row = el("div", "bar-row");
    const track = el("div", "bar-track");
    const fill = el("div", "bar-fill" + (item.name === "M2-topo" ? " topo" : ""));
    fill.style.width = Math.max(0, Math.min(100, item.value / max * 100)) + "%";
    track.append(fill);
    row.append(el("span", "bar-name", item.name), track, el("span", "bar-value", fmt(item.value)));
    container.append(row);
  }
}

function showScenario(scenario) {
  const split = scenario === "s1" ? "set1" : "set2";
  const metric = scenario === "val" ? "val_mse_mean" : "test_mse_mean";
  const names = ["M1-count", "M2-order", "M2-topo"];
  const items = names.map(name => ({
    name,
    value: data.ablation_summary.find(r => r.split === split && r.model === name)[metric]
  }));
  bars(byId("model-chart"), items, 1.15);
  const change = (items[2].value / items[1].value - 1) * 100;
  const direction = change < 0 ? "降低" : "增加";
  byId("scenario-note").textContent =
    "相較 M2-order，M2-topo 的 MSE " + direction + " " + Math.abs(change).toFixed(1) +
    "%。數值為 3 組種子的平均 MSE。";
  document.querySelectorAll("[data-scenario]").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.scenario === scenario));
  });
}

function showDesign(name) {
  const row = data.set2_design_comparison.find(r => r.design === name);
  const stats = byId("design-stats");
  stats.replaceChildren();
  for (const [label, value] of [
    ["節點數", row.num_nodes.toLocaleString("en-US")],
    ["反相邊比例", (row.inv_edge_ratio * 100).toFixed(1) + "%"],
    ["最大深度", row.max_depth]
  ]) {
    const card = el("div");
    card.append(el("span", "", label), el("b", "", value));
    stats.append(card);
  }
  bars(byId("design-chart"), ["M1-count", "M2-order", "M2-topo"].map(name => ({name, value: row[name]})), 1.5);
  const delta = row["M2-topo"] - row["M2-order"];
  byId("design-note").textContent = "M2-topo 相較 M2-order 的 MSE " +
    (delta >= 0 ? "增加 " : "降低 ") + fmt(Math.abs(delta)) + "。每張電路的數值為 3 組種子平均。";
}

function showShuffle(scenario) {
  const split = scenario === "set1" ? "set1" : "set2";
  const target = scenario === "val" ? "val" : "test";
  const root = byId("shuffle-table");
  root.replaceChildren();
  for (const [mode, label] of [["test_time_only", "僅測試時打亂"], ["retrain_placebo", "打亂後重訓"]]) {
    const r = data.shuffle_summary.find(x => x.split === split && x.target === target && x.mode === mode);
    const row = el("div", "evidence-row");
    for (const [caption, value] of [[label, null], ["真實 MSE", r.real_mse], ["打亂中位數", r.perm_median]]) {
      const cell = el("div");
      if (value === null) cell.append(el("b", "", caption), el("small", "", "n = " + r.n_perms));
      else cell.append(el("small", "", caption), el("b", "", fmt(value)));
      row.append(cell);
    }
    root.append(row);
  }
  root.append(el("p", "chart-note", "重訓對照使用單一種子，與三種子平均值可能不同。"));
}

const svgNS = "http://www.w3.org/2000/svg";
function svgEl(tag, attrs, text) {
  const node = document.createElementNS(svgNS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}
const validationDesigns = new Set(["iir", "pci", "simple_spi", "ss_pcm"]);
const testDesigns = new Set(data.set2_design_comparison.map(row => row.design));
function drawScatter() {
  const svg = byId("scatter");
  const x = n => 66 + (Math.log10(n) - Math.log10(500)) / (Math.log10(160000) - Math.log10(500)) * 660;
  const y = v => 286 - (v - .32) / .36 * 258;
  for (const v of [.35, .4, .45, .5, .55, .6, .65]) {
    svg.append(svgEl("line", {x1: 66, x2: 726, y1: y(v), y2: y(v), class: "gridline"}),
      svgEl("text", {x: 56, y: y(v) + 4, "text-anchor": "end"}, v.toFixed(2)));
  }
  for (const n of [1000, 10000, 100000]) {
    svg.append(svgEl("line", {x1: x(n), x2: x(n), y1: 28, y2: 286, class: "gridline"}),
      svgEl("text", {x: x(n), y: 306, "text-anchor": "middle"}, n.toLocaleString("en-US")));
  }
  svg.append(svgEl("text", {x: 396, y: 336, "text-anchor": "middle"}, "節點數（對數尺度）"),
    svgEl("text", {x: 66, y: 17}, "全圖反相邊比例"));
  for (const row of data.graph_stats) {
    const role = testDesigns.has(row.design) ? "test" : validationDesigns.has(row.design) ? "val" : "train";
    const colors = {train: "#087e78", val: "#597fa8", test: "#c35438"};
    const point = svgEl("circle", {cx: x(row.num_nodes), cy: y(row.inv_edge_ratio), r: 7,
      fill: colors[role], class: "point", tabindex: "0", role: "button", "aria-label": row.design});
    point.dataset.design = row.design;
    point.append(svgEl("title", {}, row.design));
    const choose = () => {
      byId("graph-select").value = row.design;
      showGraph(row.design);
    };
    point.addEventListener("click", choose);
    point.addEventListener("keydown", event => {
      if (event.key === "Enter" || event.key === " ") { event.preventDefault(); choose(); }
    });
    svg.append(point);
  }
}
function showGraph(name) {
  const row = data.graph_stats.find(r => r.design === name);
  const root = byId("graph-stats");
  root.replaceChildren();
  for (const [label, value] of [
    ["節點數", row.num_nodes.toLocaleString("en-US")],
    ["最大深度", row.max_depth],
    ["最長路徑反相比例", (row.crit_path_inv_ratio * 100).toFixed(1) + "%"]
  ]) {
    const card = el("div");
    card.append(el("span", "", label), el("b", "", value));
    root.append(card);
  }
  document.querySelectorAll("#scatter .point").forEach(point => {
    point.classList.toggle("selected", point.dataset.design === name);
  });
}

const figures = [
  ["fig1_scale_inversion_gap.png", "圖 1 · 電路規模與反相邊比例", "graph_stats.csv"],
  ["fig2_critical_path_inversion.png", "圖 2 · 最長路徑與全圖反相比例", "graph_stats.csv"],
  ["fig3_ablation_overview.png", "圖 3 · 模型消融比較", "ablation_summary.csv"],
  ["fig4_shuffle_placebo_distributions.png", "圖 4 · 打亂安慰劑對照", "shuffle_runs.csv、shuffle_summary.csv"],
  ["fig5_set2_error_attribution.png", "圖 5 · 逐電路誤差與特徵敏感度", "set2_design_comparison.csv、set2_perm_importance.csv"]
];
for (const [file, caption, source] of figures) {
  const link = el("a");
  link.href = "assets/figures/" + file;
  link.target = "_blank";
  link.rel = "noopener";
  const img = el("img");
  img.src = link.href;
  img.alt = caption;
  img.loading = "lazy";
  link.append(img, el("span", "", caption + " · 本專題繪製，來源 " + source));
  byId("gallery").append(link);
}

for (const name of ["ablation_summary.csv", "ablation_seeds.csv", "graph_stats.csv",
  "hyperparam_comparison.csv", "set2_design_comparison.csv", "set2_perm_importance.csv",
  "shuffle_summary.csv", "shuffle_runs.csv", "structure_response_test.json",
  "structure_response_neighbors.csv", "run_metadata.json"]) {
  const link = el("a", "", name);
  link.href = "assets/data/" + name;
  link.download = name;
  byId("downloads").append(link);
}

for (const row of [...data.set2_design_comparison].sort((a, b) => a.design.localeCompare(b.design))) {
  const option = el("option", "", row.design);
  option.value = row.design;
  byId("design-select").append(option);
}
byId("design-select").addEventListener("change", event => showDesign(event.target.value));
byId("shuffle-select").addEventListener("change", event => showShuffle(event.target.value));
document.querySelectorAll("[data-scenario]").forEach(button => {
  button.addEventListener("click", () => showScenario(button.dataset.scenario));
});
byId("inversion-toggle").addEventListener("click", event => {
  const open = event.currentTarget.getAttribute("aria-pressed") !== "true";
  event.currentTarget.setAttribute("aria-pressed", String(open));
  event.currentTarget.textContent = open ? "收合反相邊說明" : "查看反相邊說明";
  byId("inversion-note").hidden = !open;
  document.querySelector(".hero-art").classList.toggle("highlight-inversion", open);
});
byId("ai-info").textContent = projectInfo.ai;
for (const row of [...data.graph_stats].sort((a, b) => a.design.localeCompare(b.design))) {
  const option = el("option", "", row.design);
  option.value = row.design;
  byId("graph-select").append(option);
}
byId("graph-select").addEventListener("change", event => showGraph(event.target.value));
drawScatter();
showGraph(byId("graph-select").value);
showScenario("s1");
showDesign(byId("design-select").value);
showShuffle("set1");
