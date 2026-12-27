"use strict";

const $ = id => document.getElementById(id);
const icon = name => '<svg class="icon" aria-hidden="true"><use href="./assets/icons.svg#' + name + '"></use></svg>';
const narrow = window.matchMedia("(max-width: 1250px)");
const metrics = { dice: "Dice", hd95: "HD95", ji: "JI", sen: "Sen", ppv: "PPV" };
const modalities = {
  RFP: ["Fundus photography", 7],
  PATH: ["Histopathology", 9],
  DER: ["Dermoscopy", 10],
  CXR: ["Chest X-ray", 11],
  CT: ["Computed tomography", 6],
  MRI: ["Magnetic resonance", 5],
  US: ["Ultrasound", 8]
};
const figures = [
  ["Framework", "framework", 4, "The source model is trained with a common backbone and preprocessing policy, then adapted and evaluated on the target dataset."],
  ["Paradigms", "paradigm", 1, "The four paradigms are input-level transformation, feature-level alignment, output-level regularization and prior estimation."],
  ["Datasets", "dataset", 2, "The seven source and target pairs, sample distributions and preprocessing steps. The inner ring shows source samples and the outer ring shows target samples."],
  ["Distributions", "domain", 3, "Feature distributions for the seven tasks. Red indicates source samples and blue indicates target samples."]
];
const state = { view: "overview", modality: "RFP", region: "all", sort: "dice" };
let data;
let groups;
let csvRows;

const fmt = (n, key) => Number(n).toFixed(key === "hd95" ? 2 : 4);
const direction = key => key === "hd95" ? "↓" : "↑";
const rankClass = rank => rank <= 3 ? "rank-" + rank : "";
const esc = value => String(value).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");

function rankMap(values, key) {
  const ordered = values.slice().sort((a, b) => key === "hd95" ? a - b : b - a);
  return values.map(value => ordered.indexOf(value) + 1);
}

function score(row, key, region) {
  const value = row[key];
  if (typeof value === "number") return value;
  if (region !== "all") return value[region];
  const parts = Object.values(value);
  return parts.reduce((sum, v) => sum + Math.round(v * 10000), 0) / (10000 * parts.length);
}

function legend(paradigms = false) {
  return `<div class="legend" aria-label="Rank key">
    <span><i class="rank-1"></i>1st</span>
    <span><i class="rank-2"></i>2nd</span>
    <span><i class="rank-3"></i>3rd</span>
    ${paradigms ? "" : '<span><i class="down"></i>Below target Dice</span>'}
  </div>`;
}

function modalityButtons() {
  $("dataset-selector").innerHTML = Object.keys(data.modalityLeaderboards).map(key =>
    `<button type="button" data-modality="${key}" aria-pressed="${state.modality === key}" title="${modalities[key][0]}" aria-label="${key} ${modalities[key][0]}">
      <b>${key}</b><span>${modalities[key][0]}</span>
    </button>`
  ).join("");
}

function datasetHeader(m, keys) {
  const { modality, region } = state;
  const regionSwitch = m.regional ? `<div class="switch" role="group" aria-label="Tumor region">
    ${["all", ...m.regions].map(r => `<button type="button" data-region="${r}" aria-pressed="${r === region}">${r === "all" ? "All regions" : r}</button>`).join("")}
  </div>` : "";
  return `<div class="task">
    <div class="task-meta">
      <h3>${esc(m.task)}</h3>
      <span class="dimension">${m.dimension}</span>
      <span class="transfer">${esc(m.source)} ${icon("arrow-right")} ${esc(m.target)}</span>
      <span>${esc(m.targetSize)}</span>
      <span>${m.domainShift} shift (−${m.diceDropPercent.toFixed(1)}% ${m.regional ? "mean Dice across regions" : "Dice"})</span>
    </div>
    <button class="text-action" type="button" data-sample="${modality}">${icon("photo")}View samples</button>
  </div>
  <div class="table-tools">
    <div class="options">
      <div class="switch sorting" role="group" aria-label="Sort by">
        <span>Rank by</span>
        ${keys.map(key => `<button type="button" data-sort="${key}" aria-pressed="${state.sort === key}">${metrics[key]} ${direction(key)}</button>`).join("")}
      </div>
      ${regionSwitch}
    </div>
    ${legend()}
  </div>
  ${m.regional ? `<p class="regional-note">${region === "all" ? "Ranks and Δ Dice use the mean of ET, TC and WT. Highlights are per region." : "Ranks, highlights and Δ Dice refer to " + { ET: "the enhancing tumor (ET)", TC: "the tumor core (TC)", WT: "the whole tumor (WT)" }[region] + "."}</p>` : ""}`;
}

function methodName(method) {
  const meta = data.methods[method];
  const group = data.paradigms[meta.paradigm];
  return `<div class="method">
    <a class="name" href="${esc(data.meta.repositoryUrl)}/tree/main/${esc(meta.codePath)}" title="Open ${esc(method)} code on GitHub" target="_blank" rel="noreferrer">${esc(method)}</a>
    <a class="venue" href="${esc(meta.paperUrl)}" title="Read the ${esc(method)} paper" target="_blank" rel="noreferrer">${esc(meta.venue)} ${esc(meta.ref)}</a>
    <span class="small-group" title="${esc(group.label)}"><span class="symbol" aria-label="${esc(group.label)}">${group.symbol}</span><span class="small-label">${esc(group.shortLabel)}</span></span>
  </div>`;
}

function metricCell(row, column, rank) {
  const { key, region } = column;
  const mean = fmt(score(row, key, region), key);
  const std = fmt(score(row.std, key, region), key);
  return `<td class="metric ${rankClass(rank)}${column.first ? " first" : ""}">
    ${rank <= 3 ? `<span class="sr">Rank ${rank}: </span>` : ""}<span class="mean">${mean}</span><span class="sd">±${std}</span>
  </td>`;
}

function renderDataset() {
  const { modality, region, sort } = state;
  const m = data.modalityLeaderboards[modality];
  const all = m.regional && region === "all";
  const groupedHeader = all && !narrow.matches;
  const regions = all ? m.regions : [region];
  const keys = Object.keys(metrics).filter(k => k in m.baseline.target);
  const columns = regions.flatMap(r => keys.map((key, i) => ({ key, region: r, first: all && i === 0 })));
  const rows = Object.entries(m.methods).map(([method, values]) => ({ method, values }));
  const ranks = rankMap(rows.map(row => score(row.values, sort, region)), sort);
  rows.forEach((row, i) => { row.rank = ranks[i]; });
  rows.sort((a, b) => a.rank - b.rank);
  columns.forEach(c => {
    c.ranks = rankMap(rows.map(row => score(row.values, c.key, c.region)), c.key);
  });
  const reference = score(m.baseline.target, "dice", region);
  const headings = columns.map(c => {
    const active = c.key === sort;
    const aria = active && !all ? ` aria-sort="${sort === "hd95" ? "ascending" : "descending"}"` : "";
    return `<th scope="col" class="number${active ? " sorted" : ""}${c.first ? " first" : ""}"${aria}>
      <button type="button" data-sort="${c.key}" data-region-key="${c.region}" title="Rank by ${all ? "mean " : ""}${metrics[c.key]}">${all ? `<span class="region-tag">${c.region}</span>` : ""}${metrics[c.key]} ${direction(c.key)}</button>
    </th>`;
  }).join("");
  const leading = `<th scope="col" class="frozen" rowspan="${groupedHeader ? 2 : 1}"><div class="name-head"><span>Rank</span> Method</div></th>
    <th class="group" scope="col" rowspan="${groupedHeader ? 2 : 1}">Paradigm</th>`;
  const deltaHead = `<th class="number delta" scope="col" rowspan="${groupedHeader ? 2 : 1}" title="Dice minus target Dice without adaptation">Δ Dice</th>`;
  const header = groupedHeader
    ? `<tr>${leading}${regions.map(r => `<th class="region first" scope="colgroup" colspan="${keys.length}">${r}</th>`).join("")}${deltaHead}</tr><tr>${headings}</tr>`
    : `<tr>${leading}${headings}${deltaHead}</tr>`;
  const baselines = [["Source domain", m.baseline.intra], ["Target (no TTA)", m.baseline.target]];
  const base = baselines.map(([label, values]) => `<tr>
      <th class="frozen" scope="row">${label}</th><td class="group">Baseline</td>
      ${columns.map(c => metricCell(values, c)).join("")}<td class="delta">-</td>
    </tr>`).join("");
  const entries = rows.map(({ method, rank, values }, i) => {
    const group = data.paradigms[data.methods[method].paradigm];
    const diff = Number((score(values, "dice", region) - reference).toFixed(4));
    const signed = (diff > 0 ? "+" : "") + diff.toFixed(4);
    return `<tr class="${diff < 0 ? "below" : ""}">
      <th class="frozen" scope="row"><div class="method-cell">
        <span class="position ${rankClass(rank)}">${rank}</span>${methodName(method)}
      </div></th>
      <td class="group" title="${esc(group.label)}"><span aria-hidden="true">${group.symbol}</span> ${esc(group.shortLabel)}</td>
      ${columns.map(c => metricCell(values, c, c.ranks[i])).join("")}
      <td class="delta ${diff > 0 ? "gain" : ""}">${signed.replace("-", "−")}</td>
    </tr>`;
  }).join("");

  const table = `<div class="scroll" role="region" aria-label="${modality} rankings" tabindex="0">
      <table class="results${all ? " regional" : ""}">
        <caption class="sr">${modality} segmentation: ranked by ${all ? "mean " : ""}${metrics[sort]}. Ties share a rank.</caption>
        <thead>${header}</thead>
        <tbody class="baselines">${base}</tbody>
        <tbody>${entries}</tbody>
      </table>
    </div>`;
  $("dataset-detail").innerHTML = datasetHeader(m, keys) + table +
    `<p class="footnote">Δ Dice is the difference from the unadapted target Dice. Ties share a rank. Method names link to code, venues to papers.</p>`;
  const valuesFor = values => columns.flatMap(c => [fmt(score(values, c.key, c.region), c.key), fmt(score(values.std, c.key, c.region), c.key)]);
  csvRows = [
    ["Modality", "Rank by " + (all ? "mean " : "") + metrics[sort], "Method", "Paradigm", ...columns.flatMap(c => {
      const label = (m.regional ? c.region + " " : "") + metrics[c.key];
      return [label, label + " SD"];
    }), "Delta Dice"],
    ...baselines.map(([label, values]) => [modality, "", label, "", ...valuesFor(values), ""]),
    ...rows.map(({method, rank, values}) => [modality, rank, method, data.paradigms[data.methods[method].paradigm].label, ...valuesFor(values), fmt(score(values, "dice", region) - reference, "dice")])
  ];
}

function renderParadigms() {
  const keys = ["dice", "hd95"];
  const fields = keys.map(key => `<th scope="col">${metrics[key]} ${direction(key)}</th>`).join("");
  csvRows = [["Shift", "Modality", "Dice drop (%)", ...["Source","Target (no TTA)", ...groups.map(g => data.paradigms[g].label)].flatMap(label => keys.map(k => label + " " + metrics[k]))]];
  const cells = row => {
    const {modality, scores, crossDomain} = row;
    const drop = data.modalityLeaderboards[modality].diceDropPercent.toFixed(1);
    const ranks = keys.map(k => rankMap(groups.map(g => scores[g][k]), k));
    csvRows.push([row.domainShift, modality, drop, ...["intra", "target"].flatMap(side => keys.map(k => fmt(crossDomain[k][side], k))), ...groups.flatMap(g => keys.map(k => fmt(scores[g][k], k)))]);
    return `<tr>
      <th scope="row" class="frozen"><a href="#overview" data-open="${modality}">${modality} ${icon("arrow-up-right")}</a><small>−${drop}%</small></th>
      ${keys.map(k => `<td class="transition"><span>${fmt(crossDomain[k].intra,k)}</span> → ${fmt(crossDomain[k].target,k)}</td>`).join("")}
      ${groups.map((g,i) => keys.map((k,j) => `<td class="${j === 0 ? "first " : ""}${rankClass(ranks[j][i])}"><span class="sr">Rank ${ranks[j][i]}: </span>${fmt(scores[g][k],k)}</td>`).join("")).join("")}
    </tr>`;
  };
  $("paradigms-panel").innerHTML = `<div class="overview-intro">
    <p>Each paradigm averages five methods. MRI gives equal weight to ET, TC and WT. A drop in Dice of 10% or more before adaptation defines a strong shift.</p>${legend(true)}
  </div>` + ["Strong","Mild"].map(shift => `<section class="shift">
    <h3>${shift} domain shift</h3>
    <div class="scroll" role="region" aria-label="${shift} domain shift" tabindex="0">
      <table class="summary">
        <caption class="sr">Paradigm averages for ${shift.toLowerCase()} domain shift</caption>
        <thead>
          <tr><th scope="col" rowspan="2" class="frozen">Modality</th>
            <th colspan="2" scope="colgroup">Source → Target (no TTA)</th>
            ${groups.map(key => `<th scope="colgroup" colspan="2" class="first" title="${esc(data.paradigms[key].label)}">${esc(data.paradigms[key].shortLabel)}</th>`).join("")}
          </tr>
          <tr>${fields.repeat(groups.length + 1)}</tr>
        </thead>
        <tbody>${data.paradigmOverview.filter(row => row.domainShift === shift).map(cells).join("")}</tbody>
      </table>
    </div>
  </section>`).join("");
}

function render() {
  const paradigms = state.view === "paradigms";
  $("overview-panel").hidden = paradigms;
  $("paradigms-panel").hidden = !paradigms;
  $("view-title").textContent = paradigms ? "Paradigm comparisons" : "Overview";
  $("std-label").hidden = paradigms;
  $("csv").title = paradigms ? "Download paradigm scores" : "Download results with standard deviations";
  highlightSection(state.view);
  if (paradigms) {
    renderParadigms();
  } else {
    document.querySelectorAll("[data-modality]").forEach(button => {
      button.setAttribute("aria-pressed", button.dataset.modality === state.modality);
    });
    renderDataset();
  }
}

function highlightSection(active) {
  document.querySelectorAll(".views a").forEach(link => {
    if (link.hash === "#" + active) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  });
}

function selectModality(key) {
  state.modality = key;
  state.region = "all";
  if (!(state.sort in data.modalityLeaderboards[key].baseline.target)) state.sort = "dice";
}

function syncView() {
  const hash = location.hash;
  if (hash === "#figures" || hash === "#results") return;
  state.view = hash === "#paradigms" ? "paradigms" : "overview";
  render();
  if (["#overview", "#modalities", "#paradigms"].includes(hash)) {
    $("results").scrollIntoView({ block: "start" });
  }
}

function exportCSV() {
  const csv = csvRows.map(row => row.map(cell => '"' + String(cell).replaceAll('"', '""') + '"').join(",")).join("\r\n");
  const link = document.createElement("a");
  const view = state.view === "paradigms" ? "paradigms" :
    [state.modality, state.region === "all" ? "" : state.region, state.sort].filter(Boolean).join("-");
  link.download = "MedSeg-TTA-" + view + ".csv";
  link.href = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function showPlate(index) {
  const [title, key, n, caption] = figures[index];
  const src = "./assets/" + key + ".webp";
  document.querySelectorAll("[data-plate]").forEach(button => {
    button.setAttribute("aria-pressed", button.dataset.plate === String(index));
  });
  $("plate").innerHTML = `<button type="button" data-zoom="${index}" aria-label="Enlarge ${title} figure">
      <img src="${src}" alt="${caption}" loading="lazy">${icon("maximize")}
    </button>
    <figcaption><b>Fig. ${n}.</b> ${caption}</figcaption>`;
}

function preview({ sample, zoom }) {
  let src, url, title, label;
  if (sample) {
    const m = data.modalityLeaderboards[sample];
    title = `Fig. ${modalities[sample][1]}. ${m.task}: ${m.source} → ${m.target}`;
    src = url = `./assets/figures/${sample}.png`;
    label = "Open original";
  } else {
    const [name, key, n] = figures[Number(zoom)];
    title = `Fig. ${n}. ${name}`;
    src = key === "framework" || key === "paradigm" ? "./assets/" + key + ".png?v=report-1" : $("plate").querySelector("img").src;
    url = `https://github.com/wenjing-gg/MedSeg-TTA/blob/main/fig/${key}.pdf`;
    label = "Open PDF";
  }
  $("figure-title").textContent = title;
  $("viewer-content").innerHTML = `<img src="${esc(src)}" alt="${esc(title)}">
    <a class="text-action" href="${esc(url)}" target="_blank" rel="noreferrer">${label} ${icon("arrow-up-right")}</a>`;
  $("viewer").showModal();
}

function revealSortedColumn(scroll, previousX, fromHeader) {
  scroll.scrollLeft = previousX;
  if (fromHeader) return;
  const columns = Array.from(scroll.querySelectorAll("th.sorted"));
  const left = scroll.getBoundingClientRect().left + scroll.querySelector("th.frozen").offsetWidth;
  const right = scroll.getBoundingClientRect().right;
  const visible = columns.some(th => {
    const box = th.getBoundingClientRect();
    return box.left >= left && box.right <= right;
  });
  if (!visible) {
    const closest = columns.reduce((a, b) =>
      Math.abs(a.getBoundingClientRect().left - left) < Math.abs(b.getBoundingClientRect().left - left) ? a : b);
    scroll.scrollLeft += closest.getBoundingClientRect().left - left;
  }
}

function setup() {
  const prefersDark = matchMedia("(prefers-color-scheme: dark)");
  const root = document.documentElement;
  root.dataset.theme = prefersDark.matches ? "dark" : "light";
  document.querySelector(".theme").addEventListener("click", () => {
    const dark = root.dataset.theme === "dark";
    root.dataset.theme = dark ? "light" : "dark";
  });
  $("plate-picker").innerHTML = figures.map(([title],i) => `<button type="button" data-plate="${i}">${title}</button>`).join("");
  showPlate(0);
  $("std").addEventListener("change", event => {
    $("results").classList.toggle("hide-sd", !event.target.checked);
  });
  $("csv").addEventListener("click", exportCSV);
  document.addEventListener("click", event => {
    const control = event.target.closest("button, a");
    if (!control) return;
    const opts = control.dataset;
    if (opts.dialog) $(opts.dialog).showModal();
    if (opts.plate !== undefined) showPlate(Number(opts.plate));
    if (opts.zoom !== undefined || opts.sample) preview(opts);
    if (!data) return;
    if (opts.viewLink || opts.open) {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      if (opts.open) selectModality(opts.open);
      if (location.hash !== control.hash) history.pushState(null, "", control.hash);
      syncView();
      if (opts.open) $("results").focus({ preventScroll: true });
    }
    if (opts.modality) {
      selectModality(opts.modality);
      render();
      revealSortedColumn($("dataset-detail").querySelector(".scroll"), 0, false);
    }
    if (opts.sort || opts.region) {
      const scroll = $("dataset-detail").querySelector(".scroll");
      const previousX = scroll.scrollLeft;
      const tag = opts.sort ? "data-sort" : "data-region";
      const block = control.closest("thead") ? "thead" : ".options";
      if (opts.sort) state.sort = opts.sort;
      else state.region = opts.region;
      renderDataset();
      revealSortedColumn($("dataset-detail").querySelector(".scroll"), opts.sort ? previousX : 0, block === "thead");
      const qualifier = opts.regionKey ? `[data-region-key="${opts.regionKey}"]` : "";
      document.querySelector(`${block} [${tag}="${opts.sort || opts.region}"]${qualifier}`)?.focus({preventScroll:true});
    }
  });
}

async function init() {
  setup();
  try {
    const response = await fetch($("data-link").href);
    if (!response.ok) throw new Error("Data unavailable");
    data = await response.json();
    groups = Object.keys(data.paradigms);
    const totals = [Object.keys(data.methods).length, Object.keys(data.modalityLeaderboards).length, groups.length];
    $("stats").querySelectorAll("b").forEach((el, i) => { el.textContent = totals[i]; });
    modalityButtons();
    $("loading").hidden = true;
    $("csv").disabled = false;
    if (location.hash === "#figures" || location.hash === "#results") {
      render();
      $(location.hash.slice(1)).scrollIntoView();
    } else {
      syncView();
    }
    window.addEventListener("hashchange", syncView);
    narrow.addEventListener("change", () => {
      if (state.view === "overview" && state.modality === "MRI" && state.region === "all") renderDataset();
    });
    const observer = new IntersectionObserver(([entry]) => {
      highlightSection(entry.isIntersecting ? "figures" : state.view);
    }, { rootMargin: "0px 0px -35% 0px" });
    observer.observe($("figures"));
  } catch (error) {
    console.error(error);
    data = null;
    $("loading").hidden = false;
    $("loading").innerHTML = 'Unable to load the rankings. <a href="">Try again</a>';
    $("csv").disabled = true;
  }
}

init();
