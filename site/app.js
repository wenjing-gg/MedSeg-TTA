(async function bootstrap() {
  const state = {
    data: null,
    view: "modalities",
    modality: "RFP",
    sortBy: "dice"
  };

  const paradigmOrder = [
    "input_level_transformation",
    "feature_level_alignment",
    "output_level_regularization",
    "prior_estimation"
  ];
  const viewIds = new Set(["overview", "modalities"]);
  const modalityMetricLabels = {
    dice: "Dice ↑",
    hd95: "HD95 ↓",
    ji: "JI ↑",
    sen: "Sen ↑",
    ppv: "PPV ↑"
  };
  try {
    const response = await fetch(document.getElementById("data-link").href);
    if (!response.ok) {
      throw new Error("Unable to load leaderboard.json");
    }

    state.data = await response.json();
    initializeStaticContent(state);
    bindViewTabs(state);
    bindJumpLinks(state);
    syncViewWithHash(state);
    renderAll(state);
    if (window.location.hash === "#" + state.view) {
      document.getElementById(state.view).scrollIntoView({ behavior: "instant" });
    }
  } catch (error) {
    renderError(error);
  }

  function renderError(error) {
    const main = document.querySelector(".page");
    main.innerHTML = `
      <section class="band">
        <h1 class="hero__title">Could not load benchmark data.</h1>
        <p class="hero__lede">${escapeHtml(String(error.message || error))}</p>
      </section>
    `;
  }

  function initializeStaticContent(stateRef) {
    const { data } = stateRef;
    document.title = data.meta.title;
    document.getElementById("hero-lede").textContent = data.meta.subtitle;
    document.getElementById("footer-updated").textContent = `Updated ${data.meta.updated} · Revised benchmark, Tables 4–11`;

    const stats = [
      { value: Object.keys(data.modalityLeaderboards).length, label: "Modalities" },
      { value: paradigmOrder.length, label: "Paradigms" },
      { value: Object.keys(data.methods).length, label: "Methods" }
    ];

    document.getElementById("hero-stats").innerHTML = stats
      .map(
        (stat) => `
          <div class="stat-chip">
            <span class="stat-chip__value mono">${stat.value}</span>
            <span class="stat-chip__label">${stat.label}</span>
          </div>
        `
      )
      .join("");

  }

  function bindViewTabs(stateRef) {
    document.querySelectorAll(".view-tabs__button").forEach((button) => {
      button.addEventListener("click", () => {
        stateRef.view = button.dataset.view;
        updateViewTabs(stateRef);
        updateHash(stateRef.view);
      });
    });
    updateViewTabs(stateRef);
  }

  function bindJumpLinks(stateRef) {
    document.querySelectorAll("[data-view-link]").forEach((link) => {
      link.addEventListener("click", () => {
        const targetView = link.dataset.viewLink;
        if (!viewIds.has(targetView)) {
          return;
        }
        stateRef.view = targetView;
        updateViewTabs(stateRef);
      });
    });

    window.addEventListener("hashchange", () => {
      syncViewWithHash(stateRef);
    });
  }

  function syncViewWithHash(stateRef) {
    const hash = window.location.hash.replace(/^#/, "");
    if (!viewIds.has(hash)) {
      return;
    }
    stateRef.view = hash;
    updateViewTabs(stateRef);
  }

  function updateHash(view) {
    if (window.location.hash.replace(/^#/, "") === view) {
      return;
    }
    window.history.replaceState(null, "", `#${view}`);
  }

  function updateViewTabs(stateRef) {
    document.querySelectorAll(".view-tabs__button").forEach((button) => {
      const active = button.dataset.view === stateRef.view;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-selected", active ? "true" : "false");
    });

    document.querySelectorAll(".view-section").forEach((section) => {
      section.classList.toggle("is-hidden", section.id !== stateRef.view);
    });
  }

  function renderAll(stateRef) {
    renderOverview(stateRef);
    renderModalityExplorer(stateRef);
  }

  function renderOverview(stateRef) {
    const container = document.getElementById("overview");
    const grouped = groupBy(stateRef.data.paradigmOverview, "domainShift");

    container.innerHTML = `
      <div class="section-head">
        <div>
          <h2 class="section-title">Paradigm rankings</h2>
          <p class="section-text">Each score averages the five methods in its paradigm. MRI weights ET, TC and WT equally. A relative drop in Dice of at least 10% before adaptation defines a strong shift.</p>
        </div>
      </div>
      <div class="overview-grid">
        ${buildOverviewTable("Strong", grouped.Strong || [], stateRef.data)}
        ${buildOverviewTable("Mild", grouped.Mild || [], stateRef.data)}
      </div>
    `;
  }

  function buildOverviewTable(groupTitle, rows, data) {
    return `
      <div class="table-block">
        <h3 class="table-block__title">${groupTitle} domain shift</h3>
        <div class="table-shell">
          <table class="paper-table overview-table">
            <thead>
              <tr>
                <th rowspan="2">Modality</th>
                <th colspan="2">Source → Target (no TTA)</th>
                ${paradigmOrder
                  .map((key) => `<th colspan="2">${data.paradigms[key].symbol} ${data.paradigms[key].shortLabel}</th>`)
                  .join("")}
              </tr>
              <tr>
                <th>Dice ↑</th>
                <th>HD95 ↓</th>
                ${paradigmOrder.map(() => "<th>Dice ↑</th><th>HD95 ↓</th>").join("")}
              </tr>
            </thead>
            <tbody>
              ${rows
                .map((row) => {
                  const diceRanks = rankMap(
                    paradigmOrder.map((key) => ({ id: key, value: row.scores[key].dice })),
                    "value",
                    true,
                    "id"
                  );
                  const hd95Ranks = rankMap(
                    paradigmOrder.map((key) => ({ id: key, value: row.scores[key].hd95 })),
                    "value",
                    false,
                    "id"
                  );

                  return `
                    <tr>
                      <th>${row.modality}<span class="shift-value">−${data.modalityLeaderboards[row.modality].diceDropPercent.toFixed(1)}%</span></th>
                      <td class="metric-cell">${stackTransition(row.crossDomain.dice.intra, row.crossDomain.dice.target, "dice")}</td>
                      <td class="metric-cell">${stackTransition(row.crossDomain.hd95.intra, row.crossDomain.hd95.target, "hd95")}</td>
                      ${paradigmOrder
                        .map((key) => {
                          const score = row.scores[key];
                          return `
                            <td class="metric-cell mono ${rankClass(diceRanks[key])}">${formatMetric(score.dice, "dice")}</td>
                            <td class="metric-cell mono ${rankClass(hd95Ranks[key])}">${formatMetric(score.hd95, "hd95")}</td>
                          `;
                        })
                        .join("")}
                    </tr>
                  `;
                })
                .join("")}
            </tbody>
          </table>
        </div>
      </div>
    `;
  }

  function getMetricValue(metrics, metric, modality, region) {
    const value = metrics[metric];
    if (value === undefined) {
      return undefined;
    }
    return modality.regional ? value[region] : value;
  }

  function getMetricStd(metrics, metric, modality, region) {
    const std = metrics.std && metrics.std[metric];
    if (std === undefined) {
      return undefined;
    }
    return modality.regional ? std[region] : std;
  }

  function metricExistsForModality(modality, metric, region) {
    if (modality.regional && !region) {
      return modality.regions.some((regionKey) => metricExistsForModality(modality, metric, regionKey));
    }
    if (getMetricValue(modality.baseline.intra, metric, modality, region) !== undefined) {
      return true;
    }
    return Object.values(modality.methods).some((metrics) => getMetricValue(metrics, metric, modality, region) !== undefined);
  }

  function metricCell(metrics, metric, modality, region, className = "") {
    const value = getMetricValue(metrics, metric, modality, region);
    if (value === undefined) {
      return `<td class="metric-cell mono ${className}">—</td>`;
    }
    const std = getMetricStd(metrics, metric, modality, region);
    const formatted = formatMetric(value, metric);
    const text = std === undefined ? formatted : `${formatted}<span class="metric-std">±${formatMetric(std, metric)}</span>`;
    return `<td class="metric-cell mono ${className}">${text}</td>`;
  }

  function getRegionalAverage(metrics, metric, modality) {
    if (!modality.regional) {
      return getMetricValue(metrics, metric, modality, "WT");
    }
    const values = modality.regions
      .map((region) => getMetricValue(metrics, metric, modality, region))
      .filter((value) => value !== undefined);
    if (!values.length) {
      return undefined;
    }
    return values.reduce((sum, value) => sum + value, 0) / values.length;
  }

  function getSortValue(metrics, metric, modality) {
    return modality.regional ? getRegionalAverage(metrics, metric, modality) : getMetricValue(metrics, metric, modality, "WT");
  }

  function renderModalityExplorer(stateRef) {
    const { data } = stateRef;
    const modalityKeys = Object.keys(data.modalityLeaderboards);
    const datasetSelector = document.getElementById("dataset-selector");
    const sortTabs = document.getElementById("sort-tabs");

    datasetSelector.innerHTML = modalityKeys
      .map((key) => {
        return `
          <button type="button" class="dataset-card ${stateRef.modality === key ? "is-active" : ""}" data-modality="${key}" aria-pressed="${stateRef.modality === key ? "true" : "false"}">
            <span class="dataset-card__modality">${key}</span>
          </button>
        `;
      })
      .join("");

    datasetSelector.querySelectorAll("[data-modality]").forEach((button) => {
      button.addEventListener("click", () => {
        stateRef.modality = button.dataset.modality;
        renderModalityExplorer(stateRef);
      });
    });

    sortTabs.innerHTML = `
      <button type="button" class="segmented__button ${stateRef.sortBy === "dice" ? "is-active" : ""}" aria-pressed="${stateRef.sortBy === "dice"}" data-sort="dice">Sort by Dice</button>
      <button type="button" class="segmented__button ${stateRef.sortBy === "hd95" ? "is-active" : ""}" aria-pressed="${stateRef.sortBy === "hd95"}" data-sort="hd95">Sort by HD95</button>
    `;
    sortTabs.querySelectorAll("[data-sort]").forEach((button) => {
      button.addEventListener("click", () => {
        stateRef.sortBy = button.dataset.sort;
        renderModalityExplorer(stateRef);
      });
    });

    const container = document.getElementById("modalities");
    if (!container.querySelector(".section-head")) {
      container.insertAdjacentHTML(
        "afterbegin",
        `
          <div class="section-head">
            <div>
              <h2 class="section-title">Dataset rankings</h2>
            </div>
          </div>
        `
      );
    }

    const selectedKey = data.modalityLeaderboards[stateRef.modality] ? stateRef.modality : modalityKeys[0];
    stateRef.modality = selectedKey;
    document.getElementById("dataset-detail").innerHTML = renderDatasetSection(stateRef, selectedKey, data.modalityLeaderboards[selectedKey]);
  }

  function datasetHeader(key, modality) {
    const { source, target, task, dimension, targetSize, domainShift, diceDropPercent, regional } = modality;
    return `
      <div class="dataset-section__head">
        <div>
          <h3 class="table-block__title">${key} · ${task}</h3>
          <p class="section-text">${dimension} · ${source} → ${target} (${targetSize}) · ${domainShift} shift (−${diceDropPercent.toFixed(1)}% Dice)</p>
          ${regional ? '<p class="table-footnote">Sorted by the mean across ET, TC and WT. Each region is highlighted separately.</p>' : ""}
        </div>
      </div>
    `;
  }

  function renderDatasetSection(stateRef, modalityKey, modality) {
    if (modality.regional) {
      return renderRegionalDatasetSection(stateRef, modalityKey, modality);
    }
    const data = stateRef.data;
    const region = "WT";
    const rows = Object.entries(modality.methods).map(([method, metrics]) => ({ method, metrics }));
    rows.sort((left, right) => {
      const leftValue = getSortValue(left.metrics, stateRef.sortBy, modality);
      const rightValue = getSortValue(right.metrics, stateRef.sortBy, modality);
      if (leftValue === undefined || rightValue === undefined) {
        return left.method.localeCompare(right.method);
      }
      return stateRef.sortBy === "dice" ? rightValue - leftValue : leftValue - rightValue;
    });

    const metricKeys = ["dice", "hd95", "ji", "sen", "ppv"].filter((metric) => metricExistsForModality(modality, metric, region));
    const rankMaps = Object.fromEntries(
      metricKeys.map((metric) => [
        metric,
        rankMap(
          rows
            .map((row) => ({ method: row.method, value: getMetricValue(row.metrics, metric, modality, region) }))
            .filter((row) => row.value !== undefined),
          "value",
          metric !== "hd95"
        )
      ])
    );
    const targetDice = getMetricValue(modality.baseline.target, "dice", modality, region);

    return `
      <section class="dataset-section" id="dataset-${modalityKey}">
        ${datasetHeader(modalityKey, modality)}
        <div class="table-shell">
          <table class="paper-table paper-table--metrics">
            <thead>
              <tr>
                <th>Method</th>
                <th>Paradigm</th>
                ${metricKeys.map((metric) => `<th>${modalityMetricLabels[metric]}</th>`).join("")}
              </tr>
            </thead>
            <tbody>
              <tr class="group-divider">
                <th>Source domain</th>
                <td>Source baseline</td>
                ${metricKeys.map((metric) => metricCell(modality.baseline.intra, metric, modality, region)).join("")}
              </tr>
              <tr>
                <th>Target (no TTA)</th>
                <td>Target baseline</td>
                ${metricKeys.map((metric) => metricCell(modality.baseline.target, metric, modality, region)).join("")}
              </tr>
              ${rows
                .map((row) => {
                  const metadata = data.methods[row.method];
                  const dice = getMetricValue(row.metrics, "dice", modality, region);
                  const belowTarget = targetDice !== undefined && dice !== undefined && dice < targetDice;
                  const paradigm = data.paradigms[metadata.paradigm];
                  return `
                    <tr class="${belowTarget ? "below-target" : ""}">
                      <td>${methodLabel(row.method, metadata)}</td>
                      <td>${paradigm.label}</td>
                      ${metricKeys.map((metric) => metricCell(row.metrics, metric, modality, region, rankClass(rankMaps[metric][row.method]))).join("")}
                    </tr>
                  `;
                })
                .join("")}
            </tbody>
          </table>
        </div>
      </section>
    `;
  }

  function renderRegionalDatasetSection(stateRef, modalityKey, modality) {
    const data = stateRef.data;
    const rows = Object.entries(modality.methods).map(([method, metrics]) => ({ method, metrics }));
    rows.sort((left, right) => {
      const leftValue = getSortValue(left.metrics, stateRef.sortBy, modality);
      const rightValue = getSortValue(right.metrics, stateRef.sortBy, modality);
      if (leftValue === undefined || rightValue === undefined) {
        return left.method.localeCompare(right.method);
      }
      return stateRef.sortBy === "dice" ? rightValue - leftValue : leftValue - rightValue;
    });

    const metricKeys = ["dice", "hd95", "sen", "ppv"].filter((metric) => metricExistsForModality(modality, metric));
    const rankMaps = {};
    metricKeys.forEach((metric) => {
      modality.regions.forEach((region) => {
        rankMaps[`${metric}-${region}`] = rankMap(
          rows
            .map((row) => ({ method: row.method, value: getMetricValue(row.metrics, metric, modality, region) }))
            .filter((row) => row.value !== undefined),
          "value",
          metric !== "hd95"
        );
      });
    });

    const targetDice = getRegionalAverage(modality.baseline.target, "dice", modality);

    return `
      <section class="dataset-section" id="dataset-${modalityKey}">
        ${datasetHeader(modalityKey, modality)}
        <div class="table-shell">
          <table class="paper-table paper-table--metrics paper-table--regional">
            <thead>
              <tr>
                <th rowspan="2">Method</th>
                <th rowspan="2">Paradigm</th>
                ${modality.regions.map((region) => `<th colspan="${metricKeys.length}">${region}</th>`).join("")}
              </tr>
              <tr>
                ${modality.regions
                  .map((region) => metricKeys.map((metric) => `<th>${region} ${modalityMetricLabels[metric]}</th>`).join(""))
                  .join("")}
              </tr>
            </thead>
            <tbody>
              <tr class="group-divider">
                <th>Source domain</th>
                <td>Source baseline</td>
                ${modality.regions.map((region) => metricKeys.map((metric) => metricCell(modality.baseline.intra, metric, modality, region)).join("")).join("")}
              </tr>
              <tr>
                <th>Target (no TTA)</th>
                <td>Target baseline</td>
                ${modality.regions.map((region) => metricKeys.map((metric) => metricCell(modality.baseline.target, metric, modality, region)).join("")).join("")}
              </tr>
              ${rows
                .map((row) => {
                  const metadata = data.methods[row.method];
                  const dice = getRegionalAverage(row.metrics, "dice", modality);
                  const belowTarget = targetDice !== undefined && dice !== undefined && dice < targetDice;
                  const paradigm = data.paradigms[metadata.paradigm];
                  return `
                    <tr class="${belowTarget ? "below-target" : ""}">
                      <td>${methodLabel(row.method, metadata)}</td>
                      <td>${paradigm.label}</td>
                      ${modality.regions
                        .map((region) =>
                          metricKeys
                            .map((metric) => metricCell(row.metrics, metric, modality, region, rankClass(rankMaps[`${metric}-${region}`][row.method])))
                            .join("")
                        )
                        .join("")}
                    </tr>
                  `;
                })
                .join("")}
            </tbody>
          </table>
        </div>
      </section>
    `;
  }

  function stackTransition(sourceValue, targetValue, metric) {
    return `
      <div class="metric-stack">
        <span class="metric-stack__line mono">${formatMetric(sourceValue, metric)}</span>
        <span class="metric-stack__line"><span class="arrow">↓</span></span>
        <span class="metric-stack__line mono">${formatMetric(targetValue, metric)}</span>
      </div>
    `;
  }

  function methodLabel(methodName, metadata) {
    const paradigm = state.data.paradigms[metadata.paradigm];
    return `
      <div class="method-label">
        <span class="method-label__symbol" style="color:${paradigm.color}">${paradigm.symbol}</span>
        <div class="method-label__text">
          <a class="method-label__name" href="${state.data.meta.repositoryUrl}/tree/main/${metadata.codePath}" target="_blank" rel="noreferrer">${escapeHtml(methodName)}</a>
          <a class="method-label__meta" href="${escapeHtml(metadata.paperUrl)}" target="_blank" rel="noreferrer">${escapeHtml(metadata.venue)} ${escapeHtml(metadata.ref)}</a>
          <span class="method-label__paradigm">${paradigm.shortLabel}</span>
        </div>
      </div>
    `;
  }

  function rankMap(rows, key, higherIsBetter, idKey) {
    const resolvedIdKey = idKey || "method";
    const sorted = [...rows].sort((left, right) => {
      const a = left[key];
      const b = right[key];
      return higherIsBetter ? b - a : a - b;
    });
    const map = {};
    let rank;
    sorted.forEach((row, index) => {
      if (index === 0 || row[key] !== sorted[index - 1][key]) {
        rank = index + 1;
      }
      map[row[resolvedIdKey]] = rank;
    });
    return map;
  }

  function rankClass(rank) {
    if (rank === 1) return "rank-1";
    if (rank === 2) return "rank-2";
    if (rank === 3) return "rank-3";
    return "";
  }

  function groupBy(rows, key) {
    return rows.reduce((accumulator, row) => {
      const bucket = row[key];
      if (!accumulator[bucket]) {
        accumulator[bucket] = [];
      }
      accumulator[bucket].push(row);
      return accumulator;
    }, {});
  }

  function formatMetric(value, metric) {
    if (metric !== "hd95") {
      return Number(value).toFixed(4);
    }
    return Number(value).toFixed(2);
  }

  function escapeHtml(value) {
    return value
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;")
      .replaceAll("'", "&#39;");
  }
})();
