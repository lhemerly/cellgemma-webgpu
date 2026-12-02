/**
 * Pure SVG Interactive Charts for CellGemma Perturbation Lab:
 *  1. Ranked LFC / Volcano-style Scatter Plot
 *  2. Top Up vs Down DEGs Diverging Bar Chart
 *  3. Run-vs-Run Comparison Diff & Dose-Response Curve
 */

const NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, textContent = null) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  if (textContent !== null) node.textContent = textContent;
  return node;
}

/**
 * Render Ranked LFC / Volcano-style scatter plot.
 */
export function renderVolcanoScatter(container, decodedGenes, tooltipEl) {
  container.innerHTML = "";
  if (!decodedGenes || decodedGenes.length === 0) {
    container.innerHTML = `<div class="chart-empty">Run an experiment to plot Ranked LFC / Volcano scatter.</div>`;
    return;
  }

  const W = 540;
  const H = 260;
  const pad = { top: 20, right: 20, bottom: 36, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const points = decodedGenes.map((d, idx) => {
    const lfc = Number(d.predictedLfc ?? (d.predictedExpr - d.baselineExpr) ?? 0);
    // Pseudo-significance score from inverse rank (1 = highest)
    const invRankScore = Math.max(0.2, Math.log10((decodedGenes.length + 2) / Math.max(1, d.rank || idx + 1)) * 2.2);
    return { ...d, lfc, score: invRankScore };
  });

  const maxAbsLfc = Math.max(1.0, ...points.map((p) => Math.abs(p.lfc)));
  const maxScore = Math.max(2.0, ...points.map((p) => p.score));

  const xOf = (lfc) => pad.left + ((lfc + maxAbsLfc) / (2 * maxAbsLfc)) * plotW;
  const yOf = (score) => pad.top + plotH - (score / maxScore) * plotH;

  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });

  // Grid lines
  for (let i = -2; i <= 2; i++) {
    const gx = xOf((i / 2) * maxAbsLfc);
    svg.appendChild(el("line", {
      x1: gx, y1: pad.top, x2: gx, y2: pad.top + plotH,
      stroke: i === 0 ? "#475569" : "#1e293b",
      "stroke-dasharray": i === 0 ? "4 3" : "none",
      "stroke-width": 1,
    }));
  }
  for (let i = 0; i <= 4; i++) {
    const gy = pad.top + (i / 4) * plotH;
    svg.appendChild(el("line", {
      x1: pad.left, y1: gy, x2: pad.left + plotW, y2: gy,
      stroke: "#1e293b", "stroke-width": 1,
    }));
  }

  // Axis labels
  svg.appendChild(el("text", {
    x: pad.left + plotW / 2, y: H - 6, "text-anchor": "middle",
    fill: "#94a3b8", "font-size": 11,
  }, "Predicted Log Fold Change (LFC)"));

  svg.appendChild(el("text", {
    x: 14, y: pad.top + plotH / 2, "text-anchor": "middle",
    transform: `rotate(-90 14 ${pad.top + plotH / 2})`,
    fill: "#94a3b8", "font-size": 11,
  }, "Rank Score (-log10 rank)"));

  // X ticks
  [-maxAbsLfc, 0, maxAbsLfc].forEach((val) => {
    svg.appendChild(el("text", {
      x: xOf(val), y: pad.top + plotH + 15, "text-anchor": "middle",
      fill: "#64748b", "font-size": 10, "font-family": "monospace",
    }, val.toFixed(2)));
  });

  // Scatter dots
  points.forEach((p) => {
    const cx = xOf(p.lfc);
    const cy = yOf(p.score);
    const isUp = p.sign === "+" || p.lfc >= 0;
    const color = isUp ? "#10b981" : "#f43f5e";
    const circle = el("circle", {
      cx: cx.toFixed(1),
      cy: cy.toFixed(1),
      r: p.rank <= 5 ? 5 : 3.5,
      fill: color,
      "fill-opacity": 0.85,
      stroke: "#0f172a",
      "stroke-width": 1,
      style: "cursor:pointer",
    });

    circle.addEventListener("mouseenter", (ev) => {
      if (!tooltipEl) return;
      tooltipEl.hidden = false;
      tooltipEl.innerHTML = `<strong>${p.sign}${p.gene}</strong> (Rank #${p.rank})<br/>LFC: <code>${p.lfc >= 0 ? "+" : ""}${p.lfc.toFixed(3)}</code><br/>Pred: <code>${Number(p.predictedExpr).toFixed(3)}</code> | Base: <code>${Number(p.baselineExpr).toFixed(3)}</code>`;
      tooltipEl.style.left = `${ev.clientX + 12}px`;
      tooltipEl.style.top = `${ev.clientY - 12}px`;
    });
    circle.addEventListener("mouseleave", () => {
      if (tooltipEl) tooltipEl.hidden = true;
    });
    svg.appendChild(circle);

    // Label top 5 up & down
    if (p.rank <= 4) {
      svg.appendChild(el("text", {
        x: (cx + (isUp ? 6 : -6)).toFixed(1),
        y: (cy + 3).toFixed(1),
        "text-anchor": isUp ? "start" : "end",
        fill: "#e2e8f0",
        "font-size": 9.5,
        "font-family": "monospace",
      }, p.gene));
    }
  });

  container.appendChild(svg);
}

/**
 * Render Top Up vs Down DEGs Diverging Bar Chart.
 */
export function renderDivergingBarChart(container, decodedGenes, topN = 10) {
  container.innerHTML = "";
  if (!decodedGenes || decodedGenes.length === 0) {
    container.innerHTML = `<div class="chart-empty">No DEGs decoded yet.</div>`;
    return;
  }

  const ups = decodedGenes.filter((d) => d.sign === "+").slice(0, topN);
  const downs = decodedGenes.filter((d) => d.sign === "-").slice(0, topN);
  const rows = [...ups, ...downs.reverse()];

  const rowH = 20;
  const W = 540;
  const pad = { top: 14, right: 48, bottom: 22, left: 78 };
  const H = Math.max(160, pad.top + pad.bottom + rows.length * rowH);
  const plotW = W - pad.left - pad.right;
  const midX = pad.left + plotW / 2;

  const maxAbs = Math.max(0.5, ...rows.map((r) => Math.abs(Number(r.predictedLfc ?? 0))));
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });

  svg.appendChild(el("line", {
    x1: midX, y1: pad.top, x2: midX, y2: H - pad.bottom,
    stroke: "#475569", "stroke-width": 1.2,
  }));

  rows.forEach((r, idx) => {
    const y = pad.top + idx * rowH;
    const lfc = Number(r.predictedLfc ?? 0);
    const barW = (Math.abs(lfc) / maxAbs) * (plotW / 2 - 8);
    const isUp = r.sign === "+" || lfc >= 0;
    const bx = isUp ? midX : midX - barW;

    svg.appendChild(el("text", {
      x: pad.left - 8, y: y + 13, "text-anchor": "end",
      fill: "#cbd5e1", "font-size": 10.5, "font-family": "monospace",
    }, `${r.sign}${r.gene}`));

    svg.appendChild(el("rect", {
      x: bx.toFixed(1), y: y + 3, width: Math.max(2, barW).toFixed(1), height: 13, rx: 2.5,
      fill: isUp ? "#10b981" : "#f43f5e", "fill-opacity": 0.85,
    }));

    svg.appendChild(el("text", {
      x: (isUp ? bx + barW + 5 : bx - 5).toFixed(1),
      y: y + 13,
      "text-anchor": isUp ? "start" : "end",
      fill: "#94a3b8", "font-size": 9.5, "font-family": "monospace",
    }, `${lfc >= 0 ? "+" : ""}${lfc.toFixed(2)}`));
  });

  container.appendChild(svg);
}

/**
 * Render Run-vs-Run Comparison (LFC scatter or Dose-Response curve).
 */
export function renderRunComparison(container, runA, runB) {
  container.innerHTML = "";
  if (!runA || !runB) {
    container.innerHTML = `<div class="chart-empty">Select two runs in Run History to compare side-by-side.</div>`;
    return;
  }

  const mapA = new Map(runA.decoded.map((d) => [d.gene, d]));
  const mapB = new Map(runB.decoded.map((d) => [d.gene, d]));
  const shared = [];
  for (const [gene, a] of mapA.entries()) {
    if (mapB.has(gene)) {
      shared.push({ gene, lfcA: a.predictedLfc, lfcB: mapB.get(gene).predictedLfc });
    }
  }

  const setA = new Set(runA.decoded.map((d) => d.gene));
  const setB = new Set(runB.decoded.map((d) => d.gene));
  const unionSize = new Set([...setA, ...setB]).size || 1;
  const jaccard = ((shared.length / unionSize) * 100).toFixed(1);

  const summary = document.createElement("div");
  summary.className = "compare-summary";
  summary.innerHTML = `
    <span><strong>Run A:</strong> ${runA.label} (${runA.decoded.length} DEGs)</span>
    <span><strong>Run B:</strong> ${runB.label} (${runB.decoded.length} DEGs)</span>
    <span><strong>Overlap:</strong> ${shared.length} genes (Jaccard ${jaccard}%)</span>
  `;
  container.appendChild(summary);

  const W = 540;
  const H = 220;
  const pad = { top: 18, right: 20, bottom: 34, left: 48 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const maxAbs = Math.max(
    1.0,
    ...shared.map((s) => Math.max(Math.abs(s.lfcA), Math.abs(s.lfcB)))
  );

  const xOf = (v) => pad.left + ((v + maxAbs) / (2 * maxAbs)) * plotW;
  const yOf = (v) => pad.top + plotH - ((v + maxAbs) / (2 * maxAbs)) * plotH;

  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart-svg" });
  svg.appendChild(el("line", {
    x1: xOf(-maxAbs), y1: yOf(-maxAbs), x2: xOf(maxAbs), y2: yOf(maxAbs),
    stroke: "#334155", "stroke-dasharray": "4 3", "stroke-width": 1,
  }));
  svg.appendChild(el("line", {
    x1: xOf(0), y1: pad.top, x2: xOf(0), y2: pad.top + plotH,
    stroke: "#1e293b", "stroke-width": 1,
  }));
  svg.appendChild(el("line", {
    x1: pad.left, y1: yOf(0), x2: pad.left + plotW, y2: yOf(0),
    stroke: "#1e293b", "stroke-width": 1,
  }));

  svg.appendChild(el("text", {
    x: pad.left + plotW / 2, y: H - 6, "text-anchor": "middle",
    fill: "#94a3b8", "font-size": 10.5,
  }, `Run A LFC (${runA.label})`));

  svg.appendChild(el("text", {
    x: 14, y: pad.top + plotH / 2, "text-anchor": "middle",
    transform: `rotate(-90 14 ${pad.top + plotH / 2})`,
    fill: "#94a3b8", "font-size": 10.5,
  }, `Run B LFC (${runB.label})`));

  shared.forEach((s) => {
    const cx = xOf(s.lfcA);
    const cy = yOf(s.lfcB);
    const concordant = (s.lfcA >= 0 && s.lfcB >= 0) || (s.lfcA < 0 && s.lfcB < 0);
    svg.appendChild(el("circle", {
      cx: cx.toFixed(1), cy: cy.toFixed(1), r: 4,
      fill: concordant ? "#38bdf8" : "#f59e0b", "fill-opacity": 0.85,
    }));
    svg.appendChild(el("text", {
      x: (cx + 5).toFixed(1), y: (cy + 3).toFixed(1),
      fill: "#cbd5e1", "font-size": 9, "font-family": "monospace",
    }, s.gene));
  });

  container.appendChild(svg);
}
