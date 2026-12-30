// The input contains only past observations at 15:30 in Melbourne, oldest first.
(() => {
  "use strict";
  const n = 15, depth = 16;
  const byId = id => document.getElementById(id);
  const slider = byId("depth");
  const plot = byId("plot");
  const buttons = document.querySelectorAll("#replay button[data-depth]");

  function rank(history, u) {
    // Each strict win counts twice as much as a tie at tau = 1/2.
    let numerator = 1;
    for (const z of history) numerator += (z < u ? 2 : z === u ? 1 : 0);
    return numerator / (2 * (n + 1));
  }

  function replay(scores) {
    if (scores.length !== n * depth ||
        scores.some(z => !Number.isFinite(z) || z <= 0 || z >= 1)) {
      throw new Error("Expected 240 interior percentiles");
    }
    const knots = scores.slice(-n).sort((a, b) => a - b);
    const edges = [0, ...knots, 1];
    let gaps = edges.slice(1).map((v, i) => (v + edges[i]) / 2);
    let ties = knots;
    let probes = [0.01, 0.5, 0.99];
    const layers = [];
    for (let j = 0; j < depth; j++) {
      const today = scores.slice(-n);
      const transform = u => rank(today, u);
      gaps = gaps.map(transform);
      ties = ties.map(transform);
      probes = probes.map(transform);
      layers.push({ edges, gaps, ties, probes });
      // For an archived observation use only the fifteen scores preceding it.
      scores = scores.slice(n).map((u, i) => rank(scores.slice(i, i + n), u));
    }
    return layers;
  }

  function add(group, type, attrs, text = "") {
    const el = document.createElementNS("http://www.w3.org/2000/svg", type);
    for (const [name, value] of Object.entries(attrs)) el.setAttribute(name, value);
    el.textContent = text;
    group.appendChild(el);
  }

  function draw({ edges, gaps, ties }) {
    const axes = byId("axes"), dots = byId("points");
    axes.replaceChildren();
    dots.replaceChildren();
    const width = plot.clientWidth, height = plot.clientHeight;
    const x = u => 43 + (width - 66) * u;
    const y = v => height - 50 - (height - 79) * v;
    for (const t of [0, 0.25, 0.5, 0.75, 1]) {
      add(axes, "line", { x1: x(0), x2: x(1), y1: y(t), y2: y(t), stroke: "var(--line)" });
      add(axes, "text", { x: x(0) - 8, y: y(t) + 4, "text-anchor": "end" }, t);
      add(axes, "text", { x: x(t), y: y(0) + 19, "text-anchor": "middle" }, (100 * t) + "%");
    }
    add(axes, "text", { x: x(0), y: 15 }, "Assigned rank");
    add(axes, "text", { x: x(0.5), y: height - 5, "text-anchor": "middle" }, "Original demand percentile");
    add(axes, "path", {
      d: "M" + x(0) + " " + y(0) + " L" + x(1) + " " + y(1),
      stroke: "var(--muted)", "stroke-dasharray": "5 5"
    });
    let line = "M" + x(0) + " " + y(gaps[0]);
    gaps.forEach((v, i) => { line += " V" + y(v) + " H" + x(edges[i + 1]); });
    byId("curve").setAttribute("d", line);
    ties.forEach((v, i) => add(dots, "circle", {
      cx: x(edges[i + 1]), cy: y(v), r: 3, fill: "var(--accent)",
      stroke: "var(--panel)", "stroke-width": 1
    }));
  }

  function initialize(layers) {
    function update() {
      const j = Number(slider.value);
      const layer = layers[j - 1];
      const count = new Set(layer.gaps).size;
      const summary = count === 1
        ? "One range remains. Every possible demand receives the same rank."
        : count + " ranges remain. The ranks run from " + layer.gaps[0] +
          " to " + layer.gaps.at(-1) + ".";
      byId("summary").textContent = summary;
      byId("plot-description").textContent = "Layer " + j + ". " + summary;
      byId("layer").textContent = j + " of " + depth;
      ["low", "mid", "high"].forEach((id, i) => {
        byId(id).textContent = layer.probes[i].toFixed(5);
      });
      buttons.forEach(b => b.setAttribute("aria-pressed", b.dataset.depth === slider.value));
      draw(layer);
    }
    slider.addEventListener("input", update);
    buttons.forEach(b => b.addEventListener("click", () => {
      slider.value = b.dataset.depth;
      update();
    }));
    byId("replay").hidden = false;
    update();
    new ResizeObserver(() => draw(layers[Number(slider.value) - 1])).observe(plot);
  }

  fetch("trace.json")
    .then(r => {
      if (!r.ok) throw new Error("Could not load the forecast history");
      return r.json();
    })
    .then(replay)
    .then(initialize)
    .catch(() => {
      byId("replay").hidden = true;
      byId("fallback").hidden = false;
    });
})();
