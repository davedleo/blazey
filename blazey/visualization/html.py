"""
Interactive, self-contained HTML view of a model: no dependencies, no network, one file.

Python computes the layout and writes the SVG; a small inline script adds pan and zoom (wheel, drag, double
click to reset the view), hover highlighting of the neighbours, a details panel (type, key, config, parameters, shapes),
and toggles for the training-only branch and the edge shapes.
"""

import html
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .describe import FAMILY_COLORS, Description, Edge, describe, format_count, format_shape

if TYPE_CHECKING:
    from blazey.model import Model

COLUMN_WIDTH: int = 250
ROW_HEIGHT: int = 118
BOX_WIDTH: int = 190
BOX_HEIGHT: int = 74
MARGIN: int = 40


class HTMLView:
    """The HTML of a model view: shown inline in Jupyter (sandboxed iframe), saved with save(path)."""

    def __init__(self, document: str, height: int = 560):
        self.html = document
        self.height = height

    def __str__(self) -> str:
        return self.html

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(self.html, encoding="utf-8")
        return path

    def _repr_html_(self) -> str:
        return (f'<iframe srcdoc="{html.escape(self.html, quote=True)}" style="width: 100%; height: {self.height}px; '
                f'border: 1px solid #e2e2e2; border-radius: 8px;" sandbox="allow-scripts"></iframe>')


def to_html(model: "Model", sample: dict[str, np.ndarray] | None = None) -> HTMLView:
    """Interactive view of the model (see the module docstring). With a sample, edges show the traced shapes."""
    description = describe(model, sample)
    svg, width, height = _svg(description)
    data = _data(description)

    families = [f for f in FAMILY_COLORS if any(node.family == f for node in description.nodes)]
    legend = "".join(f'<span class="chip"><i style="background:{FAMILY_COLORS[f]}"></i>{f}</span>' for f in families)
    title = html.escape(model.name or "Model")
    stats = (f"{len(description.nodes)} modules · {format_count(description.n_params)} parameters · "
             f"inputs {html.escape(', '.join(model.graph.input_names))}")
    shapes_toggle = ('<label><input type="checkbox" id="toggle-shapes" checked> shapes</label>'
                     if sample is not None else "")

    document = _TEMPLATE.format(
        title=title,
        stats=stats,
        legend=legend,
        shapes_toggle=shapes_toggle,
        svg=svg,
        width=width,
        height=height,
        data=json.dumps(data).replace("</", "<\\/"),
    )
    return HTMLView(document, height=min(max(height + 120, 360), 900))


# ---------------------------------------------------------------------- SVG


def _svg(description: Description) -> tuple[str, int, int]:
    rows = [node.row for node in description.nodes] or [0.0]
    top = min(rows)
    position = {
        node.key: (MARGIN + BOX_WIDTH / 2 + node.depth * COLUMN_WIDTH, MARGIN + BOX_HEIGHT / 2 + (node.row - top) * ROW_HEIGHT)
        for node in description.nodes
    }
    width = int(MARGIN * 2 + BOX_WIDTH + max(description.n_columns - 1, 0) * COLUMN_WIDTH)
    height = int(MARGIN * 2 + BOX_HEIGHT + (max(rows) - top) * ROW_HEIGHT)

    # Several inputs: arrow heads spread along the left edge, top to bottom like their sources
    offsets: dict[tuple[str, int], float] = dict()
    by_target: dict[str, list[Edge]] = dict()
    for edge in description.edges:
        by_target.setdefault(edge.target, []).append(edge)
    for target, edges in by_target.items():
        ranked = sorted(edges, key=lambda e: position[e.source][1])
        for r, edge in enumerate(ranked):
            offsets[(target, edge.index)] = 16 * (r - (len(edges) - 1) / 2)

    parts = ['<g class="edges">']
    labels = ['<g class="labels">']
    for edge in description.edges:
        (x0, y0), (x1, y1) = position[edge.source], position[edge.target]
        sx, sy = x0 + BOX_WIDTH / 2, y0
        ex, ey = x1 - BOX_WIDTH / 2 - 3, y1 + offsets[(edge.target, edge.index)]
        bend = max(40.0, (ex - sx) / 2)
        c1x, c2x = sx + bend, ex - bend
        path = f"M{sx:.1f},{sy:.1f} C{c1x:.1f},{sy:.1f} {c2x:.1f},{ey:.1f} {ex:.1f},{ey:.1f}"
        classes = "edge" + ("" if edge.inference else " training")
        parts.append(f'<path class="{classes}" d="{path}" data-source="{_attr(edge.source)}" '
                     f'data-target="{_attr(edge.target)}" marker-end="url(#arrow)"/>')

        text = [format_shape(edge.shape)] if edge.shape is not None else []
        if edge.n_inputs > 1:
            text.append(f"in {edge.index}")
        if text:
            # Point at t = 0.5 of the cubic Bezier
            mx = (sx + 3 * c1x + 3 * c2x + ex) / 8
            my = (sy + 3 * sy + 3 * ey + ey) / 8
            label = html.escape(" · ".join(text))
            shape_class = " has-shape" if edge.shape is not None else ""
            w = 7 + 6.1 * len(" · ".join(text))
            labels.append(
                f'<g class="label{shape_class}{"" if edge.inference else " training"}" data-source="{_attr(edge.source)}" '
                f'data-target="{_attr(edge.target)}" transform="translate({mx:.1f},{my:.1f})">'
                f'<rect x="{-w / 2:.1f}" y="-9" width="{w:.1f}" height="18" rx="9"/><text y="4">{label}</text></g>'
            )
    parts.append("</g>")
    labels.append("</g>")

    nodes = ['<g class="nodes">']
    for node in description.nodes:
        x, y = position[node.key]
        left, top_y = x - BOX_WIDTH / 2, y - BOX_HEIGHT / 2
        subtitle = node.type_name if node.name else node.family
        params = "  ".join(f"{k} {format_shape(s)}" for k, s in node.params.items())
        classes = "node" + ("" if node.inference else " training")
        badge = ""
        if node.n_params:
            text = _short_count(node.n_params)
            w = 10 + 6.6 * len(text)
            badge = (f'<g class="badge" transform="translate({left + BOX_WIDTH - w / 2 - 8:.1f},{top_y:.1f})">'
                     f'<rect x="{-w / 2:.1f}" y="-9" width="{w:.1f}" height="18" rx="9"/><text y="4">{text}</text></g>')
        nodes.append(
            f'<g class="{classes}" data-key="{_attr(node.key)}" transform="translate(0,0)">'
            f'<rect class="box" x="{left:.1f}" y="{top_y:.1f}" width="{BOX_WIDTH}" height="{BOX_HEIGHT}" rx="12" '
            f'style="fill:{FAMILY_COLORS.get(node.family, "#ffffff")}"/>'
            f'<text class="title" x="{x:.1f}" y="{y - (8 if params else 2):.1f}">{html.escape(node.title)}</text>'
            f'<text class="subtitle" x="{x:.1f}" y="{y + (9 if params else 14):.1f}">{html.escape(subtitle)}</text>'
            + (f'<text class="params" x="{x:.1f}" y="{y + 25:.1f}">{html.escape(params)}</text>' if params else "")
            + badge + "</g>"
        )
    nodes.append("</g>")

    defs = ('<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="arrow"/></marker></defs>')
    return defs + "".join(parts) + "".join(nodes) + "".join(labels), width, height


def _data(description: Description) -> dict[str, Any]:
    """Per node: what the details panel shows."""
    titles = {node.key: node.title for node in description.nodes}
    inputs: dict[str, list[str]] = {node.key: [] for node in description.nodes}
    outputs: dict[str, list[str]] = {node.key: [] for node in description.nodes}
    for edge in sorted(description.edges, key=lambda e: e.index):
        inputs[edge.target].append(titles[edge.source])
        outputs[edge.source].append(titles[edge.target])
    return {
        node.key: {
            "title": node.title,
            "key": node.key,
            "type": node.type,
            "type_name": node.type_name,
            "family": node.family,
            "name": node.name,
            "shape": format_shape(node.shape) if node.shape is not None else None,
            "params": [[k, format_shape(s), format_count(int(np.prod(s)))] for k, s in node.params.items()],
            "n_params": format_count(node.n_params),
            "config": node.config,
            "inputs": inputs[node.key],
            "outputs": outputs[node.key],
            "inference": node.inference,
        }
        for node in description.nodes
    }


def _attr(text: str) -> str:
    return html.escape(text, quote=True)


def _short_count(n: int) -> str:
    """1234 -> "1.2k", 3_400_000 -> "3.4M"."""
    for unit, size in (("B", 1e9), ("M", 1e6), ("k", 1e3)):
        if n >= size:
            return f"{n / size:.1f}".rstrip("0").rstrip(".") + unit
    return str(n)


# ---------------------------------------------------------------------- page

_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · blazey</title>
<style>
  :root {{
    --bg: #fafafa; --panel: #ffffff; --text: #1f2328; --muted: #6e7781; --line: #8c959f; --border: #d0d7de;
    --accent: #0969da; --label: #ffffff;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg: #0d1117; --panel: #161b22; --text: #e6edf3; --muted: #8d96a0; --line: #6e7681;
             --border: #30363d; --accent: #4493f8; --label: #161b22; }}
  }}
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; height: 100%; background: var(--bg); color: var(--text);
               font: 13px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif; }}
  body {{ display: flex; flex-direction: column; }}
  header {{ display: flex; align-items: center; gap: 18px; flex-wrap: wrap; padding: 10px 16px;
           border-bottom: 1px solid var(--border); background: var(--panel); }}
  header h1 {{ font-size: 15px; margin: 0; }}
  header .stats {{ color: var(--muted); }}
  header .legend {{ display: flex; gap: 10px; }}
  header .controls {{ margin-left: auto; display: flex; gap: 14px; align-items: center; color: var(--muted); }}
  header button {{ font: inherit; color: var(--text); background: var(--bg); border: 1px solid var(--border);
                  border-radius: 6px; padding: 3px 10px; cursor: pointer; }}
  .chip {{ display: inline-flex; align-items: center; gap: 5px; color: var(--muted); }}
  .chip i {{ width: 11px; height: 11px; border-radius: 3px; border: 1px solid #0003; display: inline-block; }}
  main {{ flex: 1; display: flex; min-height: 0; }}
  #canvas {{ flex: 1; cursor: grab; user-select: none; }}
  #canvas.dragging {{ cursor: grabbing; }}
  aside {{ width: 300px; overflow: auto; padding: 14px 16px; border-left: 1px solid var(--border); background: var(--panel); }}
  aside h2 {{ font-size: 15px; margin: 0 0 2px; }}
  aside .key {{ color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11.5px;
               word-break: break-all; }}
  aside h3 {{ font-size: 11px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); margin: 14px 0 4px; }}
  aside table {{ border-collapse: collapse; width: 100%; font-size: 12px; }}
  aside td {{ padding: 2px 0; vertical-align: top; }}
  aside td:last-child {{ text-align: right; color: var(--muted); }}
  aside pre {{ margin: 0; font-size: 11.5px; white-space: pre-wrap; word-break: break-word;
              font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  aside .hint {{ color: var(--muted); }}
  svg text {{ text-anchor: middle; fill: #1f2328; pointer-events: none; }}
  .node {{ cursor: pointer; transition: opacity .15s; }}
  .node .box {{ stroke: #57606a; stroke-width: 1; filter: drop-shadow(0 1px 2px #0002); transition: stroke-width .15s; }}
  .node.training .box {{ stroke-dasharray: 5 3; }}
  .node .title {{ font-weight: 600; font-size: 13px; }}
  .node .subtitle {{ font-size: 11px; fill: #424a53; }}
  .node .params {{ font-size: 10.5px; fill: #424a53; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .node .badge rect {{ fill: #1f2328; }}
  .node .badge text {{ fill: #ffffff; font-size: 10.5px; font-weight: 600; }}
  .edge {{ fill: none; stroke: var(--line); stroke-width: 1.4; transition: opacity .15s, stroke .15s; }}
  .edge.training {{ stroke-dasharray: 6 4; }}
  .arrow {{ fill: var(--line); }}
  .label {{ transition: opacity .15s; }}
  .label rect {{ fill: var(--label); stroke: var(--border); }}
  .label text {{ fill: var(--text); font-size: 10.5px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .dim {{ opacity: .15; }}
  .edge.hot {{ stroke: var(--accent); stroke-width: 2.2; }}
  .node.hot .box, .node.selected .box {{ stroke: var(--accent); stroke-width: 2.4; }}
  .hide-training .training {{ display: none; }}
  .hide-shapes .label.has-shape {{ display: none; }}
</style>
</head>
<body>
<header>
  <h1>{title}</h1>
  <span class="stats">{stats}</span>
  <span class="legend">{legend}</span>
  <span class="controls">
    <label><input type="checkbox" id="toggle-training" checked> training branch</label>
    {shapes_toggle}
    <button id="reset" title="Show the whole model again (or double click)">Reset</button>
  </span>
</header>
<main>
  <svg id="canvas" viewBox="0 0 {width} {height}" preserveAspectRatio="xMidYMid meet">{svg}</svg>
  <aside id="panel"><p class="hint">Hover or click a module to see its details.<br>
    Scroll to zoom, drag to pan, double click to reset the view.</p></aside>
</main>
<script type="application/json" id="data">{data}</script>
<script>
(function () {{
  const data = JSON.parse(document.getElementById("data").textContent);
  const svg = document.getElementById("canvas");
  const panel = document.getElementById("panel");
  const full = {{ x: 0, y: 0, w: {width}, h: {height} }};
  let view = Object.assign({{}}, full);
  let selected = null;

  const setView = () => svg.setAttribute("viewBox", `${{view.x}} ${{view.y}} ${{view.w}} ${{view.h}}`);
  const reset = () => {{ view = Object.assign({{}}, full); setView(); }};
  const toSvg = (event) => {{
    const r = svg.getBoundingClientRect();
    const scale = Math.max(view.w / r.width, view.h / r.height);
    const ox = view.x - (r.width * scale - view.w) / 2, oy = view.y - (r.height * scale - view.h) / 2;
    return {{ x: ox + (event.clientX - r.left) * scale, y: oy + (event.clientY - r.top) * scale, scale }};
  }};

  svg.addEventListener("wheel", (event) => {{
    event.preventDefault();
    const p = toSvg(event), k = Math.exp(event.deltaY * 0.0015);
    view = {{ x: p.x - (p.x - view.x) * k, y: p.y - (p.y - view.y) * k, w: view.w * k, h: view.h * k }};
    setView();
  }}, {{ passive: false }});

  // Drag: the view moves by the mouse displacement, converted to SVG units (scale fixed at mousedown)
  let drag = null;
  svg.addEventListener("mousedown", (event) => {{
    drag = {{ x: event.clientX, y: event.clientY, view: Object.assign({{}}, view), scale: toSvg(event).scale }};
    svg.classList.add("dragging");
  }});
  window.addEventListener("mousemove", (event) => {{
    if (!drag) return;
    view.x = drag.view.x - (event.clientX - drag.x) * drag.scale;
    view.y = drag.view.y - (event.clientY - drag.y) * drag.scale;
    setView();
  }});
  window.addEventListener("mouseup", () => {{ drag = null; svg.classList.remove("dragging"); }});
  svg.addEventListener("dblclick", reset);
  document.getElementById("reset").addEventListener("click", reset);

  const toggle = (id, cls) => {{
    const box = document.getElementById(id);
    if (box) box.addEventListener("change", () => svg.classList.toggle(cls, !box.checked));
  }};
  toggle("toggle-training", "hide-training");
  toggle("toggle-shapes", "hide-shapes");

  const nodes = Array.from(svg.querySelectorAll(".node"));
  const linked = Array.from(svg.querySelectorAll(".edge, .label"));

  function highlight(key) {{
    const near = new Set([key]);
    linked.forEach((el) => {{
      const on = el.dataset.source === key || el.dataset.target === key;
      if (on) {{ near.add(el.dataset.source); near.add(el.dataset.target); }}
      el.classList.toggle("dim", key !== null && !on);
      el.classList.toggle("hot", key !== null && on && el.classList.contains("edge"));
    }});
    nodes.forEach((el) => {{
      el.classList.toggle("dim", key !== null && !near.has(el.dataset.key));
      el.classList.toggle("hot", key !== null && el.dataset.key === key);
    }});
  }}

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({{ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }})[c]);
  function show(key) {{
    const d = data[key];
    const params = d.params.length
      ? `<table>${{d.params.map(([k, s, n]) => `<tr><td><b>${{esc(k)}}</b> ${{esc(s)}}</td><td>${{esc(n)}}</td></tr>`).join("")}}
         <tr><td>total</td><td><b>${{esc(d.n_params)}}</b></td></tr></table>`
      : `<span class="hint">no parameters</span>`;
    const list = (items) => items.length ? items.map(esc).join(", ") : `<span class="hint">none</span>`;
    const config = Object.keys(d.config).length ? `<pre>${{esc(JSON.stringify(d.config, null, 2))}}</pre>` : `<span class="hint">no arguments</span>`;
    panel.innerHTML = `
      <h2>${{esc(d.title)}}</h2><div class="key">${{esc(d.key)}}</div>
      <h3>Type</h3><div>${{esc(d.type_name)}} <span class="hint">· ${{esc(d.family)}}${{d.inference ? "" : " · training only"}}</span></div>
      ${{d.shape !== null ? `<h3>Output shape</h3><div>${{esc(d.shape)}}</div>` : ""}}
      <h3>Parameters</h3>${{params}}
      <h3>Inputs</h3><div>${{list(d.inputs)}}</div>
      <h3>Feeds</h3><div>${{list(d.outputs)}}</div>
      <h3>Config</h3>${{config}}`;
  }}

  nodes.forEach((el) => {{
    el.addEventListener("mouseenter", () => {{ highlight(el.dataset.key); show(el.dataset.key); }});
    el.addEventListener("mouseleave", () => {{ highlight(selected); if (selected) show(selected); }});
    el.addEventListener("mousedown", (event) => event.stopPropagation());
    el.addEventListener("click", () => {{
      nodes.forEach((n) => n.classList.remove("selected"));
      selected = selected === el.dataset.key ? null : el.dataset.key;
      if (selected) el.classList.add("selected");
      highlight(selected);
    }});
  }});
}})();
</script>
</body>
</html>
"""
