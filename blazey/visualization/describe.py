"""
Renderer-independent description of a model: nodes, edges, layout and (optionally) traced shapes.

Every renderer (summary, DOT, matplotlib, HTML) draws from describe(model, sample), so they all agree on what
is shown: titles, parameter shapes and counts, inference vs training-only branches, columns and rows.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from blazey.model.modules import Module
from blazey.model.modules.flow import Output

if TYPE_CHECKING:
    from blazey.model import Model


FAMILY_COLORS: dict[str, str] = {
    "flow": "#d9d9d9",
    "layer": "#9ecae1",
    "activation": "#fdd0a2",
    "loss": "#fc9272",
}


@dataclass
class Node:
    """One module, as the renderers show it."""

    key: str  # graph key, e.g. "module.layer.linear.0"
    title: str  # the name, or "<Class>.<index>" when the module has none
    type_name: str  # class name, e.g. "Linear"
    type: str  # type key, e.g. "module.layer.linear"
    family: str
    name: str | None
    config: dict[str, Any]
    params: dict[str, tuple[int, ...]]  # parameter shapes
    n_params: int
    shape: tuple[int, ...] | None  # output shape, when traced with a sample
    inference: bool  # on the path to an Output (False: training-only branch, e.g. target -> loss)
    depth: int  # column: longest path from the inputs, an Input sits just before its first consumer
    row: float  # position in the column, centered on 0


@dataclass
class Edge:
    """One link prev -> module, index = argument position in the module."""

    source: str
    target: str
    index: int
    n_inputs: int  # number of inputs of the target (the index matters only when > 1)
    shape: tuple[int, ...] | None  # shape of the array on the edge (output of source), when traced
    inference: bool


@dataclass
class Description:
    name: str | None
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)

    @property
    def n_params(self) -> int:
        return sum(node.n_params for node in self.nodes)

    @property
    def n_columns(self) -> int:
        return max((node.depth for node in self.nodes), default=-1) + 1

    @property
    def n_rows(self) -> int:
        counts: dict[int, int] = dict()
        for node in self.nodes:
            counts[node.depth] = counts.get(node.depth, 0) + 1
        return max(counts.values(), default=0)

    def node(self, key: str) -> Node:
        return next(node for node in self.nodes if node.key == key)


def trace_shapes(model: "Model", sample: dict[str, np.ndarray]) -> dict[Module, tuple[int, ...]]:
    """
    Output shape of every module computable from the sample, by one forward in eval mode (nothing cached,
    running statistics untouched). The model mode is restored afterwards; a pending backward is lost.
    """
    was_training = model.is_training
    model.eval()
    try:
        schedule = model.graph.schedule(sample.keys())
        values = model._run(schedule, sample)
    finally:
        if was_training:
            model.train()
    return {module: tuple(np.shape(value)) for module, value in values.items()}


def describe(model: "Model", sample: dict[str, np.ndarray] | None = None) -> Description:
    """Nodes in topological order (graph keys), edges in (target, argument) order, layout and shapes."""
    graph = model.graph
    order = list(graph.modules.values())
    shapes = trace_shapes(model, sample) if sample is not None else dict()

    # Inference branch: the ancestors of the Outputs (with them). The rest only feeds losses
    inference: set[Module] = set()
    stack = [sink for sink in graph.sinks if isinstance(sink, Output)]
    while stack:
        module = stack.pop()
        if module not in inference:
            inference.add(module)
            stack.extend(module.prev)

    depth, row = _layout(order, graph.inputs)

    description = Description(name=model.name)
    for module in order:
        key = graph.keys_map[module]
        index = key.rsplit(".", 1)[1]
        description.nodes.append(Node(
            key=key,
            title=module.name or f"{type(module).__name__}.{index}",
            type_name=type(module).__name__,
            type=module.type,
            family=module.family,
            name=module.name,
            config=module.get_config(),
            params={k: tuple(v.shape) for k, v in module.params.items()},
            n_params=sum(int(v.size) for v in module.params.values()),
            shape=shapes.get(module),
            inference=module in inference,
            depth=depth[module],
            row=row[module],
        ))
        for i, source in enumerate(module.prev):
            description.edges.append(Edge(
                source=graph.keys_map[source],
                target=key,
                index=i,
                n_inputs=len(module.prev),
                shape=shapes.get(source),
                inference=source in inference and module in inference,
            ))
    return description


def _layout(order: list[Module], inputs: list[Module], sweeps: int = 4) -> tuple[dict[Module, int], dict[Module, float]]:
    """
    Columns by longest path from the inputs (an Input just before its first consumer), rows by a few sweeps
    of the barycenter heuristic (each column sorted by the mean row of its neighbours) to limit crossings.
    """
    depth: dict[Module, int] = dict()
    for module in order:
        depth[module] = max((depth[p] + 1 for p in module.prev), default=0)
    for module in inputs:
        if module.next:
            depth[module] = min(depth[n] for n in module.next) - 1
    shift = -min(depth.values(), default=0)  # an Input feeding a depth-0 module would land at -1
    depth = {module: d + shift for module, d in depth.items()}

    columns: dict[int, list[Module]] = dict()
    for module in order:
        columns.setdefault(depth[module], []).append(module)

    def centered(modules: list[Module]) -> dict[Module, float]:
        return {module: r - (len(modules) - 1) / 2 for r, module in enumerate(modules)}

    row: dict[Module, float] = dict()
    for modules in columns.values():
        row.update(centered(modules))

    for _ in range(sweeps):
        for d in sorted(columns):
            modules = columns[d]
            # Sources follow their consumers, the others their inputs
            neighbours = {module: module.prev or module.next for module in modules}
            modules.sort(key=lambda m: sum(row[n] for n in neighbours[m]) / max(len(neighbours[m]), 1))
            row.update(centered(modules))

    return depth, row


def format_shape(shape: tuple[int, ...] | None) -> str:
    """(32, 4) -> "(32, 4)", scalars -> "()", unknown -> ""."""
    if shape is None:
        return ""
    return "(" + ", ".join(str(s) for s in shape) + ("," if len(shape) == 1 else "") + ")"


def format_count(n: int) -> str:
    """1234567 -> "1,234,567"."""
    return f"{n:,}"


def format_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"
