from typing import TYPE_CHECKING

import numpy as np

from .describe import describe, format_bytes, format_count, format_shape

if TYPE_CHECKING:
    from blazey.model import Model


def summary(model: "Model", sample: dict[str, np.ndarray] | None = None) -> str:
    """
    Text table of the model, one row per module in topological order: title, type, output shape (with a
    sample), parameter count and inputs. Footer: inputs, outputs, losses, parameter and memory totals.
    """
    description = describe(model, sample)
    titles = {node.key: node.title for node in description.nodes}
    inputs: dict[str, list[str]] = {node.key: [] for node in description.nodes}
    for edge in description.edges:
        inputs[edge.target].append(titles[edge.source])

    header = ["Module", "Type", "Output shape", "Params", "Inputs"]
    rows = [
        [
            node.title,
            node.type_name,
            format_shape(node.shape) if sample is not None else "-",
            format_count(node.n_params) if node.n_params else "",
            ", ".join(inputs[node.key]),
        ]
        for node in description.nodes
    ]
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    right = {3}  # numbers right-aligned

    def line(cells: list[str]) -> str:
        return "  ".join(c.rjust(w) if i in right else c.ljust(w) for i, (c, w) in enumerate(zip(cells, widths))).rstrip()

    rule = "─" * len(line(header))
    n_bytes = sum(
        int(v.nbytes) for module in model.modules.values() for group in (module.params, module.buffers) for v in group.values()
    )
    sinks = {node.key: node for node in description.nodes}
    outputs = [titles[k] for k, n in sinks.items() if n.family == "flow" and n.type_name == "Output"]
    losses = [titles[k] for k, n in sinks.items() if n.family == "loss"]

    lines = [
        f"Model {model.name!r}" if model.name else "Model",
        rule,
        line(header),
        rule,
        *(line(r) for r in rows),
        rule,
        f"Inputs:  {', '.join(model.graph.input_names)}",
        f"Outputs: {', '.join(outputs) or '-'}",
        f"Losses:  {', '.join(losses) or '-'}",
        f"Parameters: {format_count(description.n_params)} ({format_bytes(n_bytes)} with buffers)",
    ]
    return "\n".join(lines)
