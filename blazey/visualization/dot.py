from typing import TYPE_CHECKING

import numpy as np

from .describe import FAMILY_COLORS, describe, format_count, format_shape

if TYPE_CHECKING:
    from blazey.model import Model


def to_dot(model: "Model", sample: dict[str, np.ndarray] | None = None) -> str:
    """
    Graphviz DOT source of the model, left to right: rounded boxes colored by family with parameter shapes,
    edges labeled with the traced shapes (with a sample) and the argument index of multi-input modules.
    Training-only edges and modules (target -> loss) are dashed. Render with e.g. `dot -Tsvg model.dot`.
    """
    description = describe(model, sample)

    lines = [
        f"digraph {_quote(model.name or 'model')} {{",
        "  rankdir=LR;",
        '  graph [fontname="Helvetica", nodesep=0.35, ranksep=0.6];',
        '  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#555555"];',
        '  edge [fontname="Helvetica", fontsize=9, color="#555555", arrowsize=0.7];',
    ]
    for node in description.nodes:
        details = [node.type_name] if node.name else []
        details += [f"{k} {format_shape(s)}" for k, s in node.params.items()]
        label = "\\n".join([node.title, *details])
        style = '"rounded,filled"' if node.inference else '"rounded,filled,dashed"'
        tooltip = f"{node.key} | {format_count(node.n_params)} params"
        lines.append(f"  {_quote(node.key)} [label={_quote(label)}, fillcolor={_quote(FAMILY_COLORS.get(node.family, '#ffffff'))}, "
                     f"style={style}, tooltip={_quote(tooltip)}];")

    for edge in description.edges:
        label = [format_shape(edge.shape)] if edge.shape is not None else []
        if edge.n_inputs > 1:
            label.append(f"in {edge.index}")
        attributes = [f"label={_quote(' '.join(label))}"] if label else []
        if not edge.inference:
            attributes.append("style=dashed")
        suffix = f" [{', '.join(attributes)}]" if attributes else ""
        lines.append(f"  {_quote(edge.source)} -> {_quote(edge.target)}{suffix};")

    lines.append("}")
    return "\n".join(lines) + "\n"


def _quote(text: str) -> str:
    """DOT string literal (keeps the \\n line breaks of labels)."""
    return '"' + text.replace('"', '\\"') + '"'
