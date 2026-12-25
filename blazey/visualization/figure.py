from typing import TYPE_CHECKING, Any

import numpy as np

from .describe import FAMILY_COLORS, describe, format_count, format_shape

if TYPE_CHECKING:
    from blazey.model import Model

COLUMN_WIDTH: float = 2.8
ROW_HEIGHT: float = 1.35
BOX_WIDTH: float = 2.0
BOX_HEIGHT: float = 0.76


def plot(
        model: "Model",
        sample: dict[str, np.ndarray] | None = None,
        ax: Any = None,
        figsize: tuple[float, float] | None = None
) -> Any:
    """
    Left-to-right matplotlib drawing of the model: one column per depth, rounded boxes colored by family with
    parameter shapes, arrows labeled with the traced shapes (with a sample) and the argument index of
    multi-input modules, training-only branch (target -> loss) dashed. Returns the Figure.
    Needs matplotlib (pip install blazey[plot]).
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import FancyBboxPatch
    except ImportError as error:
        raise ImportError("Model.plot with the matplotlib backend needs matplotlib: pip install blazey[plot]") from error

    description = describe(model, sample)
    position = {node.key: (node.depth * COLUMN_WIDTH, -node.row * ROW_HEIGHT) for node in description.nodes}

    width = max(description.n_columns, 1) * COLUMN_WIDTH
    height = max(description.n_rows, 1) * ROW_HEIGHT + 0.8
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (width * 1.1, height * 1.25))
    else:
        fig = ax.figure

    half_w, half_h = BOX_WIDTH / 2, BOX_HEIGHT / 2
    for node in description.nodes:
        x, y = position[node.key]
        details = [node.type_name] if node.name else []
        details += [f"{k} {format_shape(s)}" for k, s in node.params.items()]
        ax.add_patch(FancyBboxPatch(
            (x - half_w, y - half_h), BOX_WIDTH, BOX_HEIGHT, boxstyle="round,pad=0.02,rounding_size=0.12",
            facecolor=FAMILY_COLORS.get(node.family, "white"), edgecolor="#555555",
            linestyle="-" if node.inference else "--", linewidth=1.0,
        ))
        ax.text(x, y + (0.12 if details else 0.0), node.title, ha="center", va="center", fontsize=10, fontweight="bold")
        if details:
            ax.text(x, y - 0.16, "  ".join(details), ha="center", va="center", fontsize=7.5, color="#333333")

    # Several inputs: arrow heads spread along the box edge, top to bottom like their sources
    by_target: dict[str, list] = dict()
    for edge in description.edges:
        by_target.setdefault(edge.target, []).append(edge)
    for target, edges in by_target.items():
        ranked = sorted(edges, key=lambda e: -position[e.source][1])
        offset = {e.index: 0.2 * ((len(edges) - 1) / 2 - r) for r, e in enumerate(ranked)}
        for edge in edges:
            (x0, y0), (x1, y1) = position[edge.source], position[target]
            start, end = (x0 + half_w + 0.02, y0), (x1 - half_w - 0.02, y1 + offset[edge.index])
            ax.annotate("", xy=end, xytext=start, arrowprops=dict(
                arrowstyle="-|>", color="#555555", lw=1.1, shrinkA=0, shrinkB=0,
                linestyle="-" if edge.inference else "--",
            ))
            label = [format_shape(edge.shape)] if edge.shape is not None else []
            if edge.n_inputs > 1:  # input order matters (e.g. y_true, y_pred for losses)
                label.append(f"in {edge.index}")
            if label:
                ax.text((start[0] + end[0]) / 2, (start[1] + end[1]) / 2, " ".join(label), fontsize=7, color="#333333",
                        ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#bbbbbb", lw=0.6))

    families = [f for f in FAMILY_COLORS if any(node.family == f for node in description.nodes)]
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=FAMILY_COLORS[f], edgecolor="#555555") for f in families]
    ax.legend(handles, families, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=len(families), frameon=False)

    ys = [y for _, y in position.values()] or [0.0]
    ax.set_xlim(-half_w - 0.3, width - COLUMN_WIDTH + half_w + 0.3)
    ax.set_ylim(min(ys) - half_h - 0.4, max(ys) + half_h + 0.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{model.name or 'Model'}: {len(description.nodes)} modules, "
                 f"{format_count(description.n_params)} parameters")
    fig.tight_layout()
    return fig
