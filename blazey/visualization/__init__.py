"""
Model visualization. Every renderer reads the same description of the graph (describe):

    summary(model, sample)   text table: modules, types, output shapes, parameters, totals
    to_dot(model, sample)    Graphviz DOT source
    plot(model, sample)      matplotlib Figure (needs matplotlib: pip install blazey[plot])
    to_html(model, sample)   interactive self-contained HTML (no dependencies), shown inline in Jupyter

With a sample ({input name: array}, e.g. one batch without the targets), one eval forward traces the output
shape of every module, shown on the edges.
"""

from .describe import FAMILY_COLORS, Description, Edge, Node, describe, trace_shapes
from .dot import to_dot
from .figure import plot
from .html import HTMLView, to_html
from .summary import summary

__all__ = [
    "FAMILY_COLORS",
    "Description",
    "Edge",
    "Node",
    "describe",
    "trace_shapes",
    "summary",
    "to_dot",
    "plot",
    "to_html",
    "HTMLView",
]
