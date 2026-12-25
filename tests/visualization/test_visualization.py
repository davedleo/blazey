import json
import re

import numpy as np
import pytest

from blazey import visualization
from blazey.dtype import DTYPE
from blazey.model import Model
from blazey.model.modules.activation import ReLU, Softmax
from blazey.model.modules.flow import Input, Output
from blazey.model.modules.layer import BatchNormalization, Linear
from blazey.model.modules.loss import CategoricalCrossEntropy


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


@pytest.fixture
def model() -> Model:
    """X -> Linear -> BatchNorm -> ReLU -> Linear(head) -> {loss <- y, Softmax -> probs}."""
    x, y = Input(name="X"), Input(name="y")
    logits = x.link(Linear(4, 8)).link(BatchNormalization(8)).link(ReLU()).link(Linear(8, 3, name="head"))
    y.link(loss := CategoricalCrossEntropy(name="loss"))
    logits.link(loss)
    logits.link(Softmax()).link(Output(name="probs"))
    return Model([x, y], name="net")


@pytest.fixture
def sample() -> dict[str, np.ndarray]:
    return {"X": np.zeros((16, 4), dtype=DTYPE)}


# ---------------------------------------------------------------------- describe


def test_describe_nodes_and_edges(model):
    description = visualization.describe(model)
    assert [n.key for n in description.nodes] == list(model.modules)
    assert [n.title for n in description.nodes] == ["X", "y", "Linear.0", "BatchNormalization.0", "ReLU.0", "head",
                                                    "loss", "Softmax.0", "probs"]
    head = description.node("module.layer.linear.1")
    assert head.params == {"w": (8, 3), "b": (3,)} and head.n_params == 27
    assert description.n_params == 4 * 8 + 8 + 2 * 8 + 27  # BatchNormalization has gamma and beta
    loss_edges = [e for e in description.edges if e.target == "module.loss.categorical_cross_entropy.0"]
    assert [(e.source, e.index, e.n_inputs) for e in loss_edges] == [
        ("module.flow.input.1", 0, 2), ("module.layer.linear.1", 1, 2)]  # target first, prediction second


def test_describe_branches(model):
    description = visualization.describe(model)
    training = {n.title for n in description.nodes if not n.inference}
    assert training == {"y", "loss"}  # only feed the loss
    assert {(e.source, e.target) for e in description.edges if not e.inference} == {
        ("module.flow.input.1", "module.loss.categorical_cross_entropy.0"),
        ("module.layer.linear.1", "module.loss.categorical_cross_entropy.0"),
    }


def test_describe_layout(model):
    description = visualization.describe(model)
    depth = {n.title: n.depth for n in description.nodes}
    assert depth["X"] == 0 and depth["head"] == 4
    assert depth["y"] == depth["loss"] - 1  # an Input sits just before its first consumer
    for edge in description.edges:
        assert description.node(edge.source).depth < description.node(edge.target).depth  # left to right
    for d in range(description.n_columns):  # rows centered and distinct within a column
        rows = sorted(n.row for n in description.nodes if n.depth == d)
        assert np.isclose(sum(rows), 0.0) and len(set(rows)) == len(rows)


def test_describe_shapes(model, sample):
    description = visualization.describe(model, sample)
    shapes = {n.title: n.shape for n in description.nodes}
    assert shapes["X"] == (16, 4) and shapes["head"] == (16, 3) and shapes["probs"] == (16, 3)
    assert shapes["y"] is None and shapes["loss"] is None  # not computable without the targets
    edge = next(e for e in description.edges if e.target == "module.layer.batch_normalization.0")
    assert edge.shape == (16, 8)
    assert visualization.describe(model).node("module.flow.input.0").shape is None  # no sample, no shapes


def test_tracing_has_no_side_effects(model, sample):
    batch_norm = model.modules["module.layer.batch_normalization.0"]
    running = {k: v.copy() for k, v in batch_norm.buffers.items()}
    model.train()
    visualization.describe(model, {"X": np.random.default_rng(0).normal(size=(16, 4)).astype(DTYPE)})
    assert model.is_training  # mode restored
    for k, v in batch_norm.buffers.items():
        np.testing.assert_array_equal(v, running[k])  # traced in eval mode: running statistics untouched


# ---------------------------------------------------------------------- summary


def test_summary(model, sample):
    text = model.summary(sample)
    assert text.splitlines()[0] == "Model 'net'"
    row = next(line for line in text.splitlines() if line.startswith("head"))
    assert "Linear" in row and "(16, 3)" in row and "27" in row and "ReLU.0" in row
    assert "Inputs:  X, y" in text and "Outputs: probs" in text and "Losses:  loss" in text
    assert "Parameters: 83" in text


def test_summary_without_sample(model):
    row = next(line for line in model.summary().splitlines() if line.startswith("head"))
    assert " - " in row  # shapes unknown


# ---------------------------------------------------------------------- DOT


def test_dot(model, sample):
    source = model.plot(sample, backend="dot")
    assert source.startswith('digraph "net" {') and source.rstrip().endswith("}")
    assert len(re.findall(r'^\s+"[^"]+" \[label=', source, re.M)) == len(model.modules)
    assert len(re.findall(r" -> ", source)) == 8
    assert '"module.layer.linear.1" [label="head\\nLinear\\nw (8, 3)\\nb (3,)"' in source
    assert '"module.flow.input.1" -> "module.loss.categorical_cross_entropy.0" [label="in 0", style=dashed];' in source
    assert 'label="(16, 3)"' in source


def test_dot_saved(model, tmp_path):
    model.plot(backend="dot", path=tmp_path / "net.dot")
    assert (tmp_path / "net.dot").read_text().startswith("digraph")


# ---------------------------------------------------------------------- matplotlib


def test_matplotlib(model, sample, tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = model.plot(sample, path=tmp_path / "net.png")
    assert (tmp_path / "net.png").stat().st_size > 0
    ax = fig.axes[0]
    texts = {t.get_text() for t in ax.texts}
    assert {"X", "head", "loss", "probs", "(16, 3)", "in 0"} <= texts
    assert ax.get_title() == "net: 9 modules, 83 parameters"
    plt.close(fig)

    fig, ax = plt.subplots()
    assert model.plot(ax=ax) is fig  # draws into a given axes
    plt.close(fig)


# ---------------------------------------------------------------------- HTML


def test_html(model, sample):
    view = model.plot(sample, backend="html")
    page = str(view)
    assert page.startswith("<!DOCTYPE html>") and "<svg" in page
    assert len(re.findall(r'<g class="node[^"]*" data-key=', page)) == len(model.modules)
    assert len(re.findall(r'<path class="edge', page)) == 8
    assert page.count('class="node training"') == 2 and page.count('class="edge training"') == 2
    assert '<input type="checkbox" id="toggle-shapes"' in page  # shapes traced
    assert '<button id="reset"' in page
    assert len(re.findall(r'<g class="label has-shape', page)) == 7  # every edge but y -> loss (y not fed)

    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1))
    assert data["module.layer.linear.1"]["params"] == [["w", "(8, 3)", "24"], ["b", "(3,)", "3"]]
    assert data["module.layer.linear.1"]["shape"] == "(16, 3)"
    assert data["module.loss.categorical_cross_entropy.0"]["inputs"] == ["y", "head"]
    assert data["module.layer.linear.0"]["config"]["in_features"] == 4


def test_html_without_sample_has_no_shapes_toggle(model):
    page = str(model.plot(backend="html"))
    assert '<input type="checkbox" id="toggle-shapes"' not in page
    assert '<g class="label has-shape' not in page


def test_html_escapes_names():
    x = Input(name="X")
    x.link(Linear(2, 2, name='</script><b>"bold"')).link(Output(name="out"))
    page = str(Model([x], name="<evil>").plot(backend="html"))
    assert "<evil>" not in page and "&lt;evil&gt;" in page
    assert page.count("</script>") == 2  # only the two real script tags: the JSON can't close them
    data = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1)
    assert json.loads(data)["module.layer.linear.0"]["title"] == '</script><b>"bold"'


def test_html_view(model, tmp_path):
    view = model.plot(backend="html", path=tmp_path / "net.html")
    assert (tmp_path / "net.html").read_text(encoding="utf-8") == str(view)
    inline = view._repr_html_()
    assert inline.startswith("<iframe srcdoc=") and 'sandbox="allow-scripts"' in inline
    assert "<svg" not in inline  # escaped inside the attribute


def test_unknown_backend(model):
    with pytest.raises(ValueError, match="backend"):
        model.plot(backend="ascii")
