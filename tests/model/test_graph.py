import numpy as np
import pytest

from blazey.model import Graph
from blazey.model.modules.activation import ReLU, Softmax
from blazey.model.modules.flow import Add, Input, Output
from blazey.model.modules.layer import Linear
from blazey.model.modules.loss import CrossEntropy, MSE


def classifier():
    """
    x -> linear -> relu -> linear -+-> cross_entropy <- y
                                   +-> softmax -> output
    """
    x, y = Input(name="x"), Input(name="y")
    l1, relu, l2 = Linear(4, 8), ReLU(), Linear(8, 3)
    loss, softmax, out = CrossEntropy(), Softmax(), Output(name="probs")
    x.link(l1).link(relu).link(l2)
    y.link(loss)
    l2.link(loss)
    l2.link(softmax).link(out)
    return Graph([x, y]), locals()


# ---------------------------------------------------------------------- construction


def test_order_is_topological():
    g, _ = classifier()
    position = {m: i for i, m in enumerate(g.modules.values())}
    for m in g.modules.values():
        assert all(position[p] < position[m] for p in m.prev)


def test_keys_count_per_type_along_the_order():
    g, m = classifier()
    assert list(g.modules) == [
        "module.flow.input.0",
        "module.flow.input.1",
        "module.layer.linear.0",
        "module.activation.relu.0",
        "module.layer.linear.1",
        "module.loss.cross_entropy.0",
        "module.activation.softmax.0",
        "module.flow.output.0",
    ]
    assert g.modules["module.layer.linear.0"] is m["l1"] and g.modules["module.layer.linear.1"] is m["l2"]
    assert all(g.keys_map[module] == key for key, module in g.modules.items())
    assert len(g) == 8


def test_keys_are_deterministic():
    # Same wiring built twice: same keys for the same positions
    g1, _ = classifier()
    g2, _ = classifier()
    assert list(g1.modules) == list(g2.modules)
    assert [type(m) for m in g1.modules.values()] == [type(m) for m in g2.modules.values()]


def test_input_order_fixes_the_order():
    x, y = Input(name="x"), Input(name="y")
    loss = MSE()
    y.link(loss)
    x.link(loss)
    assert list(Graph([y, x]).modules.values())[:2] == [y, x]
    assert list(Graph([x, y]).modules.values())[:2] == [x, y]


def test_sinks():
    g, m = classifier()
    assert g.sinks == [m["loss"], m["out"]]


def test_single_input_and_inputs_copied():
    x = Input(name="x")
    x.link(Output())
    assert Graph(x).inputs == [x]
    inputs = [x]
    g = Graph(inputs)
    inputs.append(Input(name="z"))
    assert g.inputs == [x]


def test_duplicate_edges_and_fan_out():
    # x feeds add twice and relu once: in-degree of add is 3, both duplicates counted
    x = Input(name="x")
    relu, add = ReLU(), Add()
    x.link(add)
    x.link(add)
    x.link(relu).link(add)
    add.link(Output())
    g = Graph(x)
    order = list(g.modules.values())
    assert order.index(add) > order.index(relu)
    assert len(g) == 4


def test_repr():
    g, _ = classifier()
    assert repr(g) == "Graph(inputs=['x', 'y'], modules=8, sinks=2)"


# ---------------------------------------------------------------------- validation


def test_no_inputs_raises():
    with pytest.raises(ValueError, match="at least one"):
        Graph([])


def test_non_input_raises():
    with pytest.raises(TypeError, match="Input"):
        Graph([ReLU()])


def test_unnamed_input_raises():
    x = Input()
    x.link(Output())
    with pytest.raises(ValueError, match="needs a name"):
        Graph(x)


def test_input_listed_twice_raises():
    x = Input(name="x")
    x.link(Output())
    with pytest.raises(ValueError, match="twice"):
        Graph([x, x])


def test_duplicate_names_raise():
    a, b = Input(name="x"), Input(name="x")
    a.link(Output())
    b.link(Output())
    with pytest.raises(ValueError, match="unique"):
        Graph([a, b])


def test_source_outside_inputs_raises():
    # y feeds the loss but isn't listed: not a cycle, a missing Input
    x, y = Input(name="x"), Input(name="y")
    loss = MSE()
    y.link(loss)
    x.link(loss)
    with pytest.raises(ValueError, match="not reachable from the inputs"):
        Graph(x)


def test_incomplete_module_raises():
    x = Input(name="x")
    x.link(MSE())  # the loss needs a second input
    with pytest.raises(ValueError, match="takes 2 input"):
        Graph(x)


def test_variadic_module_below_its_minimum_raises():
    x = Input(name="x")
    x.link(add := Add())  # Add takes at least 2 inputs
    add.link(Output())
    with pytest.raises(ValueError, match="takes at least 2 inputs, linked to 1"):
        Graph(x)


def test_variadic_module_at_its_minimum_is_valid():
    x = Input(name="x")
    x.link(add := Add())
    x.link(add)
    add.link(Output())
    assert len(Graph(x)) == 3


def test_dangling_branch_raises():
    x = Input(name="x")
    x.link(Output())
    x.link(ReLU())  # computed and thrown away
    with pytest.raises(ValueError, match="feeds nothing"):
        Graph(x)


def test_cycle_raises():
    x = Input(name="x")
    add, relu = Add(), ReLU()
    x.link(add).link(relu)
    relu.link(add)  # add -> relu -> add
    relu.link(Output())
    with pytest.raises(ValueError, match="cycle"):
        Graph(x)


# ---------------------------------------------------------------------- scheduling


def test_schedule_training_runs_everything():
    g, _ = classifier()
    assert g.schedule({"x", "y"}) == list(g.modules.values())
    assert g.runnable_sinks({"x", "y"}) == g.sinks


def test_schedule_inference_skips_the_loss_branch():
    g, m = classifier()
    schedule = g.schedule(["x"])
    assert m["loss"] not in schedule and m["y"] not in schedule
    assert schedule == [m["x"], m["l1"], m["relu"], m["l2"], m["softmax"], m["out"]]
    assert g.runnable_sinks({"x"}) == [m["out"]]


def test_schedule_without_runnable_sinks_is_empty():
    g, _ = classifier()
    assert g.schedule({"y"}) == [] and g.schedule(set()) == []


def test_schedule_skips_branches_leading_to_unrunnable_sinks():
    # x -> linear -> loss <- y, fed {x}: linear has its input but its only sink can't run
    x, y = Input(name="x"), Input(name="y")
    lin, loss = Linear(3, 2), MSE()
    y.link(loss)
    x.link(lin).link(loss)
    assert Graph([x, y]).schedule({"x"}) == []


def test_schedule_is_cached():
    g, _ = classifier()
    assert g.schedule({"x"}) is g.schedule(["x"])


def test_schedule_unknown_input_raises():
    g, _ = classifier()
    with pytest.raises(KeyError, match="unknown inputs"):
        g.schedule({"x", "z"})


def test_multiple_heads_run_independently():
    # Shared trunk, one head per target: feeding one target runs only its loss
    x, y1, y2 = Input(name="x"), Input(name="y1"), Input(name="y2")
    trunk, h1, h2 = Linear(4, 4), Linear(4, 2), Linear(4, 3)
    l1, l2 = MSE(), MSE()
    x.link(trunk)
    y1.link(l1)
    trunk.link(h1).link(l1)
    y2.link(l2)
    trunk.link(h2).link(l2)
    g = Graph([x, y1, y2])
    assert g.schedule({"x", "y1"}) == [x, y1, trunk, h1, l1]
    assert g.runnable_sinks({"x", "y1", "y2"}) == [l1, l2]
