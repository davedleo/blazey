import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.module import Module
from blazey.model.modules.activation import Sigmoid
from blazey.model.modules.flow import Flow, Input, Output
from blazey.model.modules.layer import Linear


@pytest.fixture
def x():
    return np.random.default_rng(0).normal(size=(4, 5)).astype(DTYPE)


@pytest.fixture(params=[Input, Output])
def flow(request):
    return request.param()


# ---------------------------------------------------------------------- identity


@pytest.mark.parametrize("cls, type", [(Input, "module.flow.input"), (Output, "module.flow.output")])
def test_registration(cls, type):
    assert Module.from_type(type) is cls
    m = cls()
    assert isinstance(m, Flow)
    assert (m.type, m.root, m.family) == (type, "module", "flow")
    assert m.params == dict() and m.buffers == dict()
    assert m.get_config() == dict()


def test_base_is_not_registered():
    assert Flow._family == "flow"
    assert Flow not in Module._registry.values()


# ---------------------------------------------------------------------- forward


def test_forward_is_identity_without_copy(flow, x):
    y = flow.forward(x)
    assert np.array_equal(y, x)
    assert y is not x and np.shares_memory(y, x)  # a view: new object, same memory
    assert y.dtype == x.dtype and y.shape == x.shape


def test_forward_is_read_only(flow, x):
    y = flow.forward(x)
    with pytest.raises(ValueError):
        y += 1.0
    with pytest.raises(ValueError):
        y[0, 0] = 0.0


def test_caller_array_stays_writable(flow, x):
    flow.forward(x)
    assert x.flags.writeable
    x[0, 0] = 42.0  # and the view sees the change: it shares memory
    assert flow.forward(x)[0, 0] == 42.0


def test_input_keeps_dtype():
    # Input doesn't cast: conversion is the Dataset's job
    x = np.arange(6, dtype=np.float64).reshape(2, 3)
    assert Input().forward(x).dtype == np.float64


def test_output_protects_previous_cached_output(x):
    # The prediction returned by Output is Sigmoid's cached y: writing into it must not corrupt backward
    sigmoid, out = Sigmoid(), Output()
    sigmoid.link(out)
    sigmoid.train()
    pred = out.forward(sigmoid.forward(x))
    assert np.shares_memory(pred, sigmoid.y)
    with pytest.raises(ValueError):
        pred *= 100.0


def test_training_caches_references(flow, x):
    flow.train()
    y = flow.forward(x)
    assert flow.x[0] is x and flow.y is y


# ---------------------------------------------------------------------- backward


def test_input_gradients_are_identity(x):
    inp = Input()
    inp.train()
    inp.forward(x)
    dy = np.ones_like(x)
    assert inp.gradients(dy) is dy


def test_input_keeps_data_gradient(x):
    # Input -> Linear: Linear pushes dx to Input, which stores it (gradient with respect to the data)
    inp, lin = Input(), Linear(5, 3)
    inp.link(lin)
    for m in (inp, lin):
        m.train()
    lin.forward(inp.forward(x))
    lin.accumulate(np.ones((4, 3), dtype=DTYPE))
    lin.backward()
    expected = np.ones((4, 3), dtype=DTYPE) @ lin.params["w"].T
    assert np.allclose(inp.dy, expected)
    assert np.allclose(inp.backward()[0], expected)  # no prev: nothing pushed, nothing fails


def test_output_backward_pushes_nothing(x):
    # Output is a sink, so backward runs without dy, but it ends an inference branch: nothing flows back
    lin, out = Linear(5, 3), Output()
    lin.link(out)
    for m in (lin, out):
        m.train()
    out.forward(lin.forward(x))
    assert out.backward() == (None,)
    assert lin.dy is None
    assert lin.backward() is None  # so the module before it is skipped too


# ---------------------------------------------------------------------- graph


def test_input_can_feed_several_modules():
    inp, a, b = Input(), Linear(5, 3), Linear(5, 2)
    inp.link(a)
    inp.link(b)
    assert inp.next == [a, b]


def test_output_cant_feed_other_modules():
    out = Output()
    with pytest.raises(ValueError, match="can't feed"):
        out.link(Linear(3, 2))
    assert out.next == []


def test_output_takes_one_input():
    out = Output()
    Linear(5, 3).link(out)
    with pytest.raises(ValueError, match="takes 1 input"):
        Linear(5, 3).link(out)


def test_input_takes_no_inputs():
    with pytest.raises(ValueError, match="takes 0 input"):
        Linear(5, 3).link(Input())


def test_declared_inputs():
    assert (Flow._n_inputs, Input._n_inputs, Output._n_inputs) == (None, 0, 1)
    assert Output._is_sink and not Input._is_sink
