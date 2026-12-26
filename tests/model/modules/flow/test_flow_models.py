"""Flows together in models: split, transform, join, reorder, flatten; residual and gated blocks."""

import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model import Model
from blazey.model.modules.activation import Sigmoid, Tanh
from blazey.model.modules.flow import Add, Concatenate, Input, Multiply, Output, Permute, Reshape, Slice
from blazey.model.modules.layer import Linear
from blazey.model.modules.loss import MSE
from blazey.model.modules.module import Module
from blazey.optimization import Adam
from tests.gradcheck import numerical_gradient


def build() -> Model:
    """x (N, 6) -> two halves through their own Linear -> joined (N, 4) -> (N, 2, 2) -> transposed -> (N, 4)."""
    x, y = Input(name="x"), Input(name="y")
    left = x.link(Slice(0, 3)).link(Linear(3, 2))
    right = x.link(Slice(3, 6)).link(Linear(3, 2))
    join = Concatenate()
    left.link(join)
    right.link(join)
    h = join.link(Reshape((2, 2))).link(Permute((0, 2, 1))).link(Reshape((-1,)))
    h.link(Output(name="pred"))
    y.link(mse := MSE())
    h.link(mse)
    return Model([x, y])


def batch(rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {"x": rng.normal(size=(8, 6)).astype(DTYPE), "y": rng.normal(size=(8, 4)).astype(DTYPE)}


def test_trains():
    np.random.seed(0)
    model = build()
    model.train()
    model.forward(batch(np.random.default_rng(0)))
    model.backward()
    for key in ("module.layer.linear.0", "module.layer.linear.1"):
        assert np.any(model.modules[key].grads["w"] != 0), key
    assert model.modules["module.flow.input.0"].dy.shape == (8, 6)  # both slices sent their part back


def test_save_and_load(tmp_path):
    np.random.seed(0)
    model = build()
    model.save(tmp_path / "net")
    restored = Model.load(tmp_path / "net")
    x = batch(np.random.default_rng(1))["x"]
    model.eval()
    restored.eval()
    np.testing.assert_array_equal(model.forward({"x": x})["pred"], restored.forward({"x": x})["pred"])


# ---------------------------------------------------------------------- residual and gated blocks


def residual(x: Module, features: int) -> Module:
    """x + f(x), with f = Linear -> Tanh -> Linear."""
    f = x.link(Linear(features, features)).link(Tanh()).link(Linear(features, features))
    out = Add()
    x.link(out)
    f.link(out)
    return out


def gated(x: Module, features: int) -> Module:
    """sigmoid(gate(x)) * value(x)."""
    out = Multiply()
    x.link(Linear(features, features)).link(Sigmoid()).link(out)
    x.link(Linear(features, features)).link(out)
    return out


def regressor(block) -> Model:
    x, y = Input(name="x"), Input(name="y")
    h = block(block(x.link(Linear(3, 4)), 4), 4).link(Linear(4, 1))
    h.link(Output(name="pred"))
    y.link(mse := MSE(name="mse"))
    h.link(mse)
    return Model([x, y])


def regression_data(n: int = 64) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 3))
    return {"x": x, "y": np.sin(x.sum(axis=1, keepdims=True))}


@pytest.mark.parametrize("block", [residual, gated])
def test_block_passes_the_gradient_check(block):
    # Whole model in float64: analytic parameter gradients against central differences of the loss
    np.random.seed(0)
    model = regressor(block)
    for module in model.modules.values():
        for k in module.params:
            module.params[k] = module.params[k].astype(np.float64)
            module.grads[k] = module.grads[k].astype(np.float64)
    data = regression_data(8)

    model.train()
    model.zero_grads()
    model.forward(data)
    model.backward()

    def loss() -> float:
        return float(model.forward(data)["mse"])

    for key, module in model.modules.items():
        for name, param in module.params.items():
            analytic = module.grads[name].copy()
            numeric = numerical_gradient(loss, param)
            assert np.abs(analytic - numeric).max() < 1e-6, (key, name)


@pytest.mark.parametrize("block", [residual, gated])
def test_block_trains(block):
    np.random.seed(0)
    model = regressor(block)
    optimizer = Adam(model.modules, lr=0.01)
    data = {k: v.astype(DTYPE) for k, v in regression_data().items()}

    model.train()
    losses = []
    for _ in range(150):
        optimizer.zero_grads()
        losses.append(float(model.forward(data)["mse"]))
        model.backward()
        optimizer.step()
    assert losses[-1] < 0.2 * losses[0]


def test_residual_save_and_load(tmp_path):
    np.random.seed(0)
    model = regressor(residual)
    model.save(tmp_path / "net")
    restored = Model.load(tmp_path / "net")
    x = regression_data()["x"].astype(DTYPE)
    model.eval()
    restored.eval()
    np.testing.assert_array_equal(model.forward({"x": x})["pred"], restored.forward({"x": x})["pred"])
