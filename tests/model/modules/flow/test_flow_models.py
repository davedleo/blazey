"""The shape flows together in a model: split, transform, join, reorder, flatten."""

import numpy as np

from blazey.dtype import DTYPE
from blazey.model import Model
from blazey.model.modules.flow import Concatenate, Input, Output, Permute, Reshape, Slice
from blazey.model.modules.layer import Linear
from blazey.model.modules.loss import MSE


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
