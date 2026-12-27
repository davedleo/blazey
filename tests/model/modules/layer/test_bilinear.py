import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.module import Module
from blazey.model.modules.layer import Bilinear, Layer
from blazey.model.modules.layer.initialization import Constant, XavierNormal
from tests.gradcheck import check_multi_gradients


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def reference(layer, x1, x2):
    y = np.einsum("...i,ijk,...j->...k", x1, layer.params["w"], x2)
    return y + layer.params["b"] if layer.use_bias else y


# ---------------------------------------------------------------------- identity and state


def test_registration():
    assert Module.from_type("module.layer.bilinear") is Bilinear
    layer = Bilinear(3, 4, 2)
    assert isinstance(layer, Layer)
    assert (layer.type, layer.root, layer.family) == ("module.layer.bilinear", "module", "layer")
    assert layer._n_inputs == 2


def test_params():
    layer = Bilinear(3, 4, 2)
    assert layer.params["w"].shape == (3, 4, 2)
    assert layer.params["b"].shape == (2,)
    assert all(p.dtype == DTYPE for p in layer.params.values())
    assert np.all(layer.params["b"] == 0)
    assert layer.regularized == {"w"}


def test_initialization_fans_follow_the_2d_view():
    # Kaiming uniform with gain sqrt(2): bound sqrt(6 / fan_in), fan_in = in1_features (not in2 * out)
    w = Bilinear(50, 40, 30).params["w"]
    bound = np.sqrt(6.0 / 50)
    assert np.abs(w).max() <= bound and np.abs(w).max() > 0.9 * bound


def test_no_bias_and_initializers():
    layer = Bilinear(3, 4, 2, use_bias=False, w_init=Constant(0.5))
    assert set(layer.params) == {"w"}
    assert np.all(layer.params["w"] == 0.5)
    assert "b_init" not in layer.get_config()


# ---------------------------------------------------------------------- forward


@pytest.mark.parametrize("leading", [(5,), (2, 3), ()])
def test_forward_matches_einsum(rng, leading):
    layer = Bilinear(3, 4, 2)
    layer.params["b"][...] = rng.normal(size=2)
    x1, x2 = rng.normal(size=leading + (3,)), rng.normal(size=leading + (4,))
    y = layer.forward(x1, x2)
    assert y.shape == leading + (2,)
    np.testing.assert_allclose(y, reference(layer, x1, x2), rtol=1e-5, atol=1e-6)


def test_forward_keeps_float32(rng):
    layer = Bilinear(3, 4, 2)
    layer.train()
    x1, x2 = (rng.normal(size=(5, n)).astype(DTYPE) for n in (3, 4))
    y = layer.forward(x1, x2)
    dx1, dx2 = layer.gradients(np.ones_like(y))
    assert y.dtype == dx1.dtype == dx2.dtype == DTYPE


def test_eval_does_not_cache(rng):
    layer = Bilinear(3, 4, 2)
    layer.forward(rng.normal(size=(5, 3)), rng.normal(size=(5, 4)))
    assert layer.cache == dict()


@pytest.mark.parametrize(
    "shapes, match",
    [
        (((5, 2), (5, 4)), r"bad#\d+ expects inputs of shapes \(\.\.\., 3\) and \(\.\.\., 4\)"),
        (((5, 3), (5, 5)), r"bad#\d+ expects inputs"),
        (((5, 3), (6, 4)), r"bad#\d+ needs inputs with the same leading axes"),
    ],
)
def test_forward_wrong_shapes_raise(shapes, match):
    with pytest.raises(ValueError, match=match):
        Bilinear(3, 4, 2, name="bad").forward(*(np.zeros(s) for s in shapes))


# ---------------------------------------------------------------------- backward


@pytest.mark.parametrize(
    "layer, leading",
    [
        (lambda: Bilinear(3, 4, 2), (5,)),
        (lambda: Bilinear(3, 4, 2), (2, 3)),
        (lambda: Bilinear(3, 4, 2, use_bias=False), (5,)),
        (lambda: Bilinear(1, 1, 1), (4,)),
    ],
    ids=["2d", "3d", "no_bias", "scalar_features"],
)
def test_gradients(rng, layer, leading):
    layer = layer()
    xs = [rng.normal(size=leading + (layer.in1_features,)), rng.normal(size=leading + (layer.in2_features,))]
    errors = check_multi_gradients(layer, xs)
    assert set(errors) == {"x0", "x1"} | set(layer.params)
    assert max(errors.values()) < 1e-6, errors


def test_gradients_accumulate_in_place_and_keep_dy(rng):
    layer = Bilinear(3, 4, 2)
    layer.train()
    refs = dict(layer.grads)
    layer.forward(rng.normal(size=(5, 3)), rng.normal(size=(5, 4)))
    dy = rng.normal(size=(5, 2))
    before = dy.copy()
    layer.gradients(dy)
    once = {k: g.copy() for k, g in layer.grads.items()}
    layer.gradients(dy)
    np.testing.assert_array_equal(dy, before)
    for k in refs:
        assert layer.grads[k] is refs[k]
        np.testing.assert_allclose(layer.grads[k], 2 * once[k], rtol=1e-6)


# ---------------------------------------------------------------------- validation and config


@pytest.mark.parametrize("args", [(0, 4, 2), (3, -1, 2), (3, 4, 2.0), (True, 4, 2)])
def test_invalid_sizes_raise(args):
    with pytest.raises(ValueError, match="must be a positive int"):
        Bilinear(*args)


@pytest.mark.parametrize("use_bias", [True, False])
def test_config_round_trip(use_bias):
    layer = Bilinear(3, 4, 2, use_bias=use_bias, w_init=XavierNormal(0.5))
    config = layer.get_config()
    assert config["w_init"] == {"type": "initializer.xavier_normal", "gain": 0.5}
    assert Bilinear(**config).get_config() == config


# ---------------------------------------------------------------------- in a model


def _model():
    from blazey.model import Model
    from blazey.model.modules.flow import Input, Output

    a, b = Input(name="a"), Input(name="b")
    bilinear = Bilinear(3, 4, 2)
    a.link(bilinear)  # link order = input order: a is x1, b is x2
    b.link(bilinear)
    bilinear.link(Output(name="y"))
    return Model([a, b]), bilinear


def _data(rng):
    return {"a": rng.normal(size=(5, 3)).astype(DTYPE), "b": rng.normal(size=(5, 4)).astype(DTYPE)}


def test_graph_requires_exactly_two_inputs():
    from blazey.model import Model
    from blazey.model.modules.flow import Input, Output

    a = Input(name="a")
    a.link(Bilinear(3, 4, 2)).link(Output(name="y"))
    with pytest.raises(ValueError, match=r"takes 2 input\(s\), linked to 1"):
        Model(a)

    bilinear = Bilinear(3, 3, 2)
    for name in "abc"[:2]:
        Input(name=name).link(bilinear)
    with pytest.raises(ValueError, match=r"takes 2 input\(s\), already linked to 2"):
        Input(name="c").link(bilinear)


def test_model_forward_uses_link_order(rng):
    model, bilinear = _model()
    data = _data(rng)
    np.testing.assert_allclose(model.forward(data)["y"], reference(bilinear, data["a"], data["b"]), rtol=1e-5, atol=1e-6)


def test_saved_and_loaded_with_the_model(tmp_path, rng):
    from blazey.model import Model

    model, _ = _model()
    model.save(tmp_path / "net")
    restored = Model.load(tmp_path / "net")
    data = _data(rng)
    np.testing.assert_array_equal(model.forward(data)["y"], restored.forward(data)["y"])
