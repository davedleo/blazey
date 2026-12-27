import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.module import Module
from blazey.model.modules.layer import (
    AlphaDropout, Dropout, Dropout1d, Dropout2d, Dropout3d, DropPath, FeatureAlphaDropout, Layer,
)
from blazey.model.modules.layer.alpha_dropout import ALPHA
from tests.gradcheck import check_gradients


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def fixed_masks(monkeypatch):
    """Every draw returns the same numbers: forward is deterministic, so central differences apply."""
    monkeypatch.setattr(np.random, "random", lambda size: np.random.default_rng(1).random(size))


# (factory, input shape)
CASES = {
    "dropout": (lambda: Dropout(0.3), (4, 5)),
    "dropout_shared": (lambda: Dropout(0.3, shared_axes=(1,)), (2, 4, 3)),
    "dropout1d": (lambda: Dropout1d(0.3), (2, 3, 4)),
    "dropout2d": (lambda: Dropout2d(0.3), (2, 3, 2, 2)),
    "dropout3d": (lambda: Dropout3d(0.3), (2, 3, 2, 2, 2)),
    "drop_path": (lambda: DropPath(0.3), (4, 3, 2)),
    "alpha_dropout": (lambda: AlphaDropout(0.3), (4, 5)),
    "feature_alpha_dropout": (lambda: FeatureAlphaDropout(0.3), (2, 3, 2, 2)),
}


@pytest.fixture(params=list(CASES))
def case(request):
    return CASES[request.param]


def train_forward(layer, x):
    layer.train()
    return layer.forward(x)


# ---------------------------------------------------------------------- identity


@pytest.mark.parametrize(
    "cls, name",
    [
        (Dropout, "dropout"), (Dropout1d, "dropout1d"), (Dropout2d, "dropout2d"), (Dropout3d, "dropout3d"),
        (DropPath, "drop_path"), (AlphaDropout, "alpha_dropout"), (FeatureAlphaDropout, "feature_alpha_dropout"),
    ],
)
def test_registration(cls, name):
    assert Module.from_type(f"module.layer.{name}") is cls
    layer = cls()
    assert isinstance(layer, Layer) and isinstance(layer, Dropout)
    assert layer.params == layer.buffers == dict()


# ---------------------------------------------------------------------- shared behaviour


def test_eval_returns_the_input_itself(rng, case):
    factory, shape = case
    x = rng.normal(size=shape)
    layer = factory()
    assert layer.forward(x) is x
    assert layer.cache == dict()


def test_p_zero_is_the_identity_in_training(rng, case):
    factory, shape = case
    layer = factory()
    layer = type(layer)(**{**layer.get_config(), "p": 0.0})
    x = rng.normal(size=shape)
    assert train_forward(layer, x) is x
    dy = rng.normal(size=shape)
    assert layer.gradients(dy) is dy  # no mask was drawn, AlphaDropout included


def test_training_keeps_float32_and_shape(rng, case):
    factory, shape = case
    layer = factory()
    x = rng.normal(size=shape).astype(DTYPE)
    y = train_forward(layer, x)
    assert y.shape == x.shape and y.dtype == DTYPE
    assert layer.gradients(np.ones_like(y)).dtype == DTYPE


def test_forward_does_not_modify_input_and_backward_keeps_dy(rng, case):
    factory, shape = case
    layer = factory()
    x = rng.normal(size=shape)
    x_before = x.copy()
    train_forward(layer, x)
    dy = rng.normal(size=shape)
    dy_before = dy.copy()
    layer.gradients(dy)
    np.testing.assert_array_equal(x, x_before)
    np.testing.assert_array_equal(dy, dy_before)


def test_gradients_with_a_fixed_mask(rng, case, fixed_masks):
    factory, shape = case
    errors = check_gradients(factory(), rng.normal(size=shape))
    assert errors["x"] < 1e-6, errors


def test_reproducible_with_the_global_seed(rng, case):
    factory, shape = case
    x = rng.normal(size=shape)
    outputs = []
    for _ in range(2):
        np.random.seed(7)
        outputs.append(train_forward(factory(), x))
    np.testing.assert_array_equal(*outputs)


def test_clear_drops_the_mask(rng, case):
    factory, shape = case
    layer = factory()
    train_forward(layer, rng.normal(size=shape))
    assert "mask" in layer.cache
    layer.eval()
    assert layer.cache == dict()


# ---------------------------------------------------------------------- Dropout statistics and masks


def test_dropout_keeps_one_minus_p_and_the_mean():
    x = np.ones((400, 500))
    y = train_forward(Dropout(0.3), x)
    assert set(np.unique(y)) == {0.0, 1.0 / 0.7}
    assert abs(np.mean(y > 0) - 0.7) < 0.01
    assert abs(y.mean() - 1.0) < 0.01


def test_gradient_reuses_the_forward_mask(rng):
    layer = Dropout(0.5)
    x = rng.normal(size=(6, 7))
    y = train_forward(layer, x)
    np.testing.assert_allclose(layer.gradients(np.ones_like(x)), y / x)


def test_mask_is_cached_in_the_reduced_shape():
    layer = Dropout2d(0.5)
    train_forward(layer, np.ones((2, 3, 4, 5)))
    assert layer.cache["mask"].shape == (2, 3, 1, 1)


def _units_are_all_or_nothing(y, axes):
    """Every slice along axes is either entirely 0 or entirely nonzero."""
    zero = (y == 0)
    return np.array_equal(zero.all(axis=axes), zero.any(axis=axes))


@pytest.mark.parametrize(
    "layer, shape, axes",
    [
        (Dropout1d(0.5), (8, 6, 10), (2,)),
        (Dropout2d(0.5), (8, 6, 4, 4), (2, 3)),
        (Dropout3d(0.5), (4, 6, 3, 3, 3), (2, 3, 4)),
        (Dropout(0.5, shared_axes=(1,)), (8, 10, 6), (1,)),  # locked dropout: same features at every step
        (Dropout(0.5, shared_axes=(-1, 1)), (8, 5, 3, 4), (1, 3)),
        (DropPath(0.5), (16, 3, 4, 2), (1, 2, 3)),
    ],
    ids=["1d", "2d", "3d", "locked", "negative_axis", "drop_path"],
)
def test_shared_units_are_dropped_together(layer, shape, axes):
    y = train_forward(layer, np.ones(shape))
    assert _units_are_all_or_nothing(y, axes)
    assert 0.0 < np.mean(y == 0) < 1.0  # both outcomes happen


def test_channels_are_drawn_per_sample():
    y = train_forward(Dropout2d(0.5), np.ones((64, 8, 2, 2)))
    dropped = (y[:, :, 0, 0] == 0)
    assert not np.all(dropped == dropped[0])  # samples drop different channels


# ---------------------------------------------------------------------- AlphaDropout


def test_alpha_dropout_preserves_mean_and_variance():
    x = np.random.default_rng(0).normal(size=(500, 400))
    y = train_forward(AlphaDropout(0.2), x)
    assert abs(y.mean()) < 0.01 and abs(y.std() - 1.0) < 0.01


def test_alpha_dropout_dropped_value_and_gradient():
    p = 0.4
    a = ((1 - p) * (1 + p * ALPHA ** 2)) ** -0.5
    b = -a * ALPHA * p
    layer = AlphaDropout(p)
    x = np.full((50, 40), 3.0)
    y = train_forward(layer, x)
    assert set(np.round(np.unique(y), 10)) == set(np.round([a * 3.0 + b, a * ALPHA + b], 10))
    np.testing.assert_allclose(layer.gradients(np.ones_like(x)), np.where(y > 0, a, 0.0))


def test_feature_alpha_dropout_drops_whole_channels():
    y = train_forward(FeatureAlphaDropout(0.5), np.ones((8, 6, 3, 3, 3)))
    assert np.array_equal(y.min(axis=(2, 3, 4)), y.max(axis=(2, 3, 4)))


# ---------------------------------------------------------------------- validation


@pytest.mark.parametrize("p", [-0.1, 1.0, 1.5, True, "0.5"])
def test_invalid_p_raises(p):
    with pytest.raises(ValueError, match=r"p must be a number in \[0, 1\)"):
        Dropout(p)


@pytest.mark.parametrize(
    "shared_axes, error",
    [((0,), ValueError), ((1, 1), ValueError), ((1.0,), TypeError), ((True,), TypeError)],
)
def test_invalid_shared_axes_raise(shared_axes, error):
    with pytest.raises(error):
        Dropout(0.5, shared_axes=shared_axes)


@pytest.mark.parametrize(
    "layer, shape, match",
    [
        (Dropout(0.5, shared_axes=(3,), name="bad"), (2, 3), r"bad#\d+ shared axis 3 is out of range"),
        (Dropout(0.5, shared_axes=(-2,), name="bad"), (2, 3), r"bad#\d+ can't share the batch axis"),
        (Dropout2d(0.5, name="bad"), (2, 3, 4), r"bad#\d+ expects 4-d inputs"),
        (Dropout1d(0.5, name="bad"), (2, 3), r"bad#\d+ expects 3-d inputs"),
    ],
)
def test_invalid_inputs_raise_in_training(layer, shape, match):
    with pytest.raises(ValueError, match=match):
        train_forward(layer, np.ones(shape))


# ---------------------------------------------------------------------- config


def test_configs_round_trip(case):
    factory, _ = case
    layer = factory()
    config = layer.get_config()
    assert Module.from_type(layer.type)(**config).get_config() == config


def test_configs():
    assert Dropout(0.2, shared_axes=(1, -1)).get_config() == {"p": 0.2, "shared_axes": [1, -1]}
    assert Dropout2d(0.2).get_config() == {"p": 0.2}
    assert Dropout2d(0.2).shared_axes == (2, 3)
    assert DropPath(0.1).get_config() == {"p": 0.1}
    assert AlphaDropout(0.1, shared_axes=[2]).get_config() == {"p": 0.1, "shared_axes": [2]}
    assert FeatureAlphaDropout(0.1).get_config() == {"p": 0.1}


# ---------------------------------------------------------------------- in a model


def test_model_trains_with_dropout_and_is_deterministic_in_eval(tmp_path, rng):
    from blazey.model import Model
    from blazey.model.modules.flow import Input, Output
    from blazey.model.modules.layer import Linear

    x = Input(name="x")
    x.link(Linear(4, 8)).link(Dropout(0.5)).link(Linear(8, 2)).link(Output(name="y"))
    model = Model(x)
    data = {"x": rng.normal(size=(5, 4)).astype(DTYPE)}

    model.train()
    assert not np.array_equal(model.forward(data)["y"], model.forward(data)["y"])  # new masks each pass
    model.eval()
    np.testing.assert_array_equal(model.forward(data)["y"], model.forward(data)["y"])

    model.save(tmp_path / "net")
    restored = Model.load(tmp_path / "net")
    np.testing.assert_array_equal(model.forward(data)["y"], restored.forward(data)["y"])
