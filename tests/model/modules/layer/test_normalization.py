"""LayerNormalization, RMSNormalization, GroupNormalization, InstanceNormalization, LocalResponseNormalization."""

import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.module import Module
from blazey.model.modules.layer import (
    GroupNormalization, InstanceNormalization, Layer, LayerNormalization, LocalResponseNormalization, RMSNormalization,
)
from tests.gradcheck import check_gradients


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# ---------------------------------------------------------------------- references


def _layer_norm(x, k, eps=1e-5):
    axes = tuple(range(-k, 0))
    return (x - x.mean(axis=axes, keepdims=True)) / np.sqrt(x.var(axis=axes, keepdims=True) + eps)


def _rms_norm(x, k, eps=1e-6):
    axes = tuple(range(-k, 0))
    return x / np.sqrt(np.mean(x ** 2, axis=axes, keepdims=True) + eps)


def _group_norm(x, groups, eps=1e-5):
    n, c = x.shape[:2]
    out = np.empty_like(x)
    for i in range(n):
        for g in range(groups):
            block = x[i, g * c // groups:(g + 1) * c // groups]
            out[i, g * c // groups:(g + 1) * c // groups] = (block - block.mean()) / np.sqrt(block.var() + eps)
    return out


def _lrn(x, size, alpha=1e-4, beta=0.75, k=1.0):
    c = x.shape[1]
    out = np.empty_like(x)
    for ch in range(c):
        lo, hi = max(0, ch - size // 2), min(c, ch + (size - 1) // 2 + 1)
        out[:, ch] = x[:, ch] / (k + alpha / size * (x[:, lo:hi] ** 2).sum(axis=1)) ** beta
    return out


def _with_random_affine(layer, rng):
    for k in layer.params:
        layer.params[k][...] = rng.normal(size=layer.params[k].shape)
    return layer


# (factory, input shape, reference(layer, x)): references include the affine map with the layer's own params
CASES = {
    "layer_norm": (lambda: LayerNormalization(5), (4, 5),
                   lambda l, x: _layer_norm(x, 1) * l.params["w"] + l.params["b"]),
    "layer_norm_2_axes": (lambda: LayerNormalization((3, 4)), (2, 5, 3, 4),
                          lambda l, x: _layer_norm(x, 2) * l.params["w"] + l.params["b"]),
    "layer_norm_no_affine": (lambda: LayerNormalization(5, affine=False), (2, 3, 5),
                             lambda l, x: _layer_norm(x, 1)),
    "rms_norm": (lambda: RMSNormalization(5), (4, 5), lambda l, x: _rms_norm(x, 1) * l.params["w"]),
    "rms_norm_2_axes": (lambda: RMSNormalization((3, 4)), (2, 3, 4), lambda l, x: _rms_norm(x, 2) * l.params["w"]),
    "rms_norm_no_affine": (lambda: RMSNormalization(5, affine=False), (2, 3, 5), lambda l, x: _rms_norm(x, 1)),
    "group_norm": (lambda: GroupNormalization(2, 4), (3, 4, 5),
                   lambda l, x: _group_norm(x, 2) * l.params["w"][:, None] + l.params["b"][:, None]),
    "group_norm_2d": (lambda: GroupNormalization(3, 6), (2, 6, 3, 2),
                      lambda l, x: _group_norm(x, 3) * l.params["w"][:, None, None] + l.params["b"][:, None, None]),
    "group_norm_1_group": (lambda: GroupNormalization(1, 4, affine=False), (3, 4, 5), lambda l, x: _group_norm(x, 1)),
    "instance_norm": (lambda: InstanceNormalization(4), (3, 4, 5), lambda l, x: _group_norm(x, 4)),
    "instance_norm_affine": (lambda: InstanceNormalization(3, affine=True), (2, 3, 2, 3),
                             lambda l, x: _group_norm(x, 3) * l.params["w"][:, None, None] + l.params["b"][:, None, None]),
    "lrn": (lambda: LocalResponseNormalization(3, alpha=0.5), (2, 6, 3), lambda l, x: _lrn(x, 3, alpha=0.5)),
    "lrn_even_size": (lambda: LocalResponseNormalization(4, alpha=0.5, beta=0.6, k=2.0), (2, 7, 2, 2),
                      lambda l, x: _lrn(x, 4, alpha=0.5, beta=0.6, k=2.0)),
    "lrn_size_1": (lambda: LocalResponseNormalization(1, alpha=0.5), (3, 4), lambda l, x: _lrn(x, 1, alpha=0.5)),
}


@pytest.fixture(params=list(CASES))
def case(request):
    return CASES[request.param]


# ---------------------------------------------------------------------- identity


@pytest.mark.parametrize(
    "factory, name",
    [
        (lambda: LayerNormalization(3), "layer_normalization"),
        (lambda: RMSNormalization(3), "rms_normalization"),
        (lambda: GroupNormalization(1, 3), "group_normalization"),
        (lambda: InstanceNormalization(3), "instance_normalization"),
        (lambda: LocalResponseNormalization(3), "local_response_normalization"),
    ],
)
def test_registration(factory, name):
    layer = factory()
    assert Module.from_type(f"module.layer.{name}") is type(layer)
    assert isinstance(layer, Layer) and layer.type == f"module.layer.{name}"
    assert layer.regularized == set()  # normalization parameters are never weight-decayed


def test_params():
    assert {k: v.shape for k, v in LayerNormalization((3, 4)).params.items()} == {"w": (3, 4), "b": (3, 4)}
    assert {k: v.shape for k, v in RMSNormalization(5).params.items()} == {"w": (5,)}
    assert {k: v.shape for k, v in GroupNormalization(2, 6).params.items()} == {"w": (6,), "b": (6,)}
    assert InstanceNormalization(4).params == dict()  # no affine by default, as torch
    assert LocalResponseNormalization(3).params == dict()
    layer = LayerNormalization(3)
    assert np.all(layer.params["w"] == 1) and np.all(layer.params["b"] == 0)
    assert all(p.dtype == DTYPE for p in layer.params.values())


# ---------------------------------------------------------------------- forward


def test_forward_matches_reference(rng, case):
    factory, shape, reference = case
    layer = _with_random_affine(factory(), rng)
    x = rng.normal(loc=1.0, scale=2.0, size=shape)
    np.testing.assert_allclose(layer.forward(x), reference(layer, x), rtol=1e-5, atol=1e-6)


def test_training_and_eval_compute_the_same(rng, case):
    factory, shape, _ = case
    layer = _with_random_affine(factory(), rng)
    x = rng.normal(size=shape)
    y_eval = layer.forward(x)
    layer.train()
    np.testing.assert_array_equal(layer.forward(x), y_eval)


def test_forward_keeps_float32_and_input(rng, case):
    factory, shape, _ = case
    layer = factory()
    layer.train()
    x = rng.normal(size=shape).astype(DTYPE)
    before = x.copy()
    y = layer.forward(x)
    assert y.dtype == DTYPE and y.shape == x.shape
    assert layer.gradients(np.ones_like(y)).dtype == DTYPE
    np.testing.assert_array_equal(x, before)


def test_eval_does_not_cache(rng, case):
    factory, shape, _ = case
    layer = factory()
    layer.forward(rng.normal(size=shape))
    assert layer.cache == dict()


def test_independent_of_the_batch(rng, case):
    # None of these layers mixes samples: each output depends on its own sample only
    factory, shape, _ = case
    layer = _with_random_affine(factory(), rng)
    x = rng.normal(size=shape)
    np.testing.assert_allclose(layer.forward(x)[:1], layer.forward(x[:1]), rtol=1e-6)


def test_permuted_non_contiguous_input(rng):
    # Permute returns views: the group view must copy, not misread the memory
    x = rng.normal(size=(3, 5, 4)).transpose(0, 2, 1)  # (3, 4, 5), not contiguous
    np.testing.assert_allclose(GroupNormalization(2, 4, affine=False).forward(x), _group_norm(x, 2), rtol=1e-6)


# ---------------------------------------------------------------------- backward


def test_gradients(rng, case):
    factory, shape, _ = case
    layer = _with_random_affine(factory(), rng)
    errors = check_gradients(layer, rng.normal(size=shape))
    assert max(errors.values()) < 1e-6, errors


def test_gradients_accumulate_in_place_and_keep_dy(rng, case):
    factory, shape, _ = case
    layer = factory()
    layer.train()
    refs = dict(layer.grads)
    layer.forward(rng.normal(size=shape))
    dy = rng.normal(size=shape)
    before = dy.copy()
    layer.gradients(dy)
    once = {k: g.copy() for k, g in layer.grads.items()}
    layer.gradients(dy)
    np.testing.assert_array_equal(dy, before)
    for k in refs:
        assert layer.grads[k] is refs[k]
        np.testing.assert_allclose(layer.grads[k], 2 * once[k], rtol=1e-6)


# ---------------------------------------------------------------------- properties


def test_layer_norm_output_statistics(rng):
    y = LayerNormalization((3, 4), affine=False).forward(rng.normal(loc=5.0, scale=3.0, size=(6, 3, 4)))
    np.testing.assert_allclose(y.mean(axis=(1, 2)), 0.0, atol=1e-6)
    np.testing.assert_allclose(y.std(axis=(1, 2)), 1.0, atol=1e-4)


def test_rms_norm_output_has_unit_rms(rng):
    y = RMSNormalization(8, affine=False).forward(rng.normal(loc=5.0, size=(6, 8)))
    np.testing.assert_allclose(np.sqrt(np.mean(y ** 2, axis=-1)), 1.0, rtol=1e-5)


def test_group_norm_special_cases(rng):
    x = rng.normal(size=(3, 4, 5))
    # one group per channel is InstanceNormalization, one group is LayerNormalization over (C, *spatial)
    np.testing.assert_array_equal(GroupNormalization(4, 4, affine=False).forward(x), InstanceNormalization(4).forward(x))
    np.testing.assert_allclose(GroupNormalization(1, 4, affine=False).forward(x),
                               LayerNormalization((4, 5), affine=False).forward(x), rtol=1e-6)
    assert isinstance(InstanceNormalization(4), GroupNormalization)


def test_lrn_with_alpha_0_is_a_constant_scale(rng):
    x = rng.normal(size=(2, 5, 3))
    np.testing.assert_allclose(LocalResponseNormalization(3, alpha=0.0, beta=0.5, k=4.0).forward(x), x / 2.0)


def test_constant_inputs_stay_finite():
    for layer in (LayerNormalization(4), GroupNormalization(2, 4), RMSNormalization(4)):
        assert np.all(np.isfinite(layer.forward(np.zeros((2, 4)) if not isinstance(layer, GroupNormalization)
                                                else np.zeros((2, 4, 3)))))


# ---------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "factory, error",
    [
        (lambda: LayerNormalization(0), ValueError),
        (lambda: LayerNormalization(()), ValueError),
        (lambda: LayerNormalization((3, 2.0)), ValueError),
        (lambda: LayerNormalization(3, eps=0.0), ValueError),
        (lambda: LayerNormalization(3, affine=1), TypeError),
        (lambda: RMSNormalization(-1), ValueError),
        (lambda: RMSNormalization(3, eps=-1e-6), ValueError),
        (lambda: GroupNormalization(3, 4), ValueError),
        (lambda: GroupNormalization(0, 4), ValueError),
        (lambda: GroupNormalization(2, 4, affine="yes"), TypeError),
        (lambda: InstanceNormalization(0), ValueError),
        (lambda: LocalResponseNormalization(0), ValueError),
        (lambda: LocalResponseNormalization(3, alpha=-1.0), ValueError),
        (lambda: LocalResponseNormalization(3, k=0.0), ValueError),
    ],
)
def test_invalid_arguments_raise(factory, error):
    with pytest.raises(error):
        factory()


@pytest.mark.parametrize(
    "layer, shape, match",
    [
        (LayerNormalization(5, name="bad"), (4, 6), r"bad#\d+ expects inputs of shape \(N, \.\.\., \*\(5,\)\)"),
        (LayerNormalization((3, 4), affine=False, name="bad"), (2, 4, 3), r"bad#\d+ expects inputs"),
        (LayerNormalization(5, name="bad"), (5,), r"bad#\d+ expects inputs"),  # would normalize across the batch
        (RMSNormalization(5, affine=False, name="bad"), (4, 6), r"bad#\d+ expects inputs"),
        (GroupNormalization(2, 4, name="bad"), (3, 6, 5), r"bad#\d+ expects inputs of shape \(N, 4, \.\.\.\)"),
        (InstanceNormalization(4, name="bad"), (4,), r"bad#\d+ expects inputs"),
        (LocalResponseNormalization(3, name="bad"), (4,), r"bad#\d+ expects inputs of shape \(N, C, \.\.\.\)"),
    ],
)
def test_wrong_input_shapes_raise(layer, shape, match):
    with pytest.raises(ValueError, match=match):
        layer.forward(np.zeros(shape))


# ---------------------------------------------------------------------- config


def test_configs_round_trip(case):
    factory, _, _ = case
    layer = factory()
    config = layer.get_config()
    assert Module.from_type(layer.type)(**config).get_config() == config


def test_configs():
    assert LayerNormalization((3, 4)).get_config() == {"normalized_shape": [3, 4], "eps": 1e-5, "affine": True}
    assert RMSNormalization(5).get_config() == {"normalized_shape": [5], "eps": 1e-6, "affine": True}
    assert GroupNormalization(2, 4).get_config() == {"num_groups": 2, "num_channels": 4, "eps": 1e-5, "affine": True}
    assert InstanceNormalization(4).get_config() == {"num_features": 4, "eps": 1e-5, "affine": False}
    assert LocalResponseNormalization(5).get_config() == {"size": 5, "alpha": 1e-4, "beta": 0.75, "k": 1.0}


# ---------------------------------------------------------------------- in a model


def test_transformer_style_block_trains_and_saves(tmp_path, rng):
    from blazey.model import Model
    from blazey.model.modules.flow import Input, Output
    from blazey.model.modules.layer import Linear

    x = Input(name="x")
    x.link(Linear(4, 6)).link(norm := LayerNormalization(6)).link(RMSNormalization(6)).link(Output(name="y"))
    norm.params["w"][...] = rng.normal(size=6)
    model = Model(x)
    model.save(tmp_path / "net")
    restored = Model.load(tmp_path / "net")
    data = {"x": rng.normal(size=(2, 3, 4)).astype(DTYPE)}
    np.testing.assert_array_equal(model.forward(data)["y"], restored.forward(data)["y"])
