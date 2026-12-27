"""
Library-wide float32 guarantee, checked on every registered class so new modules and initializers are
covered automatically: a module with required constructor arguments must be added to MODULE_SPECS.
"""

import numpy as np
import pytest

import blazey  # noqa: F401  (imports every package, registering all classes)
from blazey.dtype import DTYPE
from blazey.model.modules.module import Module
from blazey.model.modules.layer.initialization import Initializer


# type -> (factory, input shape). Modules missing here are built with no arguments and fed (4, 5)
MODULE_SPECS = {
    "module.layer.linear": (lambda cls: cls(5, 3), (4, 5)),
    "module.layer.batch_normalization": (lambda cls: cls(5), (4, 5)),
    "module.layer.bilinear": (lambda cls: cls(5, 5, 3), (4, 5)),  # both inputs get the same (4, 5) array
    "module.layer.layer_normalization": (lambda cls: cls(5), (4, 5)),
    "module.layer.rms_normalization": (lambda cls: cls(5), (4, 5)),
    "module.layer.group_normalization": (lambda cls: cls(2, 4), (3, 4, 5)),
    "module.layer.instance_normalization": (lambda cls: cls(4, affine=True), (3, 4, 5)),
    "module.layer.local_response_normalization": (lambda cls: cls(3), (3, 4, 5)),
    "module.flow.reshape": (lambda cls: cls((5, 1)), (4, 5)),
    "module.flow.permute": (lambda cls: cls((0, 2, 1)), (4, 5, 3)),
    "module.flow.slice": (lambda cls: cls(1, 3), (4, 5)),
    "module.activation.power": (lambda cls: cls(1.5), (4, 5)),
    "module.activation.threshold": (lambda cls: cls(0.1, -2.0), (4, 5)),
    "module.activation.glu": (lambda cls: cls(), (4, 6)),
}
# Modules defined for x >= 0 only, fed |x|
NON_NEGATIVE = {"module.activation.log", "module.activation.power"}
DEFAULT_SPEC = (lambda cls: cls(), (4, 5))

# Only the library's classes (test files register helper classes too)
MODULE_TYPES = sorted(k for k, cls in Module._registry.items() if cls.__module__.startswith("blazey."))
INITIALIZER_TYPES = sorted(k for k, cls in Initializer._registry.items() if cls.__module__.startswith("blazey."))


def _build(key):
    factory, shape = MODULE_SPECS.get(key, DEFAULT_SPEC)
    try:
        module = factory(Module.from_type(key))
    except TypeError as e:
        pytest.fail(f"{key} needs constructor arguments, add it to MODULE_SPECS ({e})")
    return module, shape


def _arrays(out):
    return out if isinstance(out, tuple) else (out,)


@pytest.mark.parametrize("key", MODULE_TYPES)
def test_module_state_is_dtype(key):
    module, _ = _build(key)
    for group in ("params", "grads", "buffers"):
        for k, v in getattr(module, group).items():
            assert v.dtype == DTYPE, f"{key}.{group}['{k}'] is {v.dtype}"
    assert module.regularized <= module.params.keys(), f"{key} flags keys that aren't params"


@pytest.mark.parametrize("key", MODULE_TYPES)
def test_module_keeps_dtype_through_forward_and_backward(key):
    module, shape = _build(key)
    module.train()
    x = np.random.default_rng(0).normal(size=shape).astype(DTYPE)
    if key in NON_NEGATIVE:
        x = np.abs(x)
    # One array per declared input (losses take y_true and y_pred), sources and variadic flows get one
    inputs = [x] * (module._n_inputs or max(module._min_inputs, 1))
    if key == "module.loss.cross_entropy":  # targets must be distributions
        inputs[0] = np.full(shape, 1.0 / shape[-1], dtype=DTYPE)
    elif key == "module.loss.categorical_cross_entropy":  # targets are integer labels
        inputs[0] = np.zeros(shape[:-1], dtype=np.int64)
    y = module.forward(*inputs)
    assert y.dtype == DTYPE, f"{key} forward returned {y.dtype}"

    dy = None if module.family == "loss" else np.ones_like(y)
    for d in _arrays(module.gradients(dy)):
        if d is not None:
            assert d.dtype == DTYPE, f"{key} gradients returned {d.dtype}"
    for k, g in module.grads.items():
        assert g.dtype == DTYPE, f"{key}.grads['{k}'] became {g.dtype}"
    for k, b in module.buffers.items():
        assert b.dtype == DTYPE, f"{key}.buffers['{k}'] became {b.dtype}"


def test_float64_values_are_cast_on_registration_and_load():
    module, _ = _build("module.layer.batch_normalization")
    module.load_params({k: np.ones(v.shape, dtype=np.float64) for k, v in module.params.items()})
    module.load_buffers({k: np.ones(v.shape, dtype=np.float64) for k, v in module.buffers.items()})
    assert all(v.dtype == DTYPE for v in (*module.params.values(), *module.buffers.values()))


@pytest.mark.parametrize("key", INITIALIZER_TYPES)
def test_initializers_return_dtype(key):
    sample = Initializer.from_type(key)().initialize((6, 4))
    assert sample.dtype == DTYPE, f"{key} returned {sample.dtype}"
    assert sample.flags.c_contiguous
