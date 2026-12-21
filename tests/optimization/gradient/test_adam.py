import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.layer import Linear
from blazey.optimization import Adam, GradientOptimizer, Optimizer
from blazey.optimization.gradient.regularization import L2


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


def make_modules() -> dict:
    np.random.seed(0)
    return {"linear.0": Linear(4, 3), "linear.1": Linear(3, 2)}


def fill_grads(modules: dict, rng: np.random.Generator):
    """Random gradients, as if a backward pass had just run."""
    for module in modules.values():
        for g in module.grads.values():
            g[...] = rng.normal(size=g.shape)


def reference_adam(w, grads, lr, beta1=0.9, beta2=0.999, eps=1e-8, amsgrad=False, weight_decay=0.0, decoupled=False):
    """torch.optim.Adam / AdamW written out step by step (weight_decay = L2 gamma), float64."""
    w = w.astype(np.float64)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    v_max = np.zeros_like(w)
    for t, g in enumerate(grads, start=1):
        if decoupled:
            w = w - lr * weight_decay * w
        elif weight_decay:
            g = g + weight_decay * w
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g ** 2
        if amsgrad:
            v_max = np.maximum(v_max, v)
        denominator = np.sqrt((v_max if amsgrad else v) / (1 - beta2 ** t)) + eps
        w = w - lr / (1 - beta1 ** t) * m / denominator
    return w


CONFIGS = [
    dict(),
    dict(beta1=0.5, beta2=0.9),
    dict(amsgrad=True),
    dict(weight_decay=0.1),
    dict(weight_decay=0.1, decoupled=True),  # AdamW
    dict(amsgrad=True, weight_decay=0.1, decoupled=True),
]


# ---------------------------------------------------------------------- identity


def test_registration():
    assert Optimizer.from_type("optimizer.gradient.adam") is Adam
    optimizer = Adam(make_modules())
    assert isinstance(optimizer, GradientOptimizer)
    assert optimizer.family == "gradient"


# ---------------------------------------------------------------------- math


@pytest.mark.parametrize("config", CONFIGS, ids=lambda c: ",".join(c) or "plain")
def test_matches_reference(config):
    modules = make_modules()
    weight_decay = config.pop("weight_decay", 0.0)
    decoupled = config.pop("decoupled", False)
    optimizer = Adam(
        modules,
        lr=0.01,
        regularizer=L2(gamma=weight_decay) if weight_decay else None,
        decouple_regularization=decoupled,
        **config,
    )

    initial = {p["key"]: p["param"].copy() for p in optimizer.params}
    history = {p["key"]: list() for p in optimizer.params}
    rng = np.random.default_rng(1)
    for _ in range(10):
        fill_grads(modules, rng)
        for p in optimizer.params:
            history[p["key"]].append(p["grad"].astype(np.float64))
        optimizer.step()

    assert optimizer.steps == 10
    for p in optimizer.params:
        decay = weight_decay if p["regularized"] else 0.0  # biases are never regularized
        expected = reference_adam(initial[p["key"]], history[p["key"]], 0.01, weight_decay=decay, decoupled=decoupled, **config)
        assert p["param"].dtype == DTYPE
        np.testing.assert_allclose(p["param"], expected, rtol=1e-5, atol=1e-6)


def test_first_step_is_lr_times_sign():
    """At t = 1 the bias corrections cancel: m / sqrt(v) = g / |g|, so every param moves by lr (up to eps)."""
    modules = make_modules()
    optimizer = Adam(modules, lr=0.01)
    fill_grads(modules, np.random.default_rng(1))
    before = [p["param"].copy() for p in optimizer.params]
    optimizer.step()
    for p, w in zip(optimizer.params, before):
        np.testing.assert_allclose(w - p["param"], 0.01 * np.sign(p["grad"]), rtol=1e-4)


def test_state():
    modules = make_modules()
    optimizer = Adam(modules, amsgrad=True)
    fill_grads(modules, np.random.default_rng(1))
    grads = [p["grad"].copy() for p in optimizer.params]
    optimizer.step()

    for p, g in zip(optimizer.params, grads):
        state = optimizer.state[p["key"]]
        assert set(state) == {"first_moment", "second_moment", "max_second_moment"}
        assert all(buffer.dtype == DTYPE for buffer in state.values())
        np.testing.assert_array_equal(p["grad"], g)  # grads untouched
    assert set(Adam(make_modules()).state["linear.0.w"]) == set()  # buffers are created on the first step


def test_resume_from_state():
    """Stopping after 3 steps and resuming from get_state gives the same params as an uninterrupted run."""
    grads_rng = np.random.default_rng(1)
    grads = [[grads_rng.normal(size=p.shape) for m in make_modules().values() for p in m.params.values()] for _ in range(6)]

    def run(optimizer, steps):
        for step in steps:
            for p, g in zip(optimizer.params, grads[step]):
                p["grad"][...] = g
            optimizer.step()

    full = Adam(make_modules(), lr=0.01, amsgrad=True)
    run(full, range(6))

    modules = make_modules()
    first = Adam(modules, lr=0.01, amsgrad=True)
    run(first, range(3))
    resumed = Adam(modules, lr=0.01, amsgrad=True)
    resumed.load_state(first.get_state())
    run(resumed, range(3, 6))

    assert resumed.steps == 6
    for a, b in zip(full.params, resumed.params):
        np.testing.assert_array_equal(a["param"], b["param"])


def test_reduces_loss():
    """Least squares on a Linear layer: Adam must lower the loss."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(32, 4)).astype(DTYPE)
    y = x @ rng.normal(size=(4, 1)).astype(DTYPE)
    layer = Linear(4, 1)
    layer.train()
    optimizer = Adam({"linear": layer}, lr=0.05)

    losses = list()
    for _ in range(200):
        r = layer.forward(x) - y
        losses.append(float(np.mean(r ** 2)))
        optimizer.zero_grads()
        layer.gradients(2 * r / len(x))
        optimizer.step()

    assert losses[-1] < 0.01 * losses[0]


# ---------------------------------------------------------------------- config


def test_config_round_trip():
    optimizer = Adam(make_modules(), lr=0.01, beta1=0.8, amsgrad=True, regularizer=L2(gamma=0.1), decouple_regularization=True)
    config = optimizer.get_config()
    assert Optimizer.from_type(optimizer.type)(make_modules(), **config).get_config() == config


@pytest.mark.parametrize("kwargs", [dict(lr=0.0), dict(beta1=1.0), dict(beta2=-0.1), dict(eps=0.0)])
def test_rejects_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        Adam(make_modules(), **kwargs)
