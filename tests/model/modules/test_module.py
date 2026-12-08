import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.module import Module


# ---------------------------------------------------------------------- test modules
# Types carry a "_test" suffix so they never clash with the real modules in the registry.


class Identity(Module, type="module.flow.identity_test"):

    def function(self, x: np.ndarray) -> np.ndarray:
        return x

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        return dy


class Linear(Module, type="module.layer.linear_test"):

    def __init__(self, n_in: int, n_out: int, seed: int = 0, name: str | None = None):
        super().__init__(name)
        rng = np.random.default_rng(seed)
        self._add_param("W", rng.normal(size=(n_in, n_out)))
        self._add_param("b", rng.normal(size=(n_out,)))

    def function(self, x: np.ndarray) -> np.ndarray:
        return x @ self.params["W"] + self.params["b"]

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        self.grads["W"] += x.T @ dy
        self.grads["b"] += dy.sum(axis=0)
        return dy @ self.params["W"].T


class Tanh(Module, type="module.activation.tanh_test"):

    def function(self, x: np.ndarray) -> np.ndarray:
        return np.tanh(x)

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        return dy * (1 - self.y ** 2)


class Add(Module, type="module.flow.add_test"):

    _n_inputs = None

    def function(self, *x: np.ndarray) -> np.ndarray:
        return sum(x)

    def gradients(self, dy: np.ndarray) -> tuple[np.ndarray, ...]:
        # Same array for every input on purpose: accumulate must not modify it in place
        return tuple(dy for _ in self.prev)


class Mul(Module, type="module.flow.mul_test"):

    _n_inputs = 2

    def function(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a * b

    def gradients(self, dy: np.ndarray) -> tuple[np.ndarray, ...]:
        a, b = self.x
        return dy * b, dy * a


class Target(Module, type="module.flow.target_test"):
    """Source that ignores the data fed to sources and returns a fixed array (stands in for Input(y))."""

    _n_inputs = 0

    def __init__(self, value: np.ndarray):
        super().__init__()
        self.value = value

    def function(self, *x: np.ndarray) -> np.ndarray:
        return self.value

    def gradients(self, dy: np.ndarray) -> tuple:
        return ()


class MSE(Module, type="module.loss.mse_test"):

    _n_inputs = 2
    _is_sink = True

    def function(self, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        return ((y_pred - y_true) ** 2).mean()

    def gradients(self, dy: None) -> tuple[None, np.ndarray]:
        y_true, y_pred = self.x
        return None, 2 * (y_pred - y_true) / y_pred.size


def mse(target: np.ndarray) -> tuple[Target, MSE]:
    """Loss with its target already linked as prev[0]: link the prediction next."""
    t, loss = Target(target), MSE()
    t.link(loss)
    return t, loss


# ---------------------------------------------------------------------- helpers


def run_forward(order: list[Module], x: np.ndarray) -> dict[Module, np.ndarray]:
    """Runs the modules in topological order, sources receive x."""
    out = dict()
    for m in order:
        out[m] = m.forward(*([x] if not m.prev else [out[p] for p in m.prev]))
    return out


def total_loss(order: list[Module], x: np.ndarray) -> float:
    out = run_forward(order, x)
    return float(sum(out[m] for m in order if m.family == "loss"))


def run_backward(order: list[Module], x: np.ndarray):
    for m in order:
        m.train()
        m.clear()
        m.zero_grads()
    run_forward(order, x)
    for m in reversed(order):
        m.backward()


def numerical_grad(order: list[Module], x: np.ndarray, param: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    grad = np.zeros_like(param, dtype=np.float64)
    for i in np.ndindex(param.shape):
        original = param[i]
        param[i] = original + eps
        plus = total_loss(order, x)
        param[i] = original - eps
        minus = total_loss(order, x)
        param[i] = original
        grad[i] = (plus - minus) / (2 * eps)
    return grad


def assert_grads_match(order: list[Module], x: np.ndarray):
    run_backward(order, x)
    for m in order:
        for k, g in m.get_grads(copy=True).items():
            expected = numerical_grad(order, x, m.params[k])
            np.testing.assert_allclose(g, expected, rtol=1e-2, atol=1e-3, err_msg=f"{m}.{k}")


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


# ---------------------------------------------------------------------- registration & identity


def test_subclass_registration():
    assert Linear.from_type("module.layer.linear_test") is Linear
    assert Linear(2, 2).type == "module.layer.linear_test"
    assert Linear(2, 2).family == "layer"
    assert MSE(np.zeros(1)).family == "loss"


def test_duplicate_type_raises():
    with pytest.raises(ValueError):
        class Duplicate(Module, type="module.layer.linear_test"):
            def function(self, x): return x
            def gradients(self, dy): return dy


def test_intermediate_base_is_not_registered():
    class Layer(Module):
        pass

    assert Layer._family == "module"
    assert Layer not in Module._registry.values()


def test_unknown_type_raises():
    with pytest.raises(KeyError):
        Module.from_type("module.layer.does_not_exist")


def test_ids_are_unique_and_increasing():
    a, b = Identity(), Identity()
    assert b.id > a.id


def test_name():
    m = Identity(name="first")
    assert m.name == "first"
    m.name = "renamed"
    assert m.name == "renamed"
    assert str(m) == f"renamed#{m.id}"
    assert str(Identity()).startswith("module.flow.identity_test#")
    assert "Identity" in repr(m)


def test_has_params():
    assert Linear(2, 2).has_params
    assert not Identity().has_params


# ---------------------------------------------------------------------- graph


def test_link_order_and_chaining():
    a, b, c = Identity(), Identity(), Add()
    assert a.link(c) is c
    b.link(c)
    assert c.prev == [a, b]
    assert a.next == [c] and b.next == [c]


def test_link_allows_duplicate_edges():
    a, add = Identity(), Add()
    a.link(add)
    a.link(add)
    assert add.prev == [a, a]
    assert a.next == [add, add]


def test_link_respects_declared_inputs():
    a, b, c = Identity(), Identity(), Identity()
    a.link(c)
    with pytest.raises(ValueError, match="takes 1 input"):
        b.link(c)
    assert c.prev == [a] and b.next == []  # a rejected link leaves both modules untouched


def test_link_any_number_of_inputs():
    add = Add()
    sources = [Identity() for _ in range(5)]
    for m in sources:
        m.link(add)
    assert add.prev == sources


def test_link_into_source_raises():
    with pytest.raises(ValueError, match="takes 0 input"):
        Identity().link(Target(np.zeros(1)))


def test_loss_takes_two_inputs():
    t, loss = mse(np.zeros(1))
    a, b = Identity(), Identity()
    a.link(loss)
    assert loss.prev == [t, a]
    with pytest.raises(ValueError, match="takes 2 input"):
        b.link(loss)


def test_sink_cannot_feed_other_modules():
    with pytest.raises(ValueError, match="can't feed"):
        MSE().link(Identity())


def test_none_gradient_is_not_pushed(rng):
    t, loss = mse(rng.normal(size=3))
    pred = Identity()
    pred.link(loss)
    for m in (t, pred, loss):
        m.train()
    loss.forward(t.forward(), pred.forward(rng.normal(size=3)))
    dx = loss.backward()  # sink: runs with dy None
    assert dx[0] is None and t.dy is None
    np.testing.assert_allclose(pred.dy, dx[1])


# ---------------------------------------------------------------------- forward


def test_forward_does_not_cache_in_eval(rng):
    m = Identity()
    m.forward(rng.normal(size=(2, 3)))
    assert m.x is None and m.y is None


def test_forward_caches_references_in_training(rng):
    m = Identity()
    m.train()
    x = rng.normal(size=(2, 3))
    y = m.forward(x)
    assert m.is_training
    assert m.x[0] is x
    assert m.y is y


def test_zero_dy_keeps_the_forward_cache(rng):
    m = Identity()
    m.train()
    m.forward(rng.normal(size=3))
    m.accumulate(np.ones(3))
    m.zero_dy()
    assert m.dy is None and m.x is not None and m.y is not None


def test_eval_clears_cache(rng):
    m = Identity()
    m.train()
    m.forward(rng.normal(size=(2, 3)))
    m.accumulate(np.ones((2, 3)))
    m.eval()
    assert not m.is_training
    assert m.x is None and m.y is None and m.dy is None


def test_multiple_inputs_follow_prev_order(rng):
    a, b = rng.normal(size=3), rng.normal(size=3)
    m = Mul()
    m.train()
    m.forward(a, b)
    assert m.x[0] is a and m.x[1] is b


# ---------------------------------------------------------------------- backward


def test_accumulate_sums_contributions():
    m = Identity()
    m.accumulate(np.full(3, 1.0))
    m.accumulate(np.full(3, 2.0))
    np.testing.assert_array_equal(m.dy, np.full(3, 3.0))


def test_accumulate_does_not_modify_received_arrays():
    m = Identity()
    first = np.ones(3)
    m.accumulate(first)
    m.accumulate(np.ones(3))
    np.testing.assert_array_equal(first, np.ones(3))


def test_backward_without_cache_raises():
    m = Identity()
    m.accumulate(np.ones(3))
    with pytest.raises(RuntimeError):
        m.backward()


def test_backward_without_dy_is_skipped(rng):
    m = Identity()
    m.train()
    m.forward(rng.normal(size=3))
    assert m.backward() is None


def test_backward_dispatches_to_prev(rng):
    a, b, mul = Identity(), Identity(), Mul()
    a.link(mul)
    b.link(mul)
    xa, xb = rng.normal(size=3), rng.normal(size=3)
    mul.train()
    mul.forward(xa, xb)
    mul.accumulate(np.ones(3))
    dx = mul.backward()
    assert len(dx) == 2
    np.testing.assert_allclose(a.dy, xb)
    np.testing.assert_allclose(b.dy, xa)


def test_duplicate_edge_sends_two_contributions(rng):
    a, add = Identity(), Add()
    a.link(add)
    a.link(add)
    add.train()
    add.forward(np.zeros(3), np.zeros(3))
    add.accumulate(np.ones(3))
    add.backward()
    np.testing.assert_array_equal(a.dy, np.full(3, 2.0))


def test_gradients_chain(rng):
    """x -> linear -> tanh -> linear -> loss <- target"""
    l1, act, l2 = Linear(4, 5, seed=1), Tanh(), Linear(5, 3, seed=2)
    t, loss = mse(rng.normal(size=(6, 3)))
    l1.link(act).link(l2).link(loss)
    assert_grads_match([t, l1, act, l2, loss], rng.normal(size=(6, 4)))


def test_gradients_fan_out_and_duplicate_edge(rng):
    """x -> linear -> tanh -> {linear, add (twice)} -> add -> loss"""
    l1, act, l2, add = Linear(3, 3, seed=1), Tanh(), Linear(3, 3, seed=2), Add()
    t, loss = mse(rng.normal(size=(4, 3)))
    l1.link(act).link(l2).link(add)
    act.link(add)
    act.link(add)
    add.link(loss)
    assert_grads_match([t, l1, act, l2, add, loss], rng.normal(size=(4, 3)))


def test_gradients_multiple_losses(rng):
    """shared trunk with two heads, each with its own loss: gradients of L1 + L2"""
    trunk, act = Linear(4, 4, seed=1), Tanh()
    head1, head2 = Linear(4, 2, seed=2), Linear(4, 3, seed=3)
    t1, loss1 = mse(rng.normal(size=(5, 2)))
    t2, loss2 = mse(rng.normal(size=(5, 3)))
    trunk.link(act)
    act.link(head1).link(loss1)
    act.link(head2).link(loss2)
    assert_grads_match([t1, t2, trunk, act, head1, head2, loss1, loss2], rng.normal(size=(5, 4)))


def test_param_grads_accumulate_across_backward_calls(rng):
    l1 = Linear(3, 2)
    t, loss = mse(rng.normal(size=(4, 2)))
    l1.link(loss)
    x = rng.normal(size=(4, 3))
    run_backward([t, l1, loss], x)
    once = l1.get_grads(copy=True)

    for m in (t, l1, loss):
        m.clear()
    run_forward([t, l1, loss], x)
    loss.backward()
    l1.backward()
    for k, g in l1.get_grads().items():
        np.testing.assert_allclose(g, 2 * once[k], rtol=1e-5)


# ---------------------------------------------------------------------- state


def test_add_param_casts_and_allocates_grads():
    m = Linear(3, 2)
    for k, p in m.get_params().items():
        assert p.dtype == DTYPE
        assert m.grads[k].shape == p.shape
        assert not m.grads[k].any()


def test_add_param_regularized_flag():
    m = Identity()
    assert m.regularized == set()
    m._add_param("w", np.ones(3), regularized=True)
    m._add_param("b", np.zeros(3))  # default: not regularized
    assert m.regularized == {"w"}


def test_getters_return_references_by_default():
    m = Linear(3, 2)
    assert m.get_params() is m.params
    assert m.get_grads() is m.grads
    assert m.get_buffers() is m.buffers


def test_getters_copy():
    m = Linear(3, 2)
    m._add_buffer("running", np.ones(2))
    for getter, state in ((m.get_params, m.params), (m.get_grads, m.grads), (m.get_buffers, m.buffers)):
        copied = getter(copy=True)
        assert copied is not state
        for k, v in copied.items():
            assert v is not state[k]
            np.testing.assert_array_equal(v, state[k])
            v += 1
            assert not np.array_equal(v, state[k])


def test_zero_grads_in_place():
    m = Linear(3, 2)
    ref = m.grads["W"]
    ref += 1
    m.zero_grads()
    assert m.grads["W"] is ref
    assert not ref.any()


def test_load_params_in_place():
    m = Linear(3, 2)
    ref = m.params["W"]
    new = {"W": np.full((3, 2), 7.0), "b": np.zeros(2)}
    m.load_params(new)
    assert m.params["W"] is ref
    np.testing.assert_array_equal(ref, new["W"])
    assert ref.dtype == DTYPE


def test_load_params_roundtrip():
    src, dst = Linear(3, 2, seed=1), Linear(3, 2, seed=2)
    dst.load_params(src.get_params(copy=True))
    for k in src.params:
        np.testing.assert_array_equal(dst.params[k], src.params[k])


def test_load_params_strict():
    m = Linear(3, 2)
    with pytest.raises(KeyError):
        m.load_params({"W": np.zeros((3, 2))})
    with pytest.raises(KeyError):
        m.load_params({"W": np.zeros((3, 2)), "b": np.zeros(2), "extra": np.zeros(1)})


def test_load_params_non_strict_ignores_unknown_keys():
    m = Linear(3, 2)
    b = m.params["b"].copy()
    m.load_params({"W": np.zeros((3, 2)), "extra": np.zeros(1)}, strict=False)
    assert not m.params["W"].any()
    np.testing.assert_array_equal(m.params["b"], b)


def test_load_params_shape_mismatch_raises():
    m = Linear(3, 2)
    with pytest.raises(ValueError):
        m.load_params({"W": np.zeros((2, 3)), "b": np.zeros(2)})


def test_load_buffers():
    m = Identity()
    m._add_buffer("running", np.zeros(4))
    ref = m.buffers["running"]
    m.load_buffers({"running": np.arange(4)})
    assert m.buffers["running"] is ref
    np.testing.assert_array_equal(ref, np.arange(4))
    assert m.get_buffers()["running"].dtype == DTYPE


# ---------------------------------------------------------------------- family fixed by a base class


def _define(base: type, type: str) -> type:
    class Concrete(base, type=type):
        def function(self, x): return x
        def gradients(self, dy): return dy
    return Concrete


def test_base_family_is_inherited():
    class Activation(Module):
        _family = "activation"

    cls = _define(Activation, "module.activation.identity_family_test")
    assert cls._family == "activation"
    assert cls(name=None).family == "activation"


def test_base_family_rejects_other_prefix():
    class Activation(Module):
        _family = "activation"

    with pytest.raises(ValueError):
        _define(Activation, "module.loss.identity_family_test")
    assert "module.loss.identity_family_test" not in Module._registry


def test_registered_parent_fixes_family():
    parent = _define(Module, "module.flow.parent_family_test")
    _define(parent, "module.flow.child_family_test")  # same family: fine
    with pytest.raises(ValueError):
        _define(parent, "module.layer.child_family_test")


def test_invalid_base_family_raises():
    with pytest.raises(ValueError):
        class Typo(Module):
            _family = "layr"


def test_real_layers_are_consistent():
    from blazey.model.modules.layer import BatchNormalization, Layer, Linear

    assert Layer._family == "layer"
    for cls in (Linear, BatchNormalization):
        assert cls._family == "layer" and cls._type.startswith("module.layer.")
