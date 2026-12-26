import numpy as np

from blazey.model.modules.module import Module


def numerical_gradient(f, a: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central differences of the scalar f() w.r.t. every entry of a (modified in place, then restored)."""
    g = np.zeros_like(a)
    for i in np.ndindex(a.shape):
        old = a[i]
        a[i] = old + eps
        plus = f()
        a[i] = old - eps
        minus = f()
        a[i] = old
        g[i] = (plus - minus) / (2 * eps)
    return g


def check_gradients(module: Module, x: np.ndarray, seed: int = 0) -> dict[str, float]:
    """
    Compares the analytic gradients of a single-input module (w.r.t. x and every parameter) with central
    differences of the loss sum(y * r), r random. Parameters are cast to float64 for precision.
    Returns the max absolute error per key ("x" and the parameter names).
    """
    for state in (module.params, module.grads):
        for k in state:
            state[k] = state[k].astype(np.float64)

    module.train()
    r = np.random.default_rng(seed).normal(size=module.forward(x).shape)

    module.zero_grads()
    dx = module.gradients(r)
    analytic = {"x": dx, **{k: g.copy() for k, g in module.grads.items()}}

    def loss() -> float:
        return float(np.sum(module.function(x) * r))

    numeric = {"x": numerical_gradient(loss, x)}
    for k, p in module.params.items():
        numeric[k] = numerical_gradient(loss, p)

    return {k: float(np.abs(analytic[k] - numeric[k]).max()) for k in analytic}


def check_input_gradients(module: Module, xs: list[np.ndarray], seed: int = 0) -> list[float]:
    """
    Compares the analytic input gradients of a multi-input module without parameters (flows) with central
    differences of the loss sum(y * r), r random. Returns the max absolute error per input.
    """
    module.train()
    r = np.random.default_rng(seed).normal(size=module.forward(*xs).shape)
    analytic = module.gradients(r)

    def loss() -> float:
        return float(np.sum(module.function(*xs) * r))

    return [float(np.abs(a - numerical_gradient(loss, x)).max()) for x, a in zip(xs, analytic)]
