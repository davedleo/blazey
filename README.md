# Blazey: Efficient Deep Learning with Numpy

## About

Blazey is a coding exercise: a lightweight, graph-based deep learning package written from scratch in NumPy, built to keep coding skills sharp. It favours readable, explicit code over feature coverage: every forward and backward pass is written by hand, and there is no autograd.

### How it is built

Development is a loop between the author and a coding agent, with the author keeping ownership of the design:

1. **Skeleton (author).** The author designs and writes each component: the class structure, the API and a first implementation.
2. **Review (assistant).** The assistant reviews the skeleton for correctness (math, gradients, shapes, edge cases) and design, explains every issue it finds, then fixes it, formats it to the repo style and adds unit tests. Gradients are always verified numerically (`tests/gradcheck.py`).
3. **Second review (author).** The author reviews what the assistant changed, questions the choices and accepts or reverts them. Design decisions stay with the author: the assistant proposes, it doesn't decide.

### Conventions

- **Types.** Every registered class has a type key `<family>.<name>` (`layer.linear`, `initializer.gaussian`), where families are unique across the project ([blazey/registry.py](blazey/registry.py)). Defining a class with `type=...` registers it, so a saved config can rebuild it from plain JSON.
- **Base classes by role.** Layers, activations, flows and losses each have a base class, even when their logic is similar, because their jobs differ. Abstract bases are never registered.
- **Public method wraps an abstract hook.** For example, `forward()` wraps `function()` and `initialize()` wraps `sample()`. Subclasses implement only the hook, which contains the math.
- **Configs.** `get_config()` returns JSON-serializable constructor arguments, and `cls(**config)` rebuilds the object.
- **In-place state.** Parameters, gradients and buffers are updated in place, so references held by optimizers stay valid. Gradients are accumulated with `+=` and never reassigned.
- **Decisions use state, not kind.** Optimizers and saving look at `params` and `buffers`, never at `kind`.
- **Tests.** Every component has unit tests, and every `gradients` is checked against finite differences.

## Installation

```bash
pip install -e .          # editable: changes to the source are picked up without reinstalling
pip install -e ".[dev]"   # also installs pytest
```

```python
import blazey as bz

bz.model.modules.Module
bz.model.modules.layer.initialization.XavierUniform
```

## Modules

Every building block (layer, activation, flow, loss) is a node of a computational graph and extends `Module` ([blazey/model/modules/module.py](blazey/model/modules/module.py)).

### Identity

| Attribute | Meaning | Example |
|---|---|---|
| `type` | concrete class, set at class definition | `"layer.linear"` |
| `kind` | family, first segment of `type` | `"layer"` |
| `id` | unique runtime counter, not stable across runs | `17` |
| `name` | readable, unique within a model, stable across runs (key for saving) | `"linear_2"` |

### Writing a module

Declare the type in the class signature (this also registers the class, so `Module.from_type("layer.linear")` returns it), then implement two methods:

- `function(*x)`: forward math, one array per input in `prev` order.
- `gradients(dy)`: backward math. Read the cached `self.x` (tuple of inputs) and `self.y` (output), accumulate (`+=`) into `self.grads`, and return one gradient per input in `prev` order. `dy` is `None` for losses.

```python
class Linear(Module, type="layer.linear"):

    def __init__(self, n_in: int, n_out: int, name: str | None = None):
        super().__init__(name)
        self._add_param("W", np.random.randn(n_in, n_out) * np.sqrt(2 / n_in))
        self._add_param("b", np.zeros(n_out))

    def function(self, x: np.ndarray) -> np.ndarray:
        return x @ self.params["W"] + self.params["b"]

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        self.grads["W"] += x.T @ dy
        self.grads["b"] += dy.sum(axis=0)
        return dy @ self.params["W"].T

    def get_config(self) -> dict:
        return {"n_in": self.params["W"].shape[0], "n_out": self.params["W"].shape[1]}
```

Use `_add_param` for trainable arrays (cast to `float32`, zero gradient allocated) and `_add_buffer` for non-trainable state (e.g. running statistics).

### Graph

`a.link(b)` connects `a -> b` and returns `b`, so links can be chained: `a.link(b).link(c)`.

- `prev` is ordered: the order of the `link` calls defines the order of the inputs of `function`.
- Duplicate edges are allowed (`a.link(add); a.link(add)` computes `a + a`).
- A loss takes exactly one input (aggregate with a flow module first) and can't feed other modules.

### Forward and backward

In training mode (`train()`), `forward` caches references (not copies) to the inputs and output. `eval()` disables caching and frees the cache.

Backpropagation visits the modules in reverse topological order:

1. each consumer in `next` calls `accumulate(d)` on the module, contributions are summed into `dy`;
2. `backward()` runs once on the total and pushes one gradient per input to `prev`;
3. losses start the chain, multiple losses are summed at the modules they share.

A module that received no gradient (not on a path to a loss) is skipped.

### State

- `get_params`, `get_buffers`, `get_grads` return the dict itself (references, so optimizers update in place); pass `copy=True` for independent copies.
- `load_params`, `load_buffers` write into the existing arrays in place, check shapes and, with `strict=True` (default), raise on missing or unexpected keys.
- `zero_grads()` resets gradients in place, `clear()` drops the cached activations.

## Tests

```bash
pytest tests
```
