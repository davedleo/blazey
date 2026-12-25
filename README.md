# Blazey: Efficient Deep Learning with Numpy

## About

Blazey is a coding exercise: a lightweight, graph-based deep learning package written from scratch in NumPy, built to keep coding skills sharp. It favours readable, explicit code over feature coverage: every forward and backward pass is written by hand, and there is no autograd.

### How it is built

Development is a loop between me and my coding agent, with me keeping ownership of the design:

1. **Skeleton (author).** I design and writes each component: the class structure, the API and a first implementation.
2. **Review (agent).** The agent reviews the skeleton for correctness (math, gradients, shapes, edge cases) and design, explains every issue it finds, then fixes it, formats it to the repo style and adds unit tests. Gradients are always verified numerically (`tests/gradcheck.py`).
3. **Second review (author).** I review what the agent changed, questions the choices and accepts or reverts them.

### Conventions

- **Types.** Every registered class has a type key that spells out its lineage, one segment per abstract base and then the concrete class: `Module → Layer → Linear` is `module.layer.linear`, and `Initializer → XavierNormal` is `initializer.xavier_normal`. The segments are the **root** (the hierarchy, which owns the registry), the **family** (the abstract base, for roots that have families) and the class name. Roots and families are listed once in [blazey/registry.py](blazey/registry.py), so keys are unique across the project. Defining a class with `type=...` registers it, so a saved config can rebuild it from plain JSON.
- **Base classes by role.** Layers, activations, flows and losses each have a base class, even when their logic is similar, because their jobs differ. Abstract bases are never registered.
- **Public method wraps an abstract hook.** For example, `forward()` wraps `function()` and `initialize()` wraps `sample()`. Subclasses implement only the hook, which contains the math.
- **Configs.** `get_config()` returns JSON-serializable constructor arguments, and `cls(**config)` rebuilds the object.
- **In-place state.** Parameters, gradients and buffers are updated in place, so references held by optimizers stay valid. Gradients are accumulated with `+=` and never reassigned.
- **float32 everywhere.** Every array the library creates is `DTYPE = float32` ([blazey/dtype.py](blazey/dtype.py)): `_add_param` and `_add_buffer` cast parameters and buffers, gradients are allocated with the same dtype, `load_params`/`load_buffers` cast in place, and `Initializer.initialize` casts the samples. float32 halves memory and roughly doubles the speed of matmuls and element-wise ops, and its precision is far below the noise of minibatch training. Constants must be representable next to 1 in float32 (`eps = 1e-7`, not `1e-12`), and plain Python floats never upcast float32 arrays (a float64 array or `np.float64` scalar does). Gradient checks run in float64. `tests/test_dtype.py` checks every registered class, so new ones are covered automatically.
- **Decisions use state, not family.** Optimizers and saving look at `params` and `buffers`, never at `family`.
- **Tests.** Every component has unit tests, and every `gradients` is checked against finite differences.

## Installation

```bash
pip install -e .          # editable: changes to the source are picked up without reinstalling
pip install -e ".[plot]"  # matplotlib, for model.plot (the HTML and DOT views need nothing)
pip install -e ".[dev]"   # also installs pytest and matplotlib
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
| `type` | class lineage `module.<family>.<name>`, set at class definition | `"module.layer.linear"` |
| `root` | first segment of `type`, always `"module"` | `"module"` |
| `family` | second segment of `type` (fixed by the base class, see below) | `"layer"` |
| `id` | unique runtime counter for debugging, not stable across runs, never saved | `17` |
| `name` | optional readable label | `"encoder"` |

`type`, `root` and `family` describe the class, so every instance shares them. `id` and `name` describe one instance. The `Model` will identify modules in its graph by `type` plus a per-model index (`module.layer.linear.0`).

### Base classes

Each family has an abstract base class that sets `_family`. A base class isn't registered (it has no `type`), and its subclasses must use types `module.<family>.<name>`: `class Foo(Layer, type="module.loss.foo")` raises at class definition.

| Base | Family | Implemented |
|---|---|---|
| `Layer` ([layer.py](blazey/model/modules/layer/layer.py)) | `layer` | `Linear`, `BatchNormalization` |
| `Activation` ([activation.py](blazey/model/modules/activation/activation.py)) | `activation` | `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `Softmax` |
| `Flow` ([flow.py](blazey/model/modules/flow/flow.py)) | `flow` | `Input`, `Output` |
| `Loss` ([loss.py](blazey/model/modules/loss/loss.py)) | `loss` | `MSE`, `CrossEntropy`, `CategoricalCrossEntropy` |

`Layer` adds `self.cache`, which holds the intermediate results that `gradients` needs beyond the cached `x` and `y`. It is filled only during a training forward and emptied by `clear()`.

`Flow` modules route arrays without learning. `Input` is the entry point of the graph and `Output` marks the arrays returned at inference, where only the ancestors of the outputs run, so the loss branch and the target `Input` are skipped. Both are O(1) identities that return a read-only view: no copy, but a module (or a user) writing into the data or into a prediction raises instead of corrupting the caller's array or a cached `y` that backward still needs. `Input` doesn't cast: data is converted to `float32` once, by the Dataset. `Input` keeps the gradient with respect to the data in `dy`.

`Loss` modules take the target first and the prediction second (`function(y_true, y_pred)`), and return a scalar averaged over the batch. The base accepts any number of inputs, so a loss can have more components (e.g. a mask), and each concrete loss declares its count (2 for `MSE` and the cross-entropies). `gradients(dy)` receives `None`, since the loss starts the chain, and returns one gradient per input, `None` for the target and any other input that needs none. Classification losses take logits and fuse the activation (the cross-entropies apply softmax themselves, so their gradient is `softmax(x) - y`). Both average over the samples (every axis but the last, the classes, so `(N, T, C)` sequences work too):

- `CategoricalCrossEntropy` takes integer class labels, one per sample (`(N,)` for `(N, C)` logits). It never builds the one-hot: the value gathers one log-probability per sample, and the gradient is the cached softmax with 1 subtracted at the true class, in place.
- `CrossEntropy` takes target distributions with the shape of the logits: one-hot, soft labels, label smoothing, mixup or distillation targets. Every row must sum to 1, since the gradient `softmax(x) - y` is exact only then: it is checked on every forward, so multi-hot targets raise instead of training on a wrong gradient.

`MSE` averages over all elements. Like `Layer`, `Loss` has a `cache` for what `gradients` needs (the softmax of the cross-entropies), filled only by a training forward. Softmax then goes on the inference branch only:

```python
x, y = Input(name="x"), Input(name="y")
logits = x.link(Linear(784, 128)).link(ReLU()).link(Linear(128, 10))

loss = CategoricalCrossEntropy()
y.link(loss)                                       # prev[0]: y_true, integer labels
logits.link(loss)                                  # prev[1]: y_pred
logits.link(Softmax()).link(Output(name="probs"))  # inference: the loss branch is skipped
```

### Writing a module

Subclass the base of the family and declare the type in the class signature. This also registers the class, so `Module.from_type("module.layer.linear")` returns it. Then implement:

- `function(*x)`: forward math, one array per input in `prev` order.
- `gradients(dy)`: backward math. Read the cached `self.x` (tuple of inputs), `self.y` (output) and, for layers, `self.cache`. Accumulate (`+=`, never `=`) into `self.grads`, and return one gradient per input in `prev` order, or `None` for an input that needs none (a loss target). `dy` is `None` for losses.
- `_n_inputs` (class attribute) if the module doesn't take exactly one input: `None` for any number, `0` for sources. Set `_is_sink = True` if it can't feed other modules.
- `get_config()`: JSON-serializable constructor arguments, so that `cls(**config)` rebuilds the module.

A simplified version of [Linear](blazey/model/modules/layer/linear.py):

```python
class Linear(Layer, type="module.layer.linear"):

    def __init__(
            self,
            in_features: int,
            out_features: int,
            w_init: Initializer | str | dict = "initializer.kaiming_uniform",
            name: str | None = None
    ):
        super().__init__(name)
        self.in_features = in_features
        self.out_features = out_features
        self.w_init = Initializer.get(w_init)
        self._add_param("w", self.w_init.initialize((in_features, out_features)))
        self._add_param("b", np.zeros(out_features))

    def function(self, x: np.ndarray) -> np.ndarray:
        return x @ self.params["w"] + self.params["b"]

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        # Leading axes (batch, sequence, ...) are flattened into one
        x_2d = x.reshape(-1, self.in_features)
        dy_2d = dy.reshape(-1, self.out_features)
        self.grads["w"] += x_2d.T @ dy_2d
        self.grads["b"] += dy_2d.sum(axis=0)
        return dy @ self.params["w"].T

    def get_config(self) -> dict:
        return {"in_features": self.in_features, "out_features": self.out_features, "w_init": self.w_init.to_config()}
```

Use `_add_param` for trainable arrays (cast to `float32`, zero gradient allocated, `regularized=True` to let the optimizer apply weight decay: weights yes, biases and norm parameters no) and `_add_buffer` for non-trainable state (cast to `float32`, e.g. running statistics). A module whose constructor has required arguments must be added to `MODULE_SPECS` in [tests/test_dtype.py](tests/test_dtype.py).

Every new module gets unit tests, with its gradients checked against finite differences by `check_gradients` ([tests/gradcheck.py](tests/gradcheck.py)).

## Initializers

Initializers ([layer/initialization/](blazey/model/modules/layer/initialization/)) create the starting values of layer parameters. They are registered the same way as modules, in their own registry, with two-segment types `initializer.<name>`. Initializers have no families, so `root` and `family` are both `"initializer"`. Layers accept an initializer in three forms, all resolved by `Initializer.get`:

```python
Linear(8, 3, w_init=XavierNormal(gain=0.5))                                    # instance
Linear(8, 3, w_init="initializer.xavier_normal")                               # type, default arguments
Linear(8, 3, w_init={"type": "initializer.xavier_normal", "gain": 0.5})        # config, as saved by to_config()
```

| Type | Distribution |
|---|---|
| `initializer.constant`, `initializer.zeros` | fixed value |
| `initializer.gaussian` | N(mean, std²) |
| `initializer.uniform` | U[low, high) |
| `initializer.variance_scaling` | std = gain / √fan, normal or uniform, with fan = fan_in, fan_out or their average |
| `initializer.xavier_normal`, `initializer.xavier_uniform` | variance scaling, fan = average, gain 1 |
| `initializer.kaiming_normal`, `initializer.kaiming_uniform` | variance scaling, fan = fan_in, gain √2 (ReLU) |
| `initializer.orthogonal` | (semi-)orthogonal matrix scaled by gain |

Fans follow the weight layouts: `(in, out)` for linear layers and `(out, in, *kernel)` for convolutions. To write a new initializer, implement `sample(shape)` and `get_config()`. Callers use `initialize(shape)`, which wraps `sample` and casts the result to `float32`. Randomness comes from the global NumPy generator, so call `np.random.seed` for reproducible runs.

### Graph

`a.link(b)` connects `a -> b` and returns `b`, so links can be chained: `a.link(b).link(c)`.

- `prev` is ordered: the order of the `link` calls defines the order of the inputs of `function`.
- Duplicate edges are allowed (`a.link(add); a.link(add)` computes `a + a`).
- Each class declares how many inputs it takes in `_n_inputs`, and `link` rejects any extra one. The default is 1 (layers, activations). The `Flow` and `Loss` bases accept any number, and concrete classes narrow it: `Input` takes 0, `Output` 1, `MSE` 2 (`y_true`, `y_pred`). Combining several arrays into one is the job of flows (`Add`, `Concatenate`, ...).
- Classes with `_is_sink = True` (losses, `Output`) can't feed other modules.
- The `Model` will check that the graph is complete: every module has all its declared inputs, and every module without `prev` is an `Input`.

### Forward and backward

In training mode (`train()`), `forward` caches references (not copies) to the inputs and output. `eval()` disables caching and frees the cache.

Backpropagation visits the modules in reverse topological order:

1. each consumer in `next` calls `accumulate(d)` on the module, contributions are summed into `dy`;
2. `backward()` runs once on the total and pushes one gradient per input to `prev`;
3. losses start the chain, multiple losses are summed at the modules they share.

A module that received no gradient (not on a path to a loss) is skipped, except sinks: a loss runs with `dy = None`, and `Output` pushes nothing back. A `None` input gradient (a loss target) isn't pushed, so the target's `Input` never receives one.

### State

- `get_params`, `get_buffers`, `get_grads` return the dict itself (references, so optimizers update in place); pass `copy=True` for independent copies.
- `load_params`, `load_buffers` write into the existing arrays in place, check shapes and, with `strict=True` (default), raise on missing or unexpected keys.
- `zero_grads()` resets gradients in place, `clear()` drops the cached activations.

## Model graph

`Graph` ([blazey/model/graph.py](blazey/model/graph.py)) is the structure of a model: modules, edges, order and keys. It holds no arrays and runs nothing (the `Model` runs it). It is built once from the named inputs, and is read-only afterwards: link more modules, then build a new graph.

```python
x, y = Input(name="x"), Input(name="y")
logits = x.link(Linear(4, 8)).link(ReLU()).link(Linear(8, 3))
y.link(loss := CategoricalCrossEntropy())
logits.link(loss)
logits.link(Softmax()).link(Output(name="probs"))

graph = Graph([x, y])
graph.modules        # {"module.flow.input.0": x, ..., "module.layer.linear.1": ..., "module.flow.output.0": ...}
graph.schedule({"x", "y"})   # every module: losses and outputs (training, validation)
graph.schedule({"x"})        # the loss branch and y skipped (inference)
```

- **Discovery:** every module reachable from the inputs through `next`, so outputs and losses are found, not listed.
- **Validation:** inputs are named and unique, every source is a listed `Input`, every module has its declared inputs, every branch ends in a sink (`Output` or loss), no cycles.
- **Order and keys:** topological (Kahn's algorithm), deterministic: inputs in the given order, then `next` in link order. Keys are `<type>.<index>`, counted per type along the order, so the same wiring always gets the same keys.
- **Schedule:** the data decides what runs, not the mode. `schedule(fed)` returns, in order, the ancestors of the sinks whose inputs are all fed. A branch that leads only to sinks that can't run is skipped. Cached per set of names.

## Model

`Model` ([blazey/model/model.py](blazey/model/model.py)) is the user API over a `Graph`: named data in, named results out. It never does math (the modules do) and runs modules in one place only (`_run`).

```python
model = Model([x, y])

model.train()
results = model.forward({"x": X, "y": Y})   # {"loss": 0.42, "probs": ...}
model.backward()
optimizer.step()
model.zero_grads()

model.eval()
model.forward({"x": X, "y": Y})             # validation: loss and outputs, nothing cached
model.forward({"x": X})                     # inference: {"probs": ...}, the loss branch is skipped
```

- **What runs** is decided by the data (`Graph.schedule`), **caching** by the mode: `train()` keeps what backward needs, `eval()` keeps nothing.
- **Results** are keyed by the sink's `name`, or by its graph key when it has none. Names must be unique.
- **`backward()`** backpropagates the losses of the last training forward: it resets every `dy` (`Module.zero_dy`), then runs the schedule in reverse. It raises after an eval forward or a forward that computed no loss.
- **Gradients accumulate** across backward calls (micro-batches): `zero_grads()` resets them, usually after the optimizer step.

### Save and load

```python
model.save("checkpoints/net")         # folder: graph.json + arrays.npz
model = Model.load("checkpoints/net") # same graph keys, configs, names, params and buffers
```

`graph.json` holds the format and blazey versions, the model name, the input keys and, per module, its type, name, config and the keys of its `prev` and `next` (in order). `arrays.npz` holds the params and buffers as `<graph key>/params/<name>` and `<graph key>/buffers/<name>`. Loading rebuilds every module from the registry, restores the edges exactly as saved (the order of `prev` is the argument order, the order of `next` decides the keys), checks that the keys came back identical, then loads the arrays, refusing missing or unexpected ones. Outputs of the reloaded model are bit-identical. Custom modules must be imported (registered) before loading. A save holds the model only: optimizer and dataset states have their own `get_state`.

### Inspect and visualize

```python
sample = {"x": X[:32]}                         # optional: one eval forward traces the shape of every edge
print(model.summary(sample))                   # text table: modules, types, output shapes, parameters, totals
model.plot(sample)                             # matplotlib figure (pip install blazey[plot])
model.plot(sample, backend="html", path="model.html")  # interactive page, inline in Jupyter
model.plot(sample, backend="dot", path="model.dot")    # Graphviz source: dot -Tsvg model.dot
```

Every view reads the same description of the graph ([blazey/visualization](blazey/visualization)): one column per depth, modules colored by family with their parameter shapes, the argument index on multi-input modules, and the training-only branch (target → loss) dashed. The HTML view needs no dependency and no network: pan and zoom, hover a module to highlight its neighbours and see its key, config, parameters and output shape, and toggle the training branch and the shapes. Tracing runs in eval mode (running statistics untouched) and restores the model's mode.

## Tests

```bash
pytest tests
```
