# Blazey: Efficient Deep Learning with NumPy

Blazey is a lightweight, graph-based deep learning library written from scratch in NumPy. Every forward and backward pass is written by hand: there is no autograd. Models are graphs of modules wired with `link`, trained with gradient-based or gradient-free optimizers, fed by vectorized datasets, saved to plain JSON and NumPy files, and visualized interactively.

It is a coding exercise, built to keep coding skills sharp: readable, explicit code comes before feature coverage, and efficiency is a core design goal (float32 everywhere, in-place updates, vectorized batches, no hidden copies).

## Contents

- [Features](#features)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Packages](#packages)
- [Conventions](#conventions)
- [How it is built](#how-it-is-built)
- [Tests](#tests)

## Features

- **Graph models.** Modules are linked into arbitrary directed acyclic graphs: several inputs, outputs and losses, shared trunks. The data decides what runs: feeding the targets computes the losses, feeding only the features runs inference.
- **Hand-written gradients.** Every module implements its forward and backward math, checked against finite differences.
- **Optimizers.** SGD (momentum, dampening, Nesterov) and Adam (AMSGrad, AdamW through decoupled regularization), with pluggable L1, L2 and elastic net regularizers. Gradient-free optimization with particle swarm.
- **Data.** A `Dataset` that serves shuffled batches ready for the model, with optional `load`, `preprocess` and training-only `augment` hooks, resumable iteration, and random, stratified and balanced splitters.
- **Persistence.** `model.save` / `Model.load` to a readable `graph.json` plus `arrays.npz`, with bit-identical outputs after reload.
- **Visualization.** A text summary, a matplotlib figure, an interactive self-contained HTML view and a Graphviz export, with the traced shape of every edge.
- **Registry.** Every concrete class has a type key, so any configuration can be rebuilt from plain JSON.

## Installation

```bash
pip install -e .          # the library: depends on NumPy only
pip install -e ".[plot]"  # adds matplotlib, for model.plot (the HTML and DOT views need nothing)
pip install -e ".[dev]"   # adds pytest and matplotlib
```

Pinned environments are in [requirements.txt](requirements.txt) and [requirements-dev.txt](requirements-dev.txt) (the latter also runs the notebooks).

## Quickstart

Iris classification, end to end: split, standardize, batch, build, train, evaluate, save and inspect.

```python
import numpy as np
from sklearn.datasets import load_iris

from blazey.data import Dataset
from blazey.data.splitting import StratifiedSplitter
from blazey.model import Model
from blazey.model.modules.activation import ReLU, Softmax
from blazey.model.modules.flow import Input, Output
from blazey.model.modules.layer import Linear
from blazey.model.modules.loss import CategoricalCrossEntropy
from blazey.optimization import Adam

np.random.seed(0)

# Data: split on indices, standardize with the train statistics, serve batches
X, labels = load_iris(return_X_y=True)
train_idx, test_idx = StratifiedSplitter(0.2).indices(len(X), labels)
mean, std = X[train_idx].mean(axis=0), X[train_idx].std(axis=0)
X = (X - mean) / std

train = Dataset(X=X[train_idx], y=labels[train_idx])
train.prepare_batches(16, shuffle=True)
test = Dataset(X=X[test_idx], y=labels[test_idx])

# Model: the logits feed the loss (softmax fused) and, through a Softmax, the inference output
x, y = Input(name="X"), Input(name="y")
logits = x.link(Linear(4, 32)).link(ReLU()).link(Linear(32, 3))
y.link(loss := CategoricalCrossEntropy(name="loss"))
logits.link(loss)
logits.link(Softmax()).link(Output(name="probs"))
model = Model([x, y], name="iris")

# Training
optimizer = Adam(model.modules, lr=1e-2)
for epoch in range(50):
    model.train()
    for batch in train:                       # {"X": (16, 4), "y": (16,)}
        optimizer.zero_grads()
        model.forward(batch)
        model.backward()
        optimizer.step()

# Evaluation and inference
model.eval()
results = model.forward(test.get_batch(0))                # {"loss": ..., "probs": ...}
accuracy = (results["probs"].argmax(axis=1) == test.data["y"]).mean()
probs = model.forward({"X": test.data["X"]})["probs"]     # no targets: the loss branch is skipped

# Persistence and inspection
model.save("checkpoints/iris")
model = Model.load("checkpoints/iris")
print(model.summary({"X": test.data["X"]}))
model.plot({"X": test.data["X"]}, backend="html", path="iris.html")
```

More examples, including multi-head models, augmentation, splitters and an optimizer comparison, are in [notebooks/](notebooks/).

## Packages

| Package | Content | Docs |
|---|---|---|
| [blazey/model/modules](blazey/model/modules) | `Module`, the graph node: layers, activations, flows, losses, initializers | [README](blazey/model/modules/README.md) |
| [blazey/model](blazey/model) | `Graph` (structure, order, keys, schedules), `Model` (forward, backward, modes), save and load | [README](blazey/model/README.md) |
| [blazey/optimization](blazey/optimization) | gradient optimizers and regularizers, gradient-free optimizers | [README](blazey/optimization/README.md) |
| [blazey/data](blazey/data) | `Dataset` and splitters | [README](blazey/data/README.md) |
| [blazey/visualization](blazey/visualization) | summary, matplotlib, HTML and DOT views | [README](blazey/visualization/README.md) |
| [blazey/registry.py](blazey/registry.py) | roots, families and type keys | [Conventions](#conventions) |
| [blazey/dtype.py](blazey/dtype.py) | `DTYPE = float32` | [Conventions](#conventions) |

## Conventions

- **Types.** Every registered class has a type key that spells out its lineage, one segment per abstract base and then the concrete class: `Module → Layer → Linear` is `module.layer.linear`, and `Initializer → XavierNormal` is `initializer.xavier_normal`. The segments are the **root** (the hierarchy, which owns the registry), the **family** (the abstract base, for roots that have families) and the class name. Roots and families are listed once in [blazey/registry.py](blazey/registry.py), so keys are unique across the project:

  | Root | Families | Example |
  |---|---|---|
  | `module` | `layer`, `activation`, `flow`, `loss` | `module.loss.categorical_cross_entropy` |
  | `optimizer` | `gradient`, `gradient_free` | `optimizer.gradient.adam` |
  | `initializer` | none | `initializer.kaiming_uniform` |
  | `regularizer` | none | `regularizer.l2` |
  | `splitter` | none | `splitter.stratified` |

  Every root subclasses `Registrable` ([blazey/registry.py](blazey/registry.py)), so they all share the same identity and config API: `type`, `root`, `family`, `from_type(key)`, `get_config()`, `to_config()` and `get(spec)`. Defining a class with `type=...` registers it, so a saved config can rebuild it from plain JSON. Abstract bases are never registered.
- **Base classes by role.** Layers, activations, flows and losses each have a base class, even when their logic is similar, because their jobs differ.
- **Public method wraps an abstract hook.** `forward()` wraps `function()`, `initialize()` wraps `sample()`, `step()` wraps `update()` or `search()`. Subclasses implement only the hook, which holds the math.
- **Configs.** `get_config()` returns JSON-serializable constructor arguments, and `to_config()` adds the type: `{"type": ..., **get_config()}`. `<Root>.get(spec, *args)` is the inverse: it takes an instance (returned as is), a type key (default arguments) or a config dict, with `args` passed first to the constructor (`Optimizer.get(config, model.modules)`). Classes that accept a component (an initializer, a regularizer) take any of the three forms, resolved by `get`.
- **In-place state.** Parameters, gradients and buffers are updated in place, so the references held by optimizers stay valid. Gradients are accumulated with `+=` and never reassigned.
- **float32 everywhere.** Every array the library creates is `DTYPE = float32` ([blazey/dtype.py](blazey/dtype.py)): parameters and buffers are cast when registered and loaded, gradients share their dtype, initializers and datasets cast their output. float32 halves memory and roughly doubles the speed of matmuls and element-wise ops, and its precision is far below the noise of minibatch training. Constants must be representable next to 1 in float32 (`eps = 1e-7`, not `1e-12`), and plain Python floats never upcast float32 arrays (a float64 array or `np.float64` scalar does). Gradient checks run in float64. [tests/test_dtype.py](tests/test_dtype.py) checks every registered module and initializer automatically.
- **Decisions use state, not family.** Optimizers and saving look at `params` and `buffers`, never at `family`.
- **Randomness** comes from the global NumPy generator (initializers, shuffling, splitting, augmentation, particle swarm): `np.random.seed` makes a run reproducible, and an exact resume also restores `np.random.get_state()`.
- **Tests.** Every component has unit tests, and every `gradients` is checked against finite differences ([tests/gradcheck.py](tests/gradcheck.py)).

## How it is built

Development is a loop between me and my coding agent, with me keeping ownership of the design:

1. **Skeleton (author).** I design and write each component: the class structure, the API and a first implementation.
2. **Review (agent).** The agent reviews the skeleton for correctness (math, gradients, shapes, edge cases) and design, explains every issue it finds, then fixes it, formats it to the repo style and adds unit tests. Gradients are always verified numerically.
3. **Second review (author).** I review what the agent changed, question the choices and accept or revert them.

## Tests

```bash
pytest tests
```

## License

[MIT](LICENSE)
