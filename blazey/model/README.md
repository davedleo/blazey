# Model

A model is a graph of modules ([modules/](modules/README.md)) linked from named inputs to sinks: outputs and losses. `Graph` ([graph.py](graph.py)) holds the structure, `Model` ([model.py](model.py)) runs it, and [serialization.py](serialization.py) saves and loads it.

- [Building a model](#building-a-model)
- [Model](#model-1)
- [Graph](#graph)
- [Save and load](#save-and-load)
- [Inspect and visualize](#inspect-and-visualize)

## Building a model

Link the modules, then pass the inputs, in the order you want them keyed, to `Model`. Outputs and losses are discovered, not listed.

```python
x, y = Input(name="x"), Input(name="y")
logits = x.link(Linear(4, 8)).link(ReLU()).link(Linear(8, 3))
y.link(loss := CategoricalCrossEntropy(name="loss"))
logits.link(loss)
logits.link(Softmax()).link(Output(name="probs"))

model = Model([x, y], name="classifier")
model.modules   # {"module.flow.input.0": x, ..., "module.layer.linear.1": ..., "module.flow.output.0": ...}
```

Several inputs, outputs and losses work the same way: a shared trunk can feed a classification head and a regression head, each with its own target and loss, and the two losses are summed where the branches meet.

## Model

`Model` is the user API over a `Graph`: named data in, named results out. It never does math (the modules do) and runs modules in one place only (`_run`).

```python
model.train()
results = model.forward({"x": X, "y": Y})   # {"loss": 0.42, "probs": ...}
model.backward()
optimizer.step()
optimizer.zero_grads()                      # or model.zero_grads()

model.eval()
model.forward({"x": X, "y": Y})             # validation: loss and outputs, nothing cached
model.forward({"x": X})                     # inference: {"probs": ...}, the loss branch is skipped
```

- **What runs** is decided by the data, **caching** by the mode. Feeding `{"x", "y"}` computes losses and outputs, feeding `{"x"}` only the outputs (see `Graph.schedule`). `train()` keeps what backward needs, `eval()` keeps nothing and frees the caches.
- **Results** are keyed by the sink's `name`, or by its graph key when it has none. Names must be unique. A `Dataset` batch (`{"x": ..., "y": ...}`) can be passed directly.
- **`backward()`** backpropagates the losses of the last training forward: it resets every `dy`, then runs the schedule in reverse. It raises after an eval forward or after a forward that computed no loss.
- **Gradients accumulate** across backward calls (micro-batches): reset them after the optimizer step.
- `model.modules` (graph key → module, in topological order) is what optimizers receive.

## Graph

`Graph` is the structure of a model: modules, edges, order and keys. It holds no arrays and runs nothing. It is built once from the inputs and is read-only afterwards: to change a model, link more modules and build a new graph.

```python
graph = model.graph
graph.schedule({"x", "y"})   # every module: losses and outputs (training, validation)
graph.schedule({"x"})        # the loss branch and y skipped (inference)
graph.keys_map[logits]       # "module.layer.linear.1"
```

- **Discovery:** every module reachable from the inputs through `next`.
- **Validation:** inputs are named and unique, every source is a listed `Input`, every module has its declared number of inputs, every branch ends in a sink (`Output` or loss), there are no cycles.
- **Order and keys:** topological (Kahn's algorithm) and deterministic: inputs in the given order, then `next` in link order. Keys are `<type>.<index>`, counted per type along the order, so the same wiring always gets the same keys. Saved models, optimizer states and the visualizations all use these keys.
- **Schedule:** `schedule(fed)` returns, in order, the ancestors of the sinks whose inputs are all fed. A branch that leads only to sinks that can't run is skipped. Schedules are cached per set of names.

## Save and load

```python
model.save("checkpoints/net")          # folder: graph.json + arrays.npz
model = Model.load("checkpoints/net")  # same graph keys, configs, names, params and buffers
```

```
checkpoints/net/
├── graph.json    format and blazey versions, model name, input keys, and per module (by graph key):
│                 type, name, config, prev and next keys (in order)
└── arrays.npz    params and buffers, as "<graph key>/params/<name>" and "<graph key>/buffers/<name>"
```

- **Loading** rebuilds every module from the registry (`type` + `config` + `name`), restores the edges exactly as saved (the order of `prev` is the argument order, the order of `next` decides the keys), checks that the keys came back identical, then loads the arrays, refusing missing or unexpected ones. The reloaded model gives bit-identical outputs.
- **Versions:** a different format version raises a clear error instead of failing obscurely.
- **Custom modules** must be imported, so registered, before loading.
- **A save holds the model only.** Optimizers and datasets have their own `get_state` / `load_state`; a full training checkpoint combines them with `np.random.get_state()`.

## Inspect and visualize

```python
sample = {"x": X[:32]}            # optional: traces the shape of every edge
print(model.summary(sample))      # text table
model.plot(sample)                # matplotlib figure
model.plot(sample, backend="html", path="model.html")   # interactive page
model.plot(sample, backend="dot", path="model.dot")     # Graphviz source
```

See [visualization/](../visualization/README.md).
