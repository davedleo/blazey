# Visualization

Four views of a model, all drawn from the same description of the graph, so they agree on titles, parameter shapes, layout and branches.

| View | Function | `Model` shortcut | Output | Needs |
|---|---|---|---|---|
| text table | `summary(model, sample)` ([summary.py](summary.py)) | `model.summary(sample)` | `str` | nothing |
| Graphviz | `to_dot(model, sample)` ([dot.py](dot.py)) | `model.plot(sample, backend="dot")` | DOT source | Graphviz to render it |
| figure | `plot(model, sample, ax, figsize)` ([figure.py](figure.py)) | `model.plot(sample)` | matplotlib `Figure` | `pip install blazey[plot]` |
| interactive | `to_html(model, sample)` ([html.py](html.py)) | `model.plot(sample, backend="html")` | `HTMLView` | nothing |

```python
sample = {"X": X_train[:32]}            # inputs only: the targets aren't needed

print(model.summary(sample))
model.plot(sample, path="model.png")    # format from the suffix
model.plot(sample, backend="html")      # last expression of a Jupyter cell: shown inline
model.plot(sample, backend="html", path="model.html")
model.plot(sample, backend="dot", path="model.dot")   # dot -Tsvg model.dot -o model.svg
```

`Model.plot` saves to `path` when given and returns the figure, view or source either way. Extra keyword arguments go to the renderer (e.g. `ax` or `figsize` for matplotlib).

## Shapes from a sample

Every view works without data. With a sample (`{input name: array}`), one forward in eval mode traces the output shape of every module it reaches, and the views show the shapes on the edges. The forward caches nothing and leaves the running statistics untouched; the model mode is restored afterwards, but a pending backward is lost, so don't trace between `forward` and `backward`. Modules that need inputs missing from the sample (e.g. the loss without its targets) are drawn without a shape.

## What the views show

- **Layout:** left to right, one column per depth (the longest path from the inputs). Rows are ordered to reduce crossing edges. An `Input` sits just before its first consumer.
- **Families:** modules are colored by family (`FAMILY_COLORS`: flow, layer, activation, loss).
- **Branches:** the inference branch (everything an `Output` depends on) is drawn solid; the training-only branch (e.g. target → loss) is dashed.
- **Arguments:** edges into multi-input modules are labeled with the argument index, since the order of `prev` matters.
- **Totals** (summary): parameter count and memory, plus inputs, outputs and losses.

## The HTML view

A single self-contained file: no dependencies, no network. Python computes the layout and writes the SVG; a small inline script adds the interaction.

- **pan and zoom:** drag and mouse wheel; double click or **Reset** shows the whole model again,
- **hover:** highlights a module with its neighbours and edges, and opens the details panel (type, key, output shape, parameters, inputs, consumers, config),
- **click:** pins a module, click again to release it,
- **toggles:** hide the training branch, and the edge shapes (with a sample),
- **light and dark:** follows the system theme.

`HTMLView` holds the document: `str(view)` is the HTML, `view.save(path)` writes it, and in Jupyter it renders inline in a sandboxed iframe.

## Custom renderers

`describe(model, sample)` ([describe.py](describe.py)) returns the shared `Description`:

- `nodes`: one `Node` per module in topological order, with `key`, `title`, `type`, `family`, `config`, `params` (shapes), `n_params`, `shape`, `inference`, `depth` and `row`,
- `edges`: one `Edge` per link, with `source`, `target`, argument `index`, `shape` and `inference`,
- `n_params`, `n_columns`, `n_rows` and `node(key)`.

A new view only draws these; layout, tracing and branch detection are done once, here. `trace_shapes(model, sample)` is available on its own.
