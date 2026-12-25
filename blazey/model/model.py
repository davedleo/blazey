from pathlib import Path
from typing import Any

import numpy as np

from .graph import Graph
from .modules import Module
from .modules.flow import Input
from .modules.loss import Loss


class Model:
    """
    User API over a Graph: named data in, named results out, train/eval, gradients.

        model = Model([x, y])
        model.train()
        results = model.forward({"x": X, "y": Y})   # {"probs": ..., "module.loss.cross_entropy.0": ...}
        model.backward()
        optimizer.step()
        model.zero_grads()

    What runs is decided by the data, not by the mode: the sinks whose Inputs are all fed (see Graph.schedule).
    {"x", "y"} computes losses and outputs (training, or validation in eval mode), {"x"} only the outputs.
    The mode only decides caching: train() keeps what backward needs, eval() keeps nothing.

    Results are keyed by the sink's name, or by its graph key when it has none.
    Parameter gradients accumulate across backward calls (micro-batches): reset them with zero_grads.

    Persistence and inspection:
        model.save(path) / Model.load(path)     graph as JSON + arrays as .npz, in a folder (see serialization)
        model.summary(sample)                   text table of the modules
        model.plot(sample, backend=...)         matplotlib figure, interactive HTML or Graphviz DOT
    """

    def __init__(
            self,
            inputs: Input | list[Input],
            name: str | None = None
    ):
        self.graph = Graph(inputs)
        self.name = name
        self._is_training = False
        self._last_schedule: list[Module] | None = None  # last schedule run in training mode, needed by backward

        # Unnamed sinks fall back to their graph key
        self._result_names: dict[Module, str] = {
            sink: sink.name or self.graph.keys_map[sink] for sink in self.graph.sinks
        }
        names = list(self._result_names.values())
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"Output and loss names must be unique, duplicated: {duplicates}")

    def __repr__(self) -> str:
        return f"Model(name={self.name}, inputs={self.graph.input_names}, modules={len(self.graph)})"

    @property
    def modules(self) -> dict[str, Module]:
        """Key -> module, in topological order (what the optimizer receives)."""
        return self.graph.modules

    @property
    def is_training(self) -> bool:
        return self._is_training

    # ------------------------------------------------------------------ propagation

    def forward(self, data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """
        Runs the modules needed by the fed Inputs and returns the computed sinks by name.
        Raises KeyError on unknown Input names, ValueError if no sink can be computed from the data.
        """
        # The right schedule for the data (e.g. the target Input and the loss are skipped at inference)
        schedule = self.graph.schedule(data.keys())
        if not schedule:
            raise ValueError(f"nothing to compute from inputs {sorted(data)}: every output and loss needs more inputs")

        values = self._run(schedule, data)
        self._last_schedule = schedule if self._is_training else None

        sinks = self.graph.runnable_sinks(data.keys())
        return {self._result_names[sink]: values[sink] for sink in sinks}

    @staticmethod
    def _run(schedule: list[Module], data: dict[str, np.ndarray]) -> dict[Module, np.ndarray]:
        """The only place modules are executed: Inputs (no prev) get their data by name, the others their prev outputs."""
        values: dict[Module, np.ndarray] = dict()
        for module in schedule:
            if module.prev:
                values[module] = module.forward(*[values[prev_module] for prev_module in module.prev])
            else:
                values[module] = module.forward(data[module.name])
        return values

    def backward(self):
        """
        Backpropagates the losses of the last training forward: resets every dy, then runs backward on the
        schedule in reverse topological order. Parameter gradients accumulate (see zero_grads).
        """
        if self._last_schedule is None:
            raise RuntimeError("backward needs a forward in training mode first (call train(), then forward)")
        if not any(isinstance(module, Loss) for module in self._last_schedule):
            raise RuntimeError("the last forward computed no loss: feed the targets too")

        for module in self._last_schedule:
            module.zero_dy()
        for module in reversed(self._last_schedule):
            module.backward()

    # ------------------------------------------------------------------ modes and gradients

    def train(self):
        """Every module caches what backward needs."""
        self._is_training = True
        for module in self.modules.values():
            module.train()

    def eval(self):
        """Every module stops caching and frees its cache."""
        self._is_training = False
        self._last_schedule = None
        for module in self.modules.values():
            module.eval()

    def zero_grads(self):
        """Resets every parameter gradient in place (after the optimizer step)."""
        for module in self.modules.values():
            module.zero_grads()

    # ------------------------------------------------------------------ persistence

    def save(self, path: str | Path) -> Path:
        """Writes the graph (graph.json) and the params and buffers (arrays.npz) to the folder path."""
        from .serialization import save_model
        return save_model(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "Model":
        """Rebuilds a model written by save: same graph keys, configs, names, params and buffers."""
        from .serialization import load_model
        return load_model(path)

    # ------------------------------------------------------------------ inspection

    def summary(self, sample: dict[str, np.ndarray] | None = None) -> str:
        """
        Text table of the modules (type, output shape, parameters, inputs) and totals. With a sample
        ({input name: array}), one eval forward traces the output shapes.
        """
        from blazey.visualization import summary
        return summary(self, sample)

    def plot(
            self,
            sample: dict[str, np.ndarray] | None = None,
            backend: str = "matplotlib",
            path: str | Path | None = None,
            **kwargs: Any
    ) -> Any:
        """
        Draws the graph. With a sample ({input name: array}), edges show the traced shapes.
            - "matplotlib": returns a Figure (needs matplotlib), saved to path if given (format from the suffix)
            - "html": interactive self-contained page, returns an HTMLView (inline in Jupyter), saved to path if given
            - "dot": returns the Graphviz DOT source, saved to path if given
        kwargs go to the renderer (e.g. ax or figsize for matplotlib).
        """
        from blazey import visualization

        if backend == "matplotlib":
            fig = visualization.plot(self, sample, **kwargs)
            if path is not None:
                fig.savefig(path, bbox_inches="tight")
            return fig
        if backend == "html":
            view = visualization.to_html(self, sample, **kwargs)
            if path is not None:
                view.save(path)
            return view
        if backend == "dot":
            source = visualization.to_dot(self, sample, **kwargs)
            if path is not None:
                Path(path).write_text(source)
            return source
        raise ValueError(f"unknown backend '{backend}', expected 'matplotlib', 'html' or 'dot'")
