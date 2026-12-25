"""
Saving and loading models: the graph as JSON, the arrays as .npz, in one folder.

    path/
    ├── graph.json    format and library versions, model name, input keys, and per module (by graph key):
    │                 type, name, config, prev and next keys (in order)
    └── arrays.npz    params and buffers, as "<graph key>/params/<name>" and "<graph key>/buffers/<name>"

Loading rebuilds every module from the registry (type + config + name), restores the edges exactly as saved
(prev order is the argument order, next order decides the graph keys), builds the Model, checks that the keys
came back identical, then loads the arrays. Custom modules must be imported (registered) before loading.
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from blazey._version import __version__
from .modules import Module

if TYPE_CHECKING:
    from .model import Model


FORMAT_VERSION: int = 1

GRAPH_FILE: str = "graph.json"
ARRAYS_FILE: str = "arrays.npz"

_GROUPS: tuple[str, ...] = ("params", "buffers")


def save_model(model: "Model", path: str | Path) -> Path:
    """Writes the model to the folder path (created if needed, files overwritten). Returns the folder."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    keys = model.graph.keys_map

    graph = {
        "format_version": FORMAT_VERSION,
        "blazey_version": __version__,
        "name": model.name,
        "inputs": [keys[module] for module in model.graph.inputs],
        "modules": [
            {
                "key": key,
                "type": module.type,
                "name": module.name,
                "config": module.get_config(),
                "prev": [keys[p] for p in module.prev],
                "next": [keys[n] for n in module.next],
            }
            for key, module in model.modules.items()
        ],
    }
    (path / GRAPH_FILE).write_text(json.dumps(graph, indent=2))

    arrays = {
        f"{key}/{group}/{name}": value
        for key, module in model.modules.items()
        for group in _GROUPS
        for name, value in getattr(module, group).items()
    }
    np.savez(path / ARRAYS_FILE, **arrays)
    return path


def load_model(path: str | Path) -> "Model":
    """Rebuilds a model saved by save_model: same graph keys, configs, names, params and buffers."""
    from .model import Model  # here: model.py imports this module

    path = Path(path)
    if not (path / GRAPH_FILE).is_file() or not (path / ARRAYS_FILE).is_file():
        raise FileNotFoundError(f"'{path}' is not a saved model: expected {GRAPH_FILE} and {ARRAYS_FILE} inside")

    graph: dict[str, Any] = json.loads((path / GRAPH_FILE).read_text())
    version = graph.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(f"unsupported save format version {version} (saved by blazey "
                         f"{graph.get('blazey_version')}), this version of blazey reads format {FORMAT_VERSION}")

    modules: dict[str, Module] = {
        entry["key"]: Module.from_type(entry["type"])(**entry["config"], name=entry["name"])
        for entry in graph["modules"]
    }
    # Edges restored as saved, not re-linked: link would append, and the order of prev and next matters
    for entry in graph["modules"]:
        module = modules[entry["key"]]
        module.prev = [modules[k] for k in entry["prev"]]
        module.next = [modules[k] for k in entry["next"]]

    model = Model([modules[k] for k in graph["inputs"]], name=graph["name"])
    if list(model.modules) != [entry["key"] for entry in graph["modules"]]:
        raise ValueError("the graph keys changed on reload: the saved graph is inconsistent")

    with np.load(path / ARRAYS_FILE) as arrays:
        expected = {f"{key}/{group}/{name}" for key, module in model.modules.items()
                    for group in _GROUPS for name in getattr(module, group)}
        if set(arrays.files) != expected:
            missing, extra = sorted(expected - set(arrays.files)), sorted(set(arrays.files) - expected)
            raise ValueError(f"the saved arrays don't match the graph: missing {missing}, unexpected {extra}")

        for key, module in model.modules.items():
            module.load_params({name: arrays[f"{key}/params/{name}"] for name in module.params})
            module.load_buffers({name: arrays[f"{key}/buffers/{name}"] for name in module.buffers})

    return model
