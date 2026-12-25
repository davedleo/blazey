import json

import numpy as np
import pytest

from blazey import __version__
from blazey.dtype import DTYPE
from blazey.model import Model
from blazey.model.modules.activation import LeakyReLU, Softmax
from blazey.model.modules.flow import Input, Output
from blazey.model.modules.layer import BatchNormalization, Linear
from blazey.model.modules.loss import CategoricalCrossEntropy, MSE
from blazey.model.serialization import FORMAT_VERSION


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


def build() -> Model:
    """Two inputs, a named and unnamed mix, BatchNormalization (buffers), a configured activation, two losses."""
    x, y, z = Input(name="x"), Input(name="y"), Input(name="z")
    h = x.link(Linear(4, 8)).link(BatchNormalization(8)).link(LeakyReLU(alpha=0.2))
    logits = h.link(Linear(8, 3, use_bias=False, name="head"))
    y.link(ce := CategoricalCrossEntropy(name="ce"))
    logits.link(ce)
    z.link(mse := MSE())
    logits.link(mse)
    logits.link(Softmax()).link(Output(name="probs"))
    return Model([x, y, z], name="net")


def data(rng: np.random.Generator) -> dict[str, np.ndarray]:
    return {
        "x": rng.normal(size=(16, 4)).astype(DTYPE),
        "y": rng.integers(0, 3, size=16),
        "z": rng.normal(size=(16, 3)).astype(DTYPE),
    }


def trained() -> Model:
    """A few training forwards: BatchNormalization running statistics move away from their initial values."""
    model = build()
    rng = np.random.default_rng(1)
    model.train()
    for _ in range(3):
        model.forward(data(rng))
    model.eval()
    return model


# ---------------------------------------------------------------------- round trip


def test_round_trip_is_identical(tmp_path):
    model = trained()
    model.save(tmp_path / "net")
    restored = Model.load(tmp_path / "net")

    assert restored.name == "net"
    assert list(restored.modules) == list(model.modules)
    assert restored.graph.input_names == model.graph.input_names
    keys, restored_keys = model.graph.keys_map, restored.graph.keys_map
    for key, a in model.modules.items():
        b = restored.modules[key]
        assert type(a) is type(b) and a.name == b.name and a.get_config() == b.get_config(), key
        assert [keys[p] for p in a.prev] == [restored_keys[p] for p in b.prev], key  # argument order
        assert [keys[n] for n in a.next] == [restored_keys[n] for n in b.next], key
        for group in ("params", "buffers", "regularized"):
            assert set(getattr(a, group)) == set(getattr(b, group)), (key, group)
        for group in ("params", "buffers"):
            for name, value in getattr(a, group).items():
                restored_value = getattr(b, group)[name]
                assert restored_value.dtype == value.dtype == DTYPE
                np.testing.assert_array_equal(restored_value, value)


def test_round_trip_outputs_are_bit_identical(tmp_path):
    model = trained()
    model.save(tmp_path / "net")
    restored = Model.load(tmp_path / "net")
    batch = data(np.random.default_rng(2))
    before, after = model.forward(batch), restored.forward(batch)
    assert before.keys() == after.keys()
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])


def test_restored_model_trains(tmp_path):
    build().save(tmp_path / "net")
    restored = Model.load(tmp_path / "net")
    restored.train()
    restored.forward(data(np.random.default_rng(0)))
    restored.backward()
    assert np.any(restored.modules["module.layer.linear.0"].grads["w"] != 0)


def test_files(tmp_path):
    path = build().save(tmp_path / "nested" / "net")  # folders created
    assert sorted(p.name for p in path.iterdir()) == ["arrays.npz", "graph.json"]

    graph = json.loads((path / "graph.json").read_text())
    assert graph["format_version"] == FORMAT_VERSION
    assert graph["blazey_version"] == __version__
    assert graph["inputs"] == ["module.flow.input.0", "module.flow.input.1", "module.flow.input.2"]
    head = next(m for m in graph["modules"] if m["name"] == "head")
    assert head["type"] == "module.layer.linear" and head["config"]["use_bias"] is False

    with np.load(path / "arrays.npz") as arrays:
        assert "module.layer.batch_normalization.0/buffers/running_mean" in arrays.files
        assert "module.layer.linear.1/params/w" in arrays.files


def test_save_overwrites(tmp_path):
    first = build()
    first.save(tmp_path / "net")
    second = trained()
    second.save(tmp_path / "net")
    restored = Model.load(tmp_path / "net")
    np.testing.assert_array_equal(
        restored.modules["module.layer.linear.0"].params["w"], second.modules["module.layer.linear.0"].params["w"]
    )


# ---------------------------------------------------------------------- errors


def test_load_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        Model.load(tmp_path / "nothing")


def test_load_rejects_other_format_versions(tmp_path):
    path = build().save(tmp_path / "net")
    graph = json.loads((path / "graph.json").read_text())
    graph["format_version"] = FORMAT_VERSION + 1
    (path / "graph.json").write_text(json.dumps(graph))
    with pytest.raises(ValueError, match="format version"):
        Model.load(path)


def test_load_rejects_unknown_types(tmp_path):
    path = build().save(tmp_path / "net")
    graph = json.loads((path / "graph.json").read_text())
    graph["modules"][2]["type"] = "module.layer.not_registered"
    (path / "graph.json").write_text(json.dumps(graph))
    with pytest.raises(KeyError, match="not_registered"):
        Model.load(path)


def test_load_rejects_mismatched_arrays(tmp_path):
    path = build().save(tmp_path / "net")
    with np.load(path / "arrays.npz") as arrays:
        kept = {k: arrays[k] for k in arrays.files if not k.endswith("/params/b")}
    np.savez(path / "arrays.npz", **kept, extra=np.zeros(3))
    with pytest.raises(ValueError, match="missing .*unexpected"):
        Model.load(path)
