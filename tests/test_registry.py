import numpy as np
import pytest

from blazey.data.splitting import Splitter, StratifiedSplitter
from blazey.model.modules.activation import Activation, LeakyReLU
from blazey.model.modules.layer import Linear
from blazey.model.modules.layer.initialization import Initializer
from blazey.model.modules.module import Module
from blazey.optimization import Adam, GradientOptimizer, Optimizer, ParticleSwarm
from blazey.optimization.gradient.regularization import ElasticNet, Regularizer
from blazey.registry import HIERARCHY, INITIALIZER, MODULE, OPTIMIZER, REGULARIZER, SPLITTER, Registrable, parse_type


def test_roots_and_families_are_unique():
    names = [*HIERARCHY, *(f for families in HIERARCHY.values() for f in families)]
    assert len(names) == len(set(names))


@pytest.mark.parametrize(
    "key, root, expected",
    [
        ("module.layer.linear", MODULE, ("module", "layer", "linear")),
        ("module.loss.cross_entropy", MODULE, ("module", "loss", "cross_entropy")),
        ("initializer.xavier_uniform", INITIALIZER, ("initializer", "initializer", "xavier_uniform")),
        ("optimizer.gradient.adam", OPTIMIZER, ("optimizer", "gradient", "adam")),
        ("optimizer.gradient_free.particle_swarm", OPTIMIZER, ("optimizer", "gradient_free", "particle_swarm")),
        ("regularizer.l2", REGULARIZER, ("regularizer", "regularizer", "l2")),
        ("splitter.stratified", SPLITTER, ("splitter", "splitter", "stratified")),
    ],
)
def test_parse_type(key, root, expected):
    assert parse_type(key, root) == expected


@pytest.mark.parametrize(
    "key",
    [
        "linear",  # single segment
        "layer.linear",  # missing root
        "module.linear",  # missing family
        "module.layer.",  # empty name
        "module.layr.linear",  # unknown family
        "module.layer.Linear",  # not snake_case
        "module.layer.conv.2d",  # extra segment
        "modules.layer.linear",  # wrong root
        "initializer.layer.linear",  # other root
    ],
)
def test_parse_type_rejects_module_keys(key):
    with pytest.raises(ValueError):
        parse_type(key, MODULE)


@pytest.mark.parametrize(
    "key",
    [
        "gaussian",  # single segment
        "initializer.random.gaussian",  # initializers have no families
        "module.gaussian",  # other root
        "initializer.Gaussian",  # not snake_case
    ],
)
def test_parse_type_rejects_initializer_keys(key):
    with pytest.raises(ValueError):
        parse_type(key, INITIALIZER)


@pytest.mark.parametrize(
    "key",
    [
        "optimizer.adam",  # missing family
        "optimizer.heuristic.particle_swarm",  # unknown family
        "regularizer.l2",  # other root
    ],
)
def test_parse_type_rejects_optimizer_keys(key):
    with pytest.raises(ValueError):
        parse_type(key, OPTIMIZER)


@pytest.mark.parametrize(
    "key",
    ["module.layr.linear_test", "layer.linear_test", "initializer.linear_test", "module", "module.layer"],
)
def test_module_rejects_invalid_type(key):
    with pytest.raises(ValueError):
        class Invalid(Module, type=key):
            def function(self, x: np.ndarray) -> np.ndarray:
                return x

            def gradients(self, dy: np.ndarray) -> np.ndarray:
                return dy

    assert key not in Module._registry


# ---------------------------------------------------------------------- Registrable

ROOTS = [(Module, MODULE), (Initializer, INITIALIZER), (Optimizer, OPTIMIZER), (Regularizer, REGULARIZER), (Splitter, SPLITTER)]


def make_modules() -> dict:
    np.random.seed(0)
    return {"linear.0": Linear(4, 3), "linear.1": Linear(3, 2)}


@pytest.mark.parametrize("cls, root", ROOTS)
def test_root_identity(cls, root):
    assert issubclass(cls, Registrable)
    assert cls._type == cls._root == cls._family == root
    assert all(registered._root == root for registered in cls._registry.values())


def test_each_root_owns_its_registry():
    registries = [cls._registry for cls, _ in ROOTS]
    assert len({id(r) for r in registries}) == len(registries)
    assert Adam._registry is Optimizer._registry  # subclasses share the root registry


def test_unknown_root_is_rejected():
    with pytest.raises(ValueError, match="unknown root"):
        class Invalid(Registrable, root="not_a_root"):
            pass


def test_class_outside_a_root_is_rejected():
    with pytest.raises(TypeError, match="must subclass a root"):
        class Orphan(Registrable, type="module.layer.orphan"):
            pass


@pytest.mark.parametrize("cls, root", ROOTS)
def test_from_type_unknown_key_names_the_root(cls, root):
    with pytest.raises(KeyError, match=f"unknown {root} type"):
        cls.from_type(f"{root}.does_not_exist")


def test_duplicate_type_is_rejected_in_every_root():
    with pytest.raises(ValueError, match="regularizer type 'regularizer.l2' already registered"):
        class Duplicate(Regularizer, type="regularizer.l2"):
            def function(self, param):
                return 0.0

            def gradient(self, param):
                return param


# ---------------------------------------------------------------------- get / to_config

def test_get_returns_instances_as_is():
    act = LeakyReLU(0.2)
    assert Module.get(act) is act


@pytest.mark.parametrize(
    "root, instance",
    [
        (Module, LeakyReLU(0.3)),
        (Regularizer, ElasticNet(l1=0.2, l2=0.8, gamma=1e-3)),
        (Splitter, StratifiedSplitter(test_size=0.25, target="label")),
    ],
)
def test_to_config_round_trip(root, instance):
    config = instance.to_config()
    rebuilt = root.get(config)
    assert type(rebuilt) is type(instance)
    assert rebuilt.to_config() == config
    assert config["type"] == instance.type


def test_module_get_from_type_key_uses_defaults():
    act = Module.get("module.activation.relu")
    assert act.type == "module.activation.relu"
    assert act.to_config() == {"type": "module.activation.relu"}


def test_get_passes_extra_args_to_the_constructor():
    adam = Adam(make_modules(), lr=0.01, beta1=0.8, amsgrad=True)
    rebuilt = Optimizer.get(adam.to_config(), make_modules())
    assert isinstance(rebuilt, Adam)
    assert rebuilt.to_config() == adam.to_config()
    assert len(rebuilt.params) == 4

    default = Optimizer.get("optimizer.gradient.adam", make_modules())
    assert default.get_config() == Adam(make_modules()).get_config()


def test_get_checks_the_class_it_is_called_on():
    with pytest.raises(TypeError, match="expected a subclass of GradientOptimizer"):
        GradientOptimizer.get("optimizer.gradient_free.particle_swarm", make_modules())
    with pytest.raises(TypeError, match="expected a subclass of Activation"):
        Activation.get("module.layer.linear")
    assert isinstance(Optimizer.get("optimizer.gradient_free.particle_swarm", make_modules()), ParticleSwarm)


def test_get_rejects_other_spec_types():
    with pytest.raises(TypeError, match="expected Module, str or dict"):
        Module.get(3)
    with pytest.raises(TypeError, match="expected Regularizer"):
        Regularizer.get(Adam(make_modules()))  # an instance of another root


def test_repr_from_config():
    assert repr(Adam(make_modules(), lr=0.1)).startswith("Adam(lr=0.1, regularizer=None")
    assert repr(ElasticNet(gamma=0.5)) == "ElasticNet(gamma=0.5, l1=0.5, l2=0.5)"
