import numpy as np
import pytest

from blazey.dtype import DTYPE
from blazey.model.modules.layer import Linear
from blazey.optimization import GradientFreeOptimizer, Optimizer
from blazey.optimization.gradient_free import ParticleSwarm


@pytest.fixture(autouse=True)
def seed():
    np.random.seed(0)


@pytest.fixture
def problem():
    """Least squares on a Linear layer: returns (modules, evaluate)."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(32, 4)).astype(DTYPE)
    y = x @ rng.normal(size=(4, 1)).astype(DTYPE) + 0.5
    layer = Linear(4, 1)

    def evaluate() -> float:
        return float(np.mean((layer.function(x) - y) ** 2))

    return {"linear": layer}, evaluate


# ---------------------------------------------------------------------- identity and vector view


def test_registration():
    assert Optimizer.from_type("optimizer.gradient_free.particle_swarm") is ParticleSwarm
    optimizer = ParticleSwarm({"linear": Linear(3, 2)})
    assert isinstance(optimizer, GradientFreeOptimizer)
    assert optimizer.family == "gradient_free"


def test_vector_round_trip():
    layer = Linear(3, 2)
    w = layer.params["w"]
    optimizer = ParticleSwarm({"linear": layer})
    assert optimizer.size == 8

    vector = np.arange(8, dtype=DTYPE)
    optimizer.set_vector(vector)
    assert layer.params["w"] is w  # written in place
    np.testing.assert_array_equal(w.ravel(), vector[:6])
    np.testing.assert_array_equal(layer.params["b"], vector[6:])
    np.testing.assert_array_equal(optimizer.get_vector(), vector)


# ---------------------------------------------------------------------- state


def test_initial_state(problem):
    modules, _ = problem
    optimizer = ParticleSwarm(modules, n_particles=5)
    x0 = optimizer.get_vector()
    state = optimizer.state

    assert state["position"].shape == (5, optimizer.size)
    assert state["position"].dtype == DTYPE
    np.testing.assert_array_equal(state["position"][0], x0)  # particle 0 is the current params
    assert not np.allclose(state["position"][1], x0)
    assert np.all(state["velocity"] == 0)


def test_step_keeps_the_global_best(problem):
    modules, evaluate = problem
    initial = evaluate()
    optimizer = ParticleSwarm(modules, n_particles=10)

    scores = [optimizer.step(evaluate) for _ in range(20)]

    assert optimizer.steps == 20
    assert scores[0] <= initial  # particle 0 is the starting point
    assert all(b <= a for a, b in zip(scores, scores[1:]))  # the global best never gets worse
    assert evaluate() == scores[-1]  # the modules hold the global best
    np.testing.assert_array_equal(optimizer.get_vector(), optimizer.state["global_position"])


def test_minimizes(problem):
    modules, evaluate = problem
    initial = evaluate()
    optimizer = ParticleSwarm(modules, n_particles=30)
    for _ in range(100):
        optimizer.step(evaluate)
    assert evaluate() < 1e-3 * initial


def test_resume_from_state(problem):
    """Restored optimizer state + restored random stream: resuming matches an uninterrupted run bit for bit."""
    modules, evaluate = problem
    start = {k: v.copy() for k, v in modules["linear"].params.items()}

    np.random.seed(1)
    full = ParticleSwarm(modules, n_particles=5)
    for _ in range(6):
        full.step(evaluate)
    expected = full.get_vector()

    modules["linear"].load_params(start)
    np.random.seed(1)
    first = ParticleSwarm(modules, n_particles=5)
    for _ in range(3):
        first.step(evaluate)
    saved_state, saved_random = first.get_state(), np.random.get_state()

    resumed = ParticleSwarm(modules, n_particles=5)  # draws its own initial swarm...
    resumed.load_state(saved_state)  # ...replaced by the saved one
    np.random.set_state(saved_random)
    for _ in range(3):
        resumed.step(evaluate)

    assert resumed.steps == 6
    np.testing.assert_array_equal(resumed.get_vector(), expected)


def test_config_round_trip(problem):
    modules, _ = problem
    optimizer = ParticleSwarm(modules, n_particles=7, omega=0.5, phi_p=1.0, phi_g=2.0, init_scale=0.2)
    config = optimizer.get_config()
    assert Optimizer.from_type(optimizer.type)(modules, **config).get_config() == config


@pytest.mark.parametrize("kwargs", [dict(n_particles=0), dict(init_scale=-0.1)])
def test_rejects_invalid_arguments(problem, kwargs):
    modules, _ = problem
    with pytest.raises(ValueError):
        ParticleSwarm(modules, **kwargs)
