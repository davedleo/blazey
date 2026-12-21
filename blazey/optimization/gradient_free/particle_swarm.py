from typing import Any, Callable

import numpy as np

from blazey.dtype import DTYPE
from blazey.model.modules import Module
from .gradient_free_optimizer import GradientFreeOptimizer


class ParticleSwarm(GradientFreeOptimizer, type="optimizer.gradient_free.particle_swarm"):
    """
    Particle swarm optimization: each particle is a full parameter vector, pulled toward the best point it
    found (personal) and the best point the whole swarm found (global).

        velocity = omega * velocity + phi_p * r_p * (personal - position) + phi_g * r_g * (global - position)
        position = position + velocity

    r_p, r_g ~ U(0, 1) per coordinate. Default coefficients: Clerc-Kennedy constriction (stable without tuning).

    Arguments:
        - n_particles: swarm size, one evaluate() call per particle per step
        - omega: inertia weight, share of the velocity kept between steps
        - phi_p: pull toward the personal best
        - phi_g: pull toward the global best
        - init_scale: std of the gaussian spread of the swarm around the current params (particle 0 is
          exactly the current params, so the first step never does worse than them)

    State:
        position and velocity (n_particles, size), personal_position (n_particles, size) and
        personal_score (n_particles,), global_position (size,) and global_score.
        After every step the modules hold global_position.

    Randomness comes from the global numpy generator (np.random.seed for reproducibility).
    """

    def __init__(
            self,
            modules: dict[str, Module],
            n_particles: int = 20,
            omega: float = 0.7298,
            phi_p: float = 1.49618,
            phi_g: float = 1.49618,
            init_scale: float = 0.1
    ):
        super().__init__(modules)
        if n_particles < 1:
            raise ValueError(f"n_particles must be at least 1, got {n_particles}")
        if init_scale < 0:
            raise ValueError(f"init_scale must be non-negative, got {init_scale}")

        self.n_particles = n_particles
        self.omega = omega
        self.phi_p = phi_p
        self.phi_g = phi_g
        self.init_scale = init_scale

        x0 = self.get_vector()
        position = x0 + init_scale * np.random.standard_normal((n_particles, self.size)).astype(DTYPE)
        position[0] = x0

        self.state = {
            "position": position,
            "velocity": np.zeros_like(position),
            "personal_position": position.copy(),
            "personal_score": np.full(n_particles, np.inf),
            "global_position": x0.copy(),
            "global_score": np.inf
        }

    def search(self, evaluate: Callable[[], float]) -> float:
        state = self.state
        position = state["position"]
        velocity = state["velocity"]

        # 1. score every particle, update the personal and global bests
        for i in range(self.n_particles):
            self.set_vector(position[i])
            score = evaluate()
            if score < state["personal_score"][i]:
                state["personal_score"][i] = score
                state["personal_position"][i] = position[i]
            if score < state["global_score"]:
                state["global_score"] = score
                state["global_position"][...] = position[i]  # copy: position[i] is a view that moves below

        # 2. move the whole swarm at once
        r_p = np.random.random((self.n_particles, self.size)).astype(DTYPE)
        r_g = np.random.random((self.n_particles, self.size)).astype(DTYPE)

        velocity *= self.omega
        velocity += self.phi_p * r_p * (state["personal_position"] - position)
        velocity += self.phi_g * r_g * (state["global_position"] - position)
        position += velocity

        # 3. leave the modules on the best params found so far
        self.set_vector(state["global_position"])
        return state["global_score"]

    def get_config(self) -> dict[str, Any]:
        return {
            "n_particles": self.n_particles,
            "omega": self.omega,
            "phi_p": self.phi_p,
            "phi_g": self.phi_g,
            "init_scale": self.init_scale
        }
