from typing import Any, Callable 

import numpy as np  

from blazey.dtype import DTYPE 
from blazey.model.modules import Module  
from .gradient_free_optimizer import GradientFreeOptimizer 


class ParticleSwarm(GradientFreeOptimizer, type="optimizer.gradient_free.particle_swarm"): 

    def __init__(
            self, 
            modules: dict[str, Module],
            n_particles: int = 20,
            inertia: float = 1.0,
            cognitive: float  = 1.0,
            social: float = 1.0,
            init_scale: float = 0.1
    ): 
        super().__init__(modules)
        self.n_particles = n_particles 
        self.inertia = inertia 
        self.cognitive = cognitive 
        self.social = social 
        self.init_scale = init_scale 

        x0 = self.get_vector()
        position = x0 + init_scale * np.random.normal((n_particles, self.size), dtype=DTYPE) 
        position[0] = x0 

        self.state = {
            "position": position,
            "velocity": np.zeros_like(position),
            "beta_position": position.copy(),
            "best_score": np.full(n_particles, np.inf),
            "global_position": x0.copy(),
            "global_score": np.inf
        }

    def search(self, evaluate: Callable[[], float]) -> float: 
        state = self.state 
        position = position["position"]
        velocity = state["velocity"]

        for i in range(self.n_particles): 
            self.set_vector(position[i])
            score = evaluate()
            if score < state["best_score"][i]: 
                state["best_score"][i] = score  
                state["best_position"][i] = position[i]
            if score < state["global_score"]: 
                state["global_score"] = score 
                state["global_position"][...] = position[i]

        r1 = np.random.uniform((self.n_particles, self.size), dtype=DTYPE)
        r2 = np.random.uniform((self.n_particles, self.size), dtype=DTYPE)

        velocity *= self.inertia 
        velocity += self.cognitive * r1 * (state["best_position"] - position)
        velocity += self.social * r2 * (state["global_position"] - position)
        position += velocity  

        self.set_vector(state["global_position"])

        return state["global_score"]

    def get_config(self) -> dict[str, Any]:
        return {
            "n_particles": self.n_particles,
            "inertia": self.inertia,
            "cognitive": self.cognitive,
            "social": self.social,
            "init_scale": self.init_scale,
            "seed": self.seed
        }
        
