# Optimization

Optimizers update the parameters of a model in place. They come in two families, each with its own base class and its own way of taking a step:

| Family | Base | `step` | Implemented |
|---|---|---|---|
| `gradient` | `GradientOptimizer` ([gradient/](gradient/)) | `step()`, after `model.backward()` | `StochasticGradientDescent`, `Adam` |
| `gradient_free` | `GradientFreeOptimizer` ([gradient_free/](gradient_free/)) | `step(evaluate)`, with a callable returning the loss | `ParticleSwarm` |

- [The Optimizer base](#the-optimizer-base)
- [Gradient optimizers](#gradient-optimizers)
- [Regularizers](#regularizers)
- [Gradient-free optimizers](#gradient-free-optimizers)
- [State and configs](#state-and-configs)
- [Writing an optimizer](#writing-an-optimizer)

## The Optimizer base

`Optimizer` ([optimizer.py](optimizer.py)) receives the modules to optimize, usually `model.modules` (any `{key: module}` dict works), and collects their parameters once, as a list of entries holding references to the module arrays:

```python
optimizer.params[0]
# {"key": "module.layer.linear.0.w", "param": <array>, "grad": <array>, "regularized": True}
```

Updates write into `param` in place, so the modules see the new values with no re-linking. `regularized` comes from the module (`add_param(..., regularized=True)`): weights yes, biases and normalization parameters no. The base also holds `steps` (the number of steps taken) and `state` (whatever the optimizer keeps between steps).

## Gradient optimizers

```python
from blazey.optimization import Adam, StochasticGradientDescent

optimizer = StochasticGradientDescent(model.modules, lr=0.05, beta=0.9, nesterov=True)

model.train()
for batch in train:
    optimizer.zero_grads()
    model.forward(batch)
    model.backward()
    optimizer.step()
```

`GradientOptimizer.step()` visits every parameter: it applies the decoupled regularization, if any, then calls `update(param, state)`, the math of the concrete optimizer. `direction(param)` returns a new array with the gradient, plus the regularizer gradient when coupled. The per-parameter buffers live in `state[param key]`.

### StochasticGradientDescent

The update of `torch.optim.SGD`:

```
d = grad (+ regularizer gradient if coupled)
momentum = d                                        first step
momentum = beta * momentum + (1 - dampening) * d    next steps
d = d + beta * momentum                             nesterov
d = momentum                                        otherwise
w -= lr * d
```

| Argument | Default | Meaning |
|---|---|---|
| `lr` | `1e-3` | learning rate |
| `beta` | `0.0` | momentum coefficient, in [0, 1); 0 keeps no buffer |
| `dampening` | `0.0` | share of the new direction removed before entering the buffer |
| `nesterov` | `False` | look-ahead along the buffer (needs `beta > 0` and `dampening = 0`) |

The coefficient is `beta` and the state is `momentum`: the buffer itself is the momentum.

### Adam

The update of `torch.optim.Adam`:

```
m = beta1 * m + (1 - beta1) * d            first moment: running mean of the direction
v = beta2 * v + (1 - beta2) * d²           second moment: running mean of its square
v = max(v_max, v)                          amsgrad only: v never shrinks
w -= lr / (1 - beta1^t) * m / (sqrt(v / (1 - beta2^t)) + eps)
```

| Argument | Default | Meaning |
|---|---|---|
| `lr` | `1e-3` | learning rate |
| `beta1`, `beta2` | `0.9`, `0.999` | decay of the first and second moments, in [0, 1) |
| `eps` | `1e-8` | added to the denominator |
| `amsgrad` | `False` | use the running maximum of the second moment |

The `(1 - beta^t)` terms correct the bias of `m` and `v` toward 0 in the first steps, so the first step moves every parameter by about `lr` (exactly `lr · grad / (|grad| + eps)`). The square, square root and division reuse the direction array as scratch: two temporaries per step. With `decouple_regularization=True`, Adam becomes AdamW.

## Regularizers

Regularizers ([gradient/regularization/](gradient/regularization/)) are penalties plugged into gradient optimizers. Responsibilities are split three ways:

- the **module** says *which* parameters are regularized (the `regularized` flag),
- the **regularizer** says *what* the penalty is: `function(w)` (its value) and `gradient(w)`,
- the **optimizer** says *how* it is applied: coupled or decoupled.

| Type | Penalty | Gradient |
|---|---|---|
| `regularizer.l1` (`L1(gamma)`) | `gamma · Σ\|w\|` | `gamma · sign(w)` |
| `regularizer.l2` (`L2(gamma)`) | `gamma / 2 · Σw²` | `gamma · w` |
| `regularizer.elastic_net` (`ElasticNet(l1, l2, normalize, gamma)`) | `gamma · (l1 · Σ\|w\| + l2 / 2 · Σw²)` | `gamma · (l1 · sign(w) + l2 · w)` |

```python
from blazey.optimization.gradient.regularization import L2

# Coupled (default): the regularizer gradient joins the loss gradient in direction(),
# so it goes through momentum and adaptive scaling (classic weight decay in SGD)
StochasticGradientDescent(model.modules, lr=0.1, regularizer=L2(gamma=1e-4))

# Decoupled: w -= lr * regularizer.gradient(w) before the update, independent of the
# optimizer statistics (AdamW)
Adam(model.modules, lr=1e-3, regularizer="regularizer.l2", decouple_regularization=True)
Adam(model.modules, regularizer={"type": "regularizer.l2", "gamma": 1e-2}, decouple_regularization=True)
```

A regularizer is passed as an instance, a type key or a config dict, resolved by `Regularizer.get`. Gradient-free optimizers take no regularizer: they see only loss values, so a penalty belongs in the `evaluate` callable.

## Gradient-free optimizers

Gradient-free optimizers need no backward pass. `step(evaluate)` takes a callable that runs the forward pass on the current parameters and returns the loss; the optimizer tries candidate parameters, leaves the best ones in the modules and returns their loss.

```python
from blazey.optimization import ParticleSwarm

optimizer = ParticleSwarm(model.modules, n_particles=30)
model.eval()                                   # forward only, nothing to cache

def evaluate() -> float:
    return float(model.forward({"X": X_train, "y": y_train})["loss"])

for epoch in range(200):
    best = optimizer.step(evaluate)            # n_particles forward passes
```

`evaluate` should be **deterministic** (a fixed set, typically the whole training set): the optimizer compares scores across steps, and scores from different mini-batches aren't comparable.

`GradientFreeOptimizer` sees the parameters as one flat vector: `get_vector()` concatenates them into a new array of length `size`, and `set_vector(v)` writes one back into the module arrays, in place.

### ParticleSwarm

Each particle is a full parameter vector, pulled toward the best point it has found (personal) and the best point the swarm has found (global):

```
velocity = omega · velocity + phi_p · r_p · (personal - position) + phi_g · r_g · (global - position)
position = position + velocity
```

| Argument | Default | Meaning |
|---|---|---|
| `n_particles` | `20` | swarm size: one `evaluate` call per particle per step |
| `omega` | `0.7298` | inertia weight: share of the velocity kept between steps |
| `phi_p`, `phi_g` | `1.49618` | pull toward the personal and the global best |
| `init_scale` | `0.1` | spread of the swarm around the current parameters |

`r_p` and `r_g` are drawn from U(0, 1) per coordinate. The defaults are the constriction coefficients of Clerc and Kennedy (χ ≈ 0.7298 for φ = 4.1), which converge without tuning. Particle 0 starts exactly at the current parameters, so the first step never does worse than them, and after every step the modules hold the global best. The state holds three `(n_particles, size)` matrices (position, velocity, personal best), so the swarm suits small models: on large ones, the search space outgrows it.

## State and configs

```python
state = optimizer.get_state()        # deep copy: {"steps": 12, "state": {...}}
optimizer.load_state(state)          # restores it (copied, the source stays untouched)

config = optimizer.get_config()      # JSON-serializable constructor arguments, modules excluded
rebuilt = Optimizer.from_type(optimizer.type)(model.modules, **config)
```

Resuming from `get_state` continues bit-identically, for SGD and Adam buffers alike. ParticleSwarm draws from the global NumPy generator, so an exact resume also restores `np.random.get_state()`.

## Writing an optimizer

Subclass the family base with a type key `optimizer.<family>.<name>`:

- **Gradient:** implement `update(param, state)`. Typically `d = self.direction(param)` (a new array, safe to modify in place), transform `d` with the buffers in `state` (created on the first step), then `param["param"] -= self.lr * d`. An optimizer that applies the penalty its own way checks `self.is_regularized(param)` first.
- **Gradient-free:** implement `search(evaluate)`. Try candidates with `set_vector` + `evaluate()`, keep everything you need between steps in `self.state`, leave the best parameters in the modules and return their loss.
- Implement `get_config()`, extending the parent's (`{**super().get_config(), ...}`).

Every optimizer is tested against a step-by-step reference of its math, including resume from `get_state` and configs ([tests/optimization/](../../tests/optimization/)).
