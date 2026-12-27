# Modules

Every building block of a model (layer, activation, flow, loss) is a node of a computational graph and extends `Module` ([module.py](module.py)). A module holds its parameters, buffers and gradients, implements its forward and backward math, and knows its neighbours in the graph. The graph as a whole is handled by `Graph` and `Model` ([../README.md](../README.md)).

- [Families](#families)
- [Linking a graph](#linking-a-graph)
- [Forward and backward](#forward-and-backward)
- [Parameters, buffers and state](#parameters-buffers-and-state)
- [Identity](#identity)
- [Initializers](#initializers)
- [Writing a module](#writing-a-module)

## Families

Each family has an abstract base class that sets `_family`. Bases aren't registered (they have no `type`), and their subclasses must use types `module.<family>.<name>`: `class Foo(Layer, type="module.loss.foo")` raises at class definition.

| Base | Family | Implemented |
|---|---|---|
| `Layer` ([layer/layer.py](layer/layer.py)) | `layer` | `Linear`, `Bilinear`, `BatchNormalization`, `LayerNormalization`, `Dropout` |
| `Activation` ([activation/activation.py](activation/activation.py)) | `activation` | `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `Softmax` |
| `Flow` ([flow/flow.py](flow/flow.py)) | `flow` | `Input`, `Output`, `Reshape`, `Concatenate`, `Permute`, `Slice`, `Add`, `Multiply` |
| `Loss` ([loss/loss.py](loss/loss.py)) | `loss` | `MSE`, `CrossEntropy`, `CategoricalCrossEntropy` |

### Layers

Layers are the modules with structure beyond element-wise: they may hold trainable parameters (`Linear`), draw randomness (`Dropout`) or behave differently in training and eval (`BatchNormalization`). `Layer` adds `self.cache` for the intermediate results that `gradients` needs beyond the cached `x` and `y`: it is filled only during a training forward and emptied by `clear()`.

- `Linear(in_features, out_features, use_bias=True, w_init=..., b_init=...)`: `y = x @ w + b` on the last axis, any leading axes. The weights are regularized, the bias isn't.
- `Bilinear(in1_features, in2_features, out_features, use_bias=True, w_init=..., b_init=...)`: two inputs with the same leading axes, `y[k] = x1 @ w[:, :, k] @ x2 + b[k]`, linked in that order. `w` has shape `(in1, in2, out)` but is initialized and multiplied as the 2-d view `(in1, in2 * out)`, so the fans match torch (`fan_in = in1`) and every contraction is one matmul.
- **Normalizations:** standardize (mean 0, variance 1, or unit root mean square), then an optional learned `affine` map (`w * x_hat + b`, `w` ones and `b` zeros at start, never regularized). They differ in the axes of the statistics:

  | Layer | Statistics over | Affine parameters | Batch-dependent |
  |---|---|---|---|
  | `BatchNormalization(num_features, mu, eps, affine=True)` | one channel across the batch and spatial axes | per channel | yes: batch statistics in training, running statistics (buffers) in eval |
  | `LayerNormalization(normalized_shape, eps, affine=True)` | the last axes of each sample | element-wise, `normalized_shape` | no |
  | `RMSNormalization(normalized_shape, eps, affine=True)` | the same, root mean square only: no centering, no shift | `w` only | no |
  | `GroupNormalization(num_groups, num_channels, eps, affine=True)` | each group of consecutive channels and the spatial axes, per sample | per channel | no |
  | `InstanceNormalization(num_features, eps, affine=False)` | each channel's spatial axes, per sample: a `GroupNormalization` with one channel per group | per channel | no |
  | `LocalResponseNormalization(size, alpha, beta, k)` | a window of `size` neighbouring channels: `y = x / (k + alpha / size * window_sum(x^2))^beta` | none | no |

  All take channels on axis 1 (`(N, C, *spatial)`, any spatial dims) except the layer and RMS normalizations, which act on the last axes. `GroupNormalization` works on the free `(N, G, C / G * spatial)` view, so its statistics are plain means over a contiguous axis: `InstanceNormalization` inherits it with no extra cost (a dedicated implementation measured the same).
- **Dropout** (inverted, as torch): in training each unit is zeroed with probability `p` (`0 <= p < 1`) and the kept ones are scaled by `1 / (1 - p)`, so every unit keeps its expected value and eval returns the input itself. Masks come from the global NumPy generator (`np.random.seed`), are cached in their reduced shape and broadcast in forward and backward (`dy * mask`); `p = 0` skips the draws.

  `shared_axes` lists the axes along which one draw is shared (size 1 in the mask), so the dropped unit is everything along them; the batch axis is never shared:

  | Layer | Dropped unit | Mask for `(N, C, H, W)` |
  |---|---|---|
  | `Dropout(p)` | one value: MLPs, transformers | `(N, C, H, W)` |
  | `Dropout(p, shared_axes=(2, 3))` | one channel of one sample: conv nets (`(2,)` / `(2, 3, 4)` for 1d / 3d inputs, torch's `Dropout1d/2d/3d`) | `(N, C, 1, 1)` |
  | `Dropout(p, shared_axes=(1,))` on `(N, T, F)` | one feature across all time steps: locked dropout for RNNs | — |
  | `DropPath(p)` | one whole sample, any dimensions: stochastic depth on residual branches, `x + DropPath(f(x))` | `(N, 1, 1, 1)` |
  | `AlphaDropout(p, shared_axes=())` | as `Dropout`, but dropped units take SELU's saturation value and an affine map keeps mean 0 and variance 1 (SELU networks); `shared_axes=(2, 3)` drops channels (torch's `FeatureAlphaDropout`) | `(N, C, H, W)` |

### Activations

Functions of one input, element-wise or per axis, usually without parameters. The family holds both the classic activations and the math functions: `Tanh` is a math function too. The output has the input's shape, except for `GLU`, which halves its axis.

- **Activations:**

  | Group | Activations |
  |---|---|
  | ReLU family | `ReLU`, `LeakyReLU(alpha)`, `PReLU(num_parameters, init)` (learnable slope), `RReLU(lower, upper)` (random slope), `ELU(alpha, scale)`, `SELU`, `CELU(alpha)` |
  | smooth | `GELU(approximate=False)`, `SiLU(beta=1)`, `Swish(beta=1)`, `Mish`, `Softplus(beta=1)`, `Snake(alpha=1)` |
  | piecewise linear | `Clip(low, high)`, `Hardtanh(low, high)`, `ReLU6`, `Hardsigmoid`, `Hardswish` |
  | thresholding | `Threshold(threshold, value)`, `Hardshrink(threshold)`, `Softshrink(threshold)` |
  | squashing | `Sigmoid`, `LogSigmoid`, `Tanh`, `Softsign`, `Tanhshrink` |
  | local and periodic | `Gaussian` (element-wise RBF), `Sin(omega=1)`, `Cos(omega=1)` |
  | per axis | `Softmax(axis=-1)`, `LogSoftmax(axis=-1)`, `Softmin(axis=-1)`, `GLU(axis=-1, activation)` |

  Named special cases and aliases are thin subclasses: `SELU` is an `ELU` with fixed constants, `ReLU6` a `Clip(0, 6)`, and `Hardtanh`, `Swish` and `Softmin` are `Clip`, `SiLU` and `Softmax` under their usual names (`Softmin` negates its input). `GLU` splits its input in halves `a, b` along `axis` and returns `a * activation(b)`: `Sigmoid` (the default) gives GLU, `SiLU` SwiGLU, `GELU` GeGLU. The activation is given as an instance, a type or a config, saved in `GLU`'s config, and isn't a graph node, so `GLU` forwards `train`, `eval` and `clear` to it. `RReLU` draws one slope per element in training (global NumPy generator, seeded by `np.random.seed`) and uses their mean in eval. Softmax normalizes along `axis` (the last one by default, the classes); losses fuse it, so it belongs to the inference branch only. `LogSoftmax` and `LogSigmoid` are the stable versions of `Log` after `Softmax` or `Sigmoid`, which underflow to `-inf`. `PReLU` is the only activation with a parameter: one slope, or one per feature of the last axis, not regularized. NumPy has no `erf`, so the exact `GELU` uses a rational fit of `erfc` (relative error below `1.2e-7`, accurate in the tails).
- **Math:** `Exp`, `Log(eps)`, `Abs`, `Reciprocal(eps)`, `Power(p, eps)`, `Logit(eps)` (the inverse of `Sigmoid`). `Power` covers square (`p = 2`) and square root (`p = 0.5`). Combined with the flows they cover the rest of the algebra: divide is `Reciprocal` then `Multiply`.

Functions undefined or singular at 0 take an `eps` that keeps forward and backward finite there, `1e-7` by default (`eps=0` gives the plain function):

| Function | Computes | At `x = 0` |
|---|---|---|
| `Log` | `ln(x + eps)`, for `x >= 0` | `ln(eps)`, derivative `1 / eps` |
| `Reciprocal` | `1 / (x + eps * sign(x))`, sign kept | `±1 / eps`, so `\|y\| <= 1 / eps` everywhere |
| `Power` | `(x + eps * sign(x))^p`, for `x >= 0` if `p` isn't an integer | finite; `eps` defaults to `1e-7` only when `p < 1` (singular at 0), else 0 |
| `Logit` | `ln(z / (1 - z))`, `z` = `x` clipped to `[eps, 1 - eps]` | `ln(eps / (1 - eps))`, derivative 0 where clipped; singular at 0 and 1, so it clips instead of shifting, and `eps` defaults to `1e-6` (`1 - 1e-7` rounds to 1 in float32) |

`Exp` overflows to `inf` for `x > 88` in float32. `Power` uses Python's `**`, which takes NumPy's fast paths for `p = 2` and `0.5` (about 10x faster than other exponents), and its backward avoids a second power when it can (`y / base` when `eps > 0`, `base` itself when `p = 2`). `Reciprocal` stays separate because `** -1` has no fast path: it is about 5x faster than `Power(-1)`.

### Flows

Flows route arrays without learning.

- `Input` is the entry point of the graph, fed by name (`Input(name="X")` receives `data["X"]`). It keeps the gradient with respect to the data in `dy`.
- `Output` marks the arrays returned at inference. Only the ancestors of the fed sinks run, so at inference the loss branch and the target `Input` are skipped.
- `Reshape(shape)` reshapes every sample, `(N, ...) -> (N, *shape)`: `shape` excludes the batch axis and may infer one entry with `-1`. It covers flatten (`Reshape((-1,))`), unflatten (`Reshape((28, 28))`), squeeze and unsqueeze (removing or adding 1s).
- `Concatenate(axis=-1)` joins any number of inputs along an existing axis. Stack is a `Reshape` adding a size-1 axis to each input, then a `Concatenate` along it.
- `Permute(axes)` reorders the axes, keeping the batch first: `Permute((0, 3, 1, 2))` turns `(N, H, W, C)` into `(N, C, H, W)`.
- `Slice(start, stop, axis=-1)` takes `x[start:stop]` along an axis. Select is `Slice(i, i + 1)` followed by a `Reshape` dropping the axis, and a split is one `Slice` per part.
- `Add(weights=None)` is the weighted sum of two or more inputs, `w0 * x0 + w1 * x1 + ...` (all weights 1 by default). It covers sum, subtraction (`weights=(1, -1)`), mean (`(0.5, 0.5)`) and weighted sums.
- `Multiply()` is the element-wise product of two or more inputs (gating, masks). Divide is a `Reciprocal` followed by a `Multiply`.

Axes are NumPy axes that include the batch (axis 0), and no flow acts along the batch: joining or slicing it would misalign samples and targets. `Input`, `Output`, `Reshape`, `Permute` and `Slice` return a read-only view: no copy, but a module (or a user) writing into the data, a prediction or a view raises instead of corrupting the caller's array or a cached `y` that backward still needs. `Input` doesn't cast: data is converted to `float32` once, by the `Dataset`.

| Flow | Forward | Backward |
|---|---|---|
| `Reshape` | view (a copy if the input isn't contiguous) | view of `dy` |
| `Concatenate` | one new array | views of `dy`, split at the input sizes |
| `Permute` | strided view | strided view of `dy` (inverse permutation, computed once) |
| `Slice` | view | `dy` written into one zero array of the input shape |
| `Add` | one new array, weights 1 and -1 without scaling | one array per distinct weight (weight 1 shares `dy` itself) |
| `Multiply` | one new array | prefix and suffix products: O(n) multiplications, no division |

### Losses

Losses take the target first and the prediction second, `function(y_true, y_pred)`, and return a scalar averaged over the batch. The base accepts any number of inputs, so a loss can have more components (a mask, sample weights), and each concrete loss declares its count (2 for the current ones). `gradients(dy)` receives `None`, since the loss starts the chain, and returns one gradient per input, `None` for the target. Like `Layer`, `Loss` has a `cache`, filled only by a training forward.

| Loss | `y_true` | `y_pred` | Gradient |
|---|---|---|---|
| `MSE` | same shape as `y_pred` | any | `2 (y_pred - y_true) / size` |
| `CategoricalCrossEntropy` | integer labels, `y_pred.shape[:-1]`: `(N,)` for `(N, C)` | logits | `(softmax - one_hot) / N` |
| `CrossEntropy` | distributions, same shape as `y_pred`, rows summing to 1 | logits | `(softmax - y_true) / N` |

- **Classification losses take logits and fuse the softmax**: shifted by the max and computed with log-sum-exp, they are stable for any logits, and the gradient stays bounded.
- **`CategoricalCrossEntropy`** never builds the one-hot: the value gathers one log-probability per sample, and the gradient is the cached softmax with 1 subtracted at the true class, in place.
- **`CrossEntropy`** compares target distributions with the softmax: one-hot, soft labels, label smoothing, mixup or distillation targets. Its gradient `softmax - y_true` is exact only when every row sums to 1 (in general it is `softmax · Σy - y`), so this is checked on every forward: multi-hot targets raise instead of training on a wrong gradient.
- Both cross-entropies average over the samples, every axis but the last, so `(N, T, C)` sequences work too. `MSE` averages over all elements.

```python
x, y = Input(name="x"), Input(name="y")
logits = x.link(Linear(784, 128)).link(ReLU()).link(Linear(128, 10))

loss = CategoricalCrossEntropy()
y.link(loss)                                       # prev[0]: y_true, integer labels
logits.link(loss)                                  # prev[1]: y_pred
logits.link(Softmax()).link(Output(name="probs"))  # inference: the loss branch is skipped
```

## Linking a graph

`a.link(b)` connects `a -> b` and returns `b`, so links can be chained: `a.link(b).link(c)`.

- `prev` is ordered: the order of the `link` calls defines the order of the arguments of `function`.
- Duplicate edges are allowed (`a.link(add); a.link(add)` computes `a + a`).
- Each class declares how many inputs it takes in `_n_inputs`, and `link` rejects any extra one. The default is 1 (layers, activations). The `Flow` and `Loss` bases accept any number and concrete classes narrow it: `Input` takes 0, `Output`, `Reshape`, `Permute` and `Slice` 1, the losses 2. Variadic classes (`_n_inputs = None`) can declare a minimum in `_min_inputs`, checked when the model is built: `Concatenate`, `Add` and `Multiply` take at least 2.
- Classes with `_is_sink = True` (losses, `Output`) can't feed other modules.
- `Graph` checks the result: every module has all its declared inputs, every source is an `Input`, every branch ends in a sink, no cycles.

## Forward and backward

In training mode (`train()`), `forward` caches references (not copies) to the inputs and the output. `eval()` disables caching and frees the cache.

Backpropagation visits the modules in reverse topological order (the `Model` handles it):

1. each consumer in `next` calls `accumulate(d)` on the module, and the contributions are summed into `dy`;
2. `backward()` runs once on the total and pushes one gradient per input to `prev`;
3. losses start the chain, and multiple losses are summed at the modules they share.

A module that received no gradient (not on a path to a loss) is skipped, except sinks: a loss runs with `dy = None`, and `Output` pushes nothing back. A `None` input gradient (a loss target) isn't pushed, so the target's `Input` never receives one.

## Parameters, buffers and state

- `add_param(key, value, regularized=False)` registers a trainable array: cast to `float32`, contiguous, with a zero gradient of the same shape. `regularized=True` lets the optimizer's regularizer act on it: weights yes, biases and normalization parameters no.
- `add_buffer(key, value)` registers non-trainable state, cast to `float32` (e.g. running statistics).
- `get_params`, `get_buffers`, `get_grads` return the dict itself (references, so optimizers update in place); `copy=True` returns independent copies.
- `load_params`, `load_buffers` write into the existing arrays in place, check shapes and, with `strict=True` (default), raise on missing or unexpected keys.
- `zero_grads()` resets gradients in place, `zero_dy()` the accumulated output gradient, `clear()` drops the cached activations.

## Identity

| Attribute | Meaning | Example |
|---|---|---|
| `type` | class lineage `module.<family>.<name>`, set at class definition | `"module.layer.linear"` |
| `root` | first segment of `type`, always `"module"` | `"module"` |
| `family` | second segment of `type`, fixed by the base class | `"layer"` |
| `id` | unique runtime counter for debugging, not stable across runs, never saved | `17` |
| `name` | optional readable label: the key of an `Input` in the data, of a sink in the results | `"encoder"` |

`type`, `root` and `family` describe the class, so every instance shares them; `id` and `name` describe one instance. In a model, modules are identified by their graph key, `type` plus a per-model index (`module.layer.linear.0`). `Module.from_type(key)` returns the registered class, and `Module.get(spec)` builds an instance from a type key or a `to_config()` dict.

## Initializers

Initializers ([layer/initialization/](layer/initialization/)) create the starting values of layer parameters. They have their own registry, with two-segment types `initializer.<name>` (no families). Layers accept an initializer in three forms, all resolved by `Initializer.get`:

```python
Linear(8, 3, w_init=XavierNormal(gain=0.5))                                    # instance
Linear(8, 3, w_init="initializer.xavier_normal")                               # type, default arguments
Linear(8, 3, w_init={"type": "initializer.xavier_normal", "gain": 0.5})        # config, as saved by to_config()
```

| Type | Distribution |
|---|---|
| `initializer.constant`, `initializer.zeros` | fixed value |
| `initializer.gaussian` | N(mean, std²) |
| `initializer.uniform` | U[low, high) |
| `initializer.variance_scaling` | std = gain / √fan, normal or uniform, with fan = fan_in, fan_out or their average |
| `initializer.xavier_normal`, `initializer.xavier_uniform` | variance scaling, fan = average, gain 1 |
| `initializer.kaiming_normal`, `initializer.kaiming_uniform` | variance scaling, fan = fan_in, gain √2 (ReLU) |
| `initializer.orthogonal` | (semi-)orthogonal matrix scaled by gain |

Fans follow the weight layouts: `(in, out)` for linear layers and `(out, in, *kernel)` for convolutions. To write an initializer, implement `sample(shape)` and `get_config()`; callers use `initialize(shape)`, which wraps `sample` and casts the result to `float32`. Randomness comes from the global NumPy generator.

## Writing a module

Subclass the base of the family and declare the type in the class signature, which also registers the class. Then implement:

- `function(*x)`: forward math, one array per input in `prev` order.
- `gradients(dy)`: backward math. Read the cached `self.x` (tuple of inputs), `self.y` (output) and, for layers and losses, `self.cache`. Accumulate (`+=`, never `=`) into `self.grads`, and return one gradient per input in `prev` order, or `None` for an input that needs none (a loss target). `dy` is `None` for losses. **Never modify `dy` in place**: `Concatenate` passes views of the same `dy` to several modules, so a write would corrupt their gradients (write into a new array, e.g. `g = dy * ...`, then work on `g`).
- `_n_inputs` (class attribute) if the module doesn't take exactly one input: `None` for any number, `0` for sources. `_is_sink = True` if it can't feed other modules.
- `get_config()`: JSON-serializable constructor arguments, so that `cls(**config)` rebuilds the module (and `Model.load` can).

A simplified version of [Linear](layer/linear.py):

```python
class Linear(Layer, type="module.layer.linear"):

    def __init__(
            self,
            in_features: int,
            out_features: int,
            w_init: Initializer | str | dict = "initializer.kaiming_uniform",
            name: str | None = None
    ):
        super().__init__(name)
        self.in_features = in_features
        self.out_features = out_features
        self.w_init = Initializer.get(w_init)
        self.add_param("w", self.w_init.initialize((in_features, out_features)), regularized=True)
        self.add_param("b", np.zeros(out_features))

    def function(self, x: np.ndarray) -> np.ndarray:
        return x @ self.params["w"] + self.params["b"]

    def gradients(self, dy: np.ndarray) -> np.ndarray:
        (x,) = self.x
        # Leading axes (batch, sequence, ...) are flattened into one
        x_2d = x.reshape(-1, self.in_features)
        dy_2d = dy.reshape(-1, self.out_features)
        self.grads["w"] += x_2d.T @ dy_2d
        self.grads["b"] += dy_2d.sum(axis=0)
        return dy @ self.params["w"].T

    def get_config(self) -> dict:
        return {"in_features": self.in_features, "out_features": self.out_features, "w_init": self.w_init.to_config()}
```

Every new module gets unit tests, with its gradients checked against finite differences by `check_gradients` ([tests/gradcheck.py](../../../tests/gradcheck.py)). A module whose constructor has required arguments must be added to `MODULE_SPECS` in [tests/test_dtype.py](../../../tests/test_dtype.py), which checks that every registered module keeps `float32` through forward and backward.
