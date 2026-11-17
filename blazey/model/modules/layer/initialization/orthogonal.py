from typing import Any

import numpy as np

from .initializer import Initializer


class Orthogonal(Initializer, type="initializer.orthogonal"):
    """
    Saxe et al. (2014): (semi-)orthogonal matrix scaled by gain.

    The array is viewed as a (shape[0], prod(shape[1:])) matrix: its rows are orthonormal if it is wide,
    its columns if it is tall. Sampled as the Q factor of a Gaussian matrix, with the signs of
    diag(R) folded into Q so that the distribution is uniform (Haar) over orthogonal matrices.
    """

    def __init__(self, gain: float = 1.0):
        self.gain = gain

    def initialize(self, shape: tuple[int, ...]) -> np.ndarray:
        if len(shape) < 2:
            raise ValueError(f"orthogonal needs a shape with at least 2 dimensions, got {shape}")

        rows, cols = shape[0], int(np.prod(shape[1:]))
        transpose = rows < cols  # QR on the tall orientation

        a = np.random.normal(size=(cols, rows) if transpose else (rows, cols))
        q, r = np.linalg.qr(a)
        q *= np.sign(np.diag(r))

        if transpose:
            q = q.T

        return self.gain * q.reshape(shape)

    def get_config(self) -> dict[str, Any]:
        return {"gain": self.gain}
