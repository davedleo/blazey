# alpha_dropout.py
import numpy as np

from .dropout import Dropout


ALPHA = -1.7580993408473766  # SELU's negative saturation, -scale * alpha


class AlphaDropout(Dropout, type="module.layer.alpha_dropout"):

    def function(self, x: np.ndarray) -> np.ndarray:
        if not self.is_training or self.p == 0.0:
            return x

        keep = np.random.random(self.mask_shape(x)) >= self.p
        a = ((1.0 - self.p) * (1.0 + self.p * ALPHA ** 2)) ** -0.5
        b = -a * ALPHA * self.p

        mask = keep.astype(x.dtype)
        mask *= a
        self.cache["mask"] = mask

        y = np.where(keep, x, ALPHA)
        y *= a
        y += b
        return y