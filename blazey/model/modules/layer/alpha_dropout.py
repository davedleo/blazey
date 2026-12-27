import numpy as np

from .dropout import Dropout


ALPHA = -1.7580993408473766  # SELU's negative saturation, -scale * alpha


class AlphaDropout(Dropout, type="module.layer.alpha_dropout"):
    """
    Dropout for SELU networks (Klambauer et al., 2017): dropped units are set to SELU's saturation value instead
    of 0, then the affine map a * x + b restores zero mean and unit variance (for standardized inputs), which
    plain dropout would break. Eval is the identity. shared_axes as in Dropout, standard settings:

        network          input              shared_axes   drops                                       typical p
        SELU MLP         (N, F)             ()            single features                             0.05 - 0.1
        SELU CNN 1d      (N, C, L)          (2,)          whole channels (torch FeatureAlphaDropout)  0.05 - 0.1
        SELU CNN 2d      (N, C, H, W)       (2, 3)        whole feature maps                          0.05 - 0.1
        SELU CNN 3d      (N, C, D, H, W)    (2, 3, 4)     whole volumes                               0.05 - 0.1

        a = ((1 - p) * (1 + p * ALPHA^2))^(-1/2),  b = -a * ALPHA * p

    Derivative: dy * a where kept, 0 where dropped: Dropout's gradients, with the cached mask a * keep.
    """

    def function(self, x: np.ndarray) -> np.ndarray:
        if not self.is_training or self.p == 0.0:
            return x

        keep = np.random.random(self.mask_shape(x)) >= self.p
        a = ((1.0 - self.p) * (1.0 + self.p * ALPHA ** 2)) ** -0.5
        b = -a * ALPHA * self.p

        mask = keep.astype(x.dtype)
        mask *= a
        self.cache["mask"] = mask

        y = np.where(keep, x, ALPHA)  # keep is broadcast over the shared axes
        y *= a
        y += b
        return y
