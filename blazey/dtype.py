"""
Floating point type of every array the library creates: parameters, gradients, buffers and initializer samples.

float32 halves memory and roughly doubles the speed of matmuls (BLAS sgemm) and element-wise ops compared to
float64, while its precision (eps ~ 1.2e-7) is far below the noise of minibatch training. Numerical constants
must be representable next to 1 in float32 (e.g. eps = 1e-7, not 1e-12: in float32 1 - 1e-12 == 1).
Gradient checks run in float64 (tests/gradcheck.py), where finite differences are accurate.
"""

import numpy as np


DTYPE = np.float32
