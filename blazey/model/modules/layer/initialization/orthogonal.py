import numpy as np 

from blazey.model.modules.layer.initialization import Initializer 



class Orthogonal(Initializer):

    def __init__(
            self,
            gain: float
    ):
        super().__init__("Orthogonal")
        self.gain = gain

    def initialize(self, shape: tuple[int, ...]) -> np.ndarray:
        flat_shape = (shape[0], int(np.prod(shape[1:])))
        a = np.random.randn(*flat_shape)
        if flat_shape[0] < flat_shape[1]:
            a = a.T
            q, r = np.linalg.qr(a)
            d = np.diag(r)
            ph = np.sign(d)
            q *= ph
            q = q.T
        else:
            q, r = np.linalg.qr(a)
            d = np.diag(r)
            ph = np.sign(d)
            q *= ph
        q = q.reshape(shape)
        return self.gain * q