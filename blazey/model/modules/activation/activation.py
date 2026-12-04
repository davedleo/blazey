from blazey.model.modules.module import Module 


class Activation(Module): 
    """Activation"""

    _family: str = "activation"

    def __init__(self, name: str | None = None): 
        super().__init__(name)