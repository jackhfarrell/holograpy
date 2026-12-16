"""Physical scales for Einstein–Maxwell gravity with tensionless insulating edges."""

from dataclasses import dataclass, fields


@dataclass
class Parameters:
    """Physical scales and sources for the reference and the two walls.

    T and mu are inverse lengths, W and L are lengths, kappa2 is a length squared and gF2 is
    dimensionless. The bulk Maxwell action is -F²/(4*gF2), and the wall scalar has fixed
    gradient kw along x.
    """

    T: float = 0.2
    mu: float = 0.0
    W: float = 3.0
    L: float = 1.0
    kappa2: float = 0.5
    gF2: float = 1.0
    kw: float = 0.0

    def __post_init__(self):
        """Convert physical inputs to Python floats for scalar arithmetic with jets."""
        # NumPy scalar multiplication tries to unpack the tensor derivative tuples
        for scale in fields(self):
            setattr(self, scale.name, float(getattr(self, scale.name)))
