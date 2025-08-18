import numpy as np
from .backend import get_backend

class Bacterium:
    """Represents a single bacterium in the simulation."""

    def __init__(self, mass: float, position, backend):
        """
        Initializes a Bacterium.

        Args:
            mass: The mass of the bacterium.
            position: A 3D array representing the position (x, y, z).
            backend: The backend to use for numerical operations.
        """
        self.mass = mass
        self.position = position
        self.backend = backend

    def migrate(self, speed: float):
        """
        Moves the bacterium in a random direction with a given speed.

        Args:
            speed: The migration speed.
        """
        direction = self.backend.random((3,)) - 0.5
        direction = direction / self.backend.norm(direction)
        self.position = self.position + direction * speed

    def proliferate(self, omega: float) -> 'Bacterium | None':
        """
        Determines if the bacterium proliferates based on a given rate.

        Args:
            omega: The proliferation rate.

        Returns:
            A new Bacterium object if proliferation occurs, otherwise None.
        """
        if self.backend.random((1,)) < omega:
            # New bacterium is created at a slightly offset position
            offset = (self.backend.random((3,)) - 0.5) * 0.1
            new_position = self.position + offset
            return Bacterium(mass=self.mass, position=new_position, backend=self.backend)
        return None
