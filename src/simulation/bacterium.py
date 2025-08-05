import numpy as np

class Bacterium:
    """Represents a single bacterium in the simulation."""

    def __init__(self, mass: float, position: np.ndarray):
        """
        Initializes a Bacterium.

        Args:
            mass: The mass of the bacterium.
            position: A 3D numpy array representing the position (x, y, z).
        """
        self.mass = mass
        self.position = position

    def migrate(self, speed: float):
        """
        Moves the bacterium in a random direction with a given speed.

        Args:
            speed: The migration speed.
        """
        direction = np.random.rand(3) - 0.5
        direction = direction / np.linalg.norm(direction)
        self.position = self.position + direction * speed

    def proliferate(self, omega: float) -> 'Bacterium | None':
        """
        Determines if the bacterium proliferates based on a given rate.

        Args:
            omega: The proliferation rate.

        Returns:
            A new Bacterium object if proliferation occurs, otherwise None.
        """
        if np.random.rand() < omega:
            # New bacterium is created at a slightly offset position
            offset = (np.random.rand(3) - 0.5) * 0.1
            new_position = self.position + offset
            return Bacterium(mass=self.mass, position=new_position)
        return None
