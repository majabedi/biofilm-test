from .bacterium import Bacterium
from .backend import get_backend
import numpy as np

class Simulation:
    """Manages the agent-based simulation."""

    def __init__(self, n_bacteria: int, speed: float, omega: float, device: str = 'cpu'):
        """
        Initializes the simulation.

        Args:
            n_bacteria: The initial number of bacteria.
            speed: The migration speed of the bacteria.
            omega: The proliferation rate.
            device: The device to run the simulation on ('cpu' or 'gpu').
        """
        self.bacteria = []
        self.speed = speed
        self.omega = omega
        self.backend = get_backend(device)
        for _ in range(n_bacteria):
            self._add_bacterium()

    def _add_bacterium(self, position=None):
        """
        Adds a new bacterium to the simulation.

        Args:
            position: The initial position of the bacterium. If None, a random
                      position is generated.
        """
        if position is None:
            position = self.backend.random((3,)) * 10  # Initial random position in a 10x10x10 box

        # for now all the bacteria will have the same mass
        mass = 1.0

        bacterium = Bacterium(mass=mass, position=position, backend=self.backend)
        self.bacteria.append(bacterium)

    def run_step(self):
        """Runs a single step of the simulation."""
        new_bacteria = []
        for bacterium in self.bacteria:
            bacterium.migrate(self.speed)
            new_bacterium = bacterium.proliferate(self.omega)
            if new_bacterium:
                new_bacteria.append(new_bacterium)

        self.bacteria.extend(new_bacteria)

    def run(self, n_steps: int):
        """
        Runs the simulation for a given number of steps.

        Args:
            n_steps: The number of steps to run the simulation for.
        """
        for _ in range(n_steps):
            self.run_step()

    def get_positions(self):
        """
        Returns the positions of all bacteria.

        Returns:
            A numpy array of shape (n_bacteria, 3) with the positions.
        """
        positions = [b.position for b in self.bacteria]
        if hasattr(self.backend.xp, 'asnumpy'):
            positions = [self.backend.xp.asnumpy(p) for p in positions]
        return np.array(positions)
