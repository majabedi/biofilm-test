import unittest
import numpy as np
import sys
import os

# Add the src directory to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.simulation.bacterium import Bacterium

class TestBacterium(unittest.TestCase):

    def setUp(self):
        """Set up a bacterium for testing."""
        self.mass = 1.0
        self.position = np.array([1.0, 2.0, 3.0])
        self.bacterium = Bacterium(mass=self.mass, position=self.position.copy())

    def test_initialization(self):
        """Test that the bacterium is initialized correctly."""
        self.assertEqual(self.bacterium.mass, self.mass)
        np.testing.assert_array_equal(self.bacterium.position, self.position)

    def test_migrate(self):
        """Test the migration of the bacterium."""
        initial_position = self.bacterium.position.copy()
        self.bacterium.migrate(speed=0.1)
        self.assertFalse(np.array_equal(self.bacterium.position, initial_position))
        # Check that the distance moved is close to the speed
        distance = np.linalg.norm(self.bacterium.position - initial_position)
        self.assertAlmostEqual(distance, 0.1, places=5)


    def test_proliferate_never(self):
        """Test that the bacterium does not proliferate when omega is 0."""
        new_bacterium = self.bacterium.proliferate(omega=0)
        self.assertIsNone(new_bacterium)

    def test_proliferate_always(self):
        """Test that the bacterium proliferates when omega is 1."""
        np.random.seed(42)
        new_bacterium = self.bacterium.proliferate(omega=1)
        self.assertIsNotNone(new_bacterium)
        self.assertIsInstance(new_bacterium, Bacterium)
        self.assertFalse(np.array_equal(new_bacterium.position, self.bacterium.position))

if __name__ == '__main__':
    unittest.main()
