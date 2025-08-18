import unittest
import numpy as np
import sys
import os

# Add the src directory to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.simulation.simulation import Simulation

def is_gpu_available():
    try:
        import cupy
        cupy.cuda.runtime.getDeviceCount()
        return True
    except (ImportError, cupy.cuda.runtime.CUDARuntimeError):
        return False

class TestSimulationCPU(unittest.TestCase):
    device = 'cpu'

    def setUp(self):
        """Set up a simulation for testing."""
        np.random.seed(42)
        self.n_bacteria = 5
        self.speed = 0.1
        self.omega = 0.5
        self.simulation = Simulation(
            n_bacteria=self.n_bacteria,
            speed=self.speed,
            omega=self.omega,
            device=self.device
        )

    def test_initialization(self):
        """Test that the simulation is initialized correctly."""
        self.assertEqual(len(self.simulation.bacteria), self.n_bacteria)

    def test_run_step(self):
        """Test a single step of the simulation."""
        initial_positions = self.simulation.get_positions()
        initial_n_bacteria = len(self.simulation.bacteria)

        self.simulation.run_step()

        # Some bacteria should have moved
        self.assertFalse(np.array_equal(
            self.simulation.get_positions()[:initial_n_bacteria],
            initial_positions
        ))

        # The number of bacteria should be greater or equal
        self.assertGreaterEqual(len(self.simulation.bacteria), initial_n_bacteria)

    def test_run(self):
        """Test running the simulation for multiple steps."""
        initial_positions = self.simulation.get_positions()
        initial_n_bacteria = len(self.simulation.bacteria)

        self.simulation.run(n_steps=10)

        self.assertFalse(np.array_equal(
            self.simulation.get_positions()[:initial_n_bacteria],
            initial_positions
        ))
        self.assertGreaterEqual(len(self.simulation.bacteria), initial_n_bacteria)

@unittest.skipUnless(is_gpu_available(), "GPU not available or CuPy not installed")
class TestSimulationGPU(TestSimulationCPU):
    device = 'gpu'

if __name__ == '__main__':
    unittest.main()
