from src.simulation.simulation import Simulation
import numpy as np
import argparse

def main():
    """
    Main function to run the simulation.
    """
    parser = argparse.ArgumentParser(description="Run a bacteria simulation.")
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'gpu'],
                        help='Device to run the simulation on (cpu or gpu)')
    args = parser.parse_args()

    # Simulation parameters
    N_BACTERIA_INITIAL = 10
    SPEED = 0.1
    OMEGA = 0.05  # Proliferation rate
    N_STEPS = 100

    # Initialize and run the simulation
    sim = Simulation(n_bacteria=N_BACTERIA_INITIAL, speed=SPEED, omega=OMEGA, device=args.device)

    print(f"Running on {args.device}")
    print(f"Initial number of bacteria: {len(sim.bacteria)}")
    initial_positions = sim.get_positions()
    print(f"Initial positions:\n{initial_positions}")

    sim.run(n_steps=N_STEPS)

    print(f"\nSimulation finished after {N_STEPS} steps.")
    print(f"Final number of bacteria: {len(sim.bacteria)}")
    final_positions = sim.get_positions()
    print(f"Final positions:\n{final_positions}")

if __name__ == "__main__":
    np.random.seed(42) # for reproducibility
    main()
