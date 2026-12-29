import numpy as np
import yaml

class PredatorPreyEnv:

    def __init__(self, config_path):

        # Load environment configuration
        with open(config_path, "r") as file:
            self.config = yaml.safe_load(file)

        # Environment parameters
        self.num_predators = self.config["environment"]["num_predators"]
        self.num_prey = self.config["environment"]["num_prey"]
        self.num_obstacles = self.config["environment"]["num_obstacles"]
        self.max_steps = self.config["environment"]["max_steps"]

        # Episode information
        self.current_step = 0
        
        
        # Arena boundaries
        self.x_min = self.config["arena"]["x_min"]
        self.x_max = self.config["arena"]["x_max"]
        self.y_min = self.config["arena"]["y_min"]
        self.y_max = self.config["arena"]["y_max"]

        # Capture condition
        self.capture_radius = self.config["termination"]["capture_radius"]

        # Agent positions
        self.predator_positions = None
        self.prey_position = None

        # Random number generator
        self.rng = np.random.default_rng()
    
    
    def reset(self, seed=None):

        # Reset random generator if a seed is provided
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # Reset episode counter
        self.current_step = 0

        # Arena boundaries
        low = [self.x_min, self.y_min]
        high = [self.x_max, self.y_max]

        # Generate valid initial positions
        for _ in range(1000):

            self.predator_positions = self.rng.uniform(
                low=low,
                high=high,
                size=(self.num_predators, 2)
            )

            self.prey_position = self.rng.uniform(
                low=low,
                high=high,
                size=(2,)
            )

            # Calculate predator-prey distances
            distances = np.linalg.norm(
                self.predator_positions - self.prey_position,
                axis=1
            )

            # Ensure predators occupy distinct positions
            distinct = (
                len(np.unique(self.predator_positions, axis=0))
                == self.num_predators
            )

            # Accept valid initial positions
            if distinct and np.all(distances > self.capture_radius):
                return

        raise RuntimeError("Could not generate valid initial positions.")
        

# from environments.predator_prey import PredatorPreyEnv


if __name__ == "__main__":

    env = PredatorPreyEnv(
        config_path="configs/environment.yaml"
    )

    env.reset()

    print("Predator positions:")
    print(env.predator_positions)

    print("\nPrey position:")
    print(env.prey_position)

    print("\nCurrent step:", env.current_step)