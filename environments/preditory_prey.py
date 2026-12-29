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
        
        self.observation_config = self.config["observation"]
        
        
        # Movement parameters
        self.predator_step_size = self.config["predator"]["step_size"]
        self.prey_step_size = self.config["prey"]["step_size"]

        # Action space
        self.num_actions = self.config["action"]["num_actions"]

        # Action-to-direction mapping
        self.action_vectors = np.array([
            [ 0,  0],  # Stay
            [ 0,  1],  # Up
            [ 0, -1],  # Down
            [-1,  0],  # Left
            [ 1,  0]   # Right
        ])

        if self.num_actions != len(self.action_vectors):
            raise ValueError("Action configuration does not match action mapping.")
            
    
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
                return self._get_observations()

        raise RuntimeError("Could not generate valid initial positions.")
    
    
    def _get_observations(self):

        observations = []

        for i in range(self.num_predators):

            own_position = self.predator_positions[i]
            observation = []

            # Own absolute position
            if self.observation_config["include_own_position"]:
                observation.extend(own_position)

            # Relative positions of other predators
            if self.observation_config["include_relative_predator_positions"]:

                for j in range(self.num_predators):

                    if i != j:
                        relative_position = (
                            self.predator_positions[j] - own_position
                        )

                        observation.extend(relative_position)

            # Relative position of prey
            if self.observation_config["include_relative_prey_positions"]:

                relative_prey_position = (
                    self.prey_position - own_position
                )

                observation.extend(relative_prey_position)

            observations.append(observation)

        return np.array(observations, dtype=np.float32)

    
    
    def _apply_actions(self, predator_actions, prey_action):

        predator_actions = np.asarray(predator_actions)

        # Validate predator actions
        if predator_actions.shape != (self.num_predators,):
            raise ValueError("Each predator must provide one action.")

        if not np.issubdtype(predator_actions.dtype, np.integer):
            raise ValueError("Predator actions must be integers.")

        if np.any(predator_actions < 0) or np.any(
            predator_actions >= self.num_actions
        ):
            raise ValueError("Invalid predator action.")

        # Validate prey action
        if not isinstance(prey_action, (int, np.integer)):
            raise ValueError("Prey action must be an integer.")

        if not 0 <= prey_action < self.num_actions:
            raise ValueError("Invalid prey action.")

        # Calculate movements
        predator_movements = (
            self.action_vectors[predator_actions]
            * self.predator_step_size
        )

        prey_movement = (
            self.action_vectors[prey_action]
            * self.prey_step_size
        )

        # Calculate updated positions
        new_predator_positions = (
            self.predator_positions + predator_movements
        )

        new_prey_position = (
            self.prey_position + prey_movement
        )

        # Enforce arena boundaries
        low = [self.x_min, self.y_min]
        high = [self.x_max, self.y_max]

        self.predator_positions = np.clip(
            new_predator_positions, low, high
        )

        self.prey_position = np.clip(
            new_prey_position, low, high
        )
    
# from environments.predator_prey import PredatorPreyEnv


if __name__ == "__main__":

    env = PredatorPreyEnv(
        config_path="configs/environment.yaml"
    )

    env.reset(seed=42)

    # Set known positions for testing
    env.predator_positions = np.array([
        [0.20, 0.30],
        [0.50, 0.95],
        [-0.40, -0.50]
    ])

    env.prey_position = np.array([0.60, 0.70])

    # Select actions
    predator_actions = [4, 1, 3]
    prey_action = 2

    env._apply_actions(predator_actions, prey_action)

    print("Updated predator positions:")
    print(env.predator_positions)

    print("\nUpdated prey position:")
    print(env.prey_position)