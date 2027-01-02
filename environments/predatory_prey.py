import numpy as np
import yaml
from agents.prey import greedy_escape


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
        
        self.min_predators_for_capture = self.config["termination"][
            "min_predators_for_capture"
        ]

        if not 1 <= self.min_predators_for_capture <= self.num_predators:
            raise ValueError("Invalid minimum predator capture requirement.")

        # Agent positions
        self.predator_positions = None
        self.prey_positions = None
        self.prey_active = None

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
            
        # Reward parameters
        self.reward_type = self.config["reward"]["type"]

        self.capture_reward = self.config["reward"]["capture_reward"]
        self.step_reward = self.config["reward"]["step_reward"]
        self.timeout_reward = self.config["reward"]["timeout_reward"]
        
        # Prey policy
        self.prey_policy = self.config["prey"]["policy"]

        # Episode status
        self.done = False

        # Termination configuration
        self.terminate_on_capture = self.config["termination"][
            "terminate_on_capture"
        ]
    
    def reset(self, seed=None):

        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.current_step = 0
        self.done = False

        low = [self.x_min, self.y_min]
        high = [self.x_max, self.y_max]

        # Mark all prey as active
        self.prey_active = np.ones(self.num_prey, dtype=bool)

        for _ in range(1000):

            # Initialize predator positions
            self.predator_positions = self.rng.uniform(
                low=low,
                high=high,
                size=(self.num_predators, 2)
            )

            # Initialize prey positions
            self.prey_positions = self.rng.uniform(
                low=low,
                high=high,
                size=(self.num_prey, 2)
            )

            # Calculate all predator-prey distances
            distances = np.linalg.norm(
                self.predator_positions[:, None, :]
                - self.prey_positions[None, :, :],
                axis=2
            )

            # Ensure all agents have distinct positions
            all_positions = np.vstack([
                self.predator_positions,
                self.prey_positions
            ])

            distinct = (
                len(np.unique(all_positions, axis=0))
                == self.num_predators + self.num_prey
            )

            if distinct and np.all(distances > self.capture_radius):
                return self._get_observations()

        raise RuntimeError("Failed to initialize valid agent positions.")
    
    def _get_observations(self):

        observations = []

        for i in range(self.num_predators):

            observation = []
            own_position = self.predator_positions[i]

            # 1. Own absolute position
            if self.observation_config["include_own_position"]:
                observation.extend(own_position)

            # 2. Relative positions of other predators
            if self.observation_config["include_relative_predator_positions"]:

                for j in range(self.num_predators):

                    if i != j:
                        relative_position = (
                            self.predator_positions[j] - own_position
                        )

                        observation.extend(relative_position)

            # 3. Relative positions and activity status of prey
            if self.observation_config["include_relative_prey_positions"]:

                for j in range(self.num_prey):

                    if self.prey_active[j]:

                        relative_position = (
                            self.prey_positions[j] - own_position
                        )

                        observation.extend(relative_position)
                        observation.append(1.0)

                    else:
                        observation.extend([0.0, 0.0])
                        observation.append(0.0)

            observations.append(observation)

        return np.array(observations, dtype=np.float32)
    
    
    def _apply_actions(self, predator_actions, prey_actions):

        predator_actions = np.asarray(predator_actions)
        prey_actions = np.asarray(prey_actions)

        # 1. Validate action dimensions
        if predator_actions.shape != (self.num_predators,):
            raise ValueError("Invalid predator action shape.")

        if prey_actions.shape != (self.num_prey,):
            raise ValueError("Invalid prey action shape.")

        # 2. Validate action data types
        if not np.issubdtype(predator_actions.dtype, np.integer):
            raise ValueError("Predator actions must be integers.")

        if not np.issubdtype(prey_actions.dtype, np.integer):
            raise ValueError("Prey actions must be integers.")

        # 3. Validate action ranges
        if np.any((predator_actions < 0) |
                (predator_actions >= self.num_actions)):
            raise ValueError("Invalid predator action.")

        if np.any((prey_actions < 0) |
                (prey_actions >= self.num_actions)):
            raise ValueError("Invalid prey action.")

        # 4. Calculate movements
        predator_movements = (
            self.action_vectors[predator_actions]
            * self.predator_step_size
        )

        prey_movements = (
            self.action_vectors[prey_actions]
            * self.prey_step_size
        )

        # 5. Prevent inactive prey from moving
        prey_movements[~self.prey_active] = 0.0

        # 6. Update positions
        self.predator_positions += predator_movements
        self.prey_positions += prey_movements

        # 7. Enforce arena boundaries
        low = [self.x_min, self.y_min]
        high = [self.x_max, self.y_max]

        self.predator_positions = np.clip(
            self.predator_positions, low, high
        )

        self.prey_positions = np.clip(
            self.prey_positions, low, high
        )
        
    def _check_capture(self):

        captured_prey = {}

        for i in range(self.num_prey):

            # 1. Skip previously captured prey
            if not self.prey_active[i]:
                continue

            # 2. Calculate distances from all predators
            distances = np.linalg.norm(
                self.predator_positions - self.prey_positions[i],
                axis=1
            )

            # 3. Identify predators inside the capture radius
            capture_mask = distances <= self.capture_radius

            # 4. Count predators inside the radius
            num_capturing_predators = np.sum(capture_mask)

            # 5. Check the cooperative capture condition
            if num_capturing_predators >= self.min_predators_for_capture:

                capturing_predators = np.where(capture_mask)[0].tolist()

                captured_prey[i] = capturing_predators

                # Mark the prey as inactive
                self.prey_active[i] = False

        return captured_prey
    
    
    def _compute_rewards(self, captured_prey, timeout):

        num_captured = len(captured_prey)

        # Calculate shared team reward
        if num_captured > 0:
            team_reward = num_captured * self.capture_reward

        elif timeout:
            team_reward = self.timeout_reward

        else:
            team_reward = self.step_reward

        # Assign the same reward to every predator
        rewards = np.full(
            shape=self.num_predators,
            fill_value=team_reward,
            dtype=np.float32
        )

        return rewards
    
    
    
    def step(self, predator_actions):

        # 1. Validate environment status
        if self.predator_positions is None:
            raise RuntimeError("Call reset() before step().")

        if self.done:
            raise RuntimeError("Episode completed. Call reset().")

        # 2. Generate prey actions
        prey_actions = np.zeros(self.num_prey, dtype=int)

        for i in range(self.num_prey):

            if not self.prey_active[i]:
                continue

            if self.prey_policy == "random":

                prey_actions[i] = self.rng.integers(
                    0, self.num_actions
                )

            elif self.prey_policy == "greedy_escape":

                prey_actions[i] = greedy_escape(
                    prey_position=self.prey_positions[i],
                    predator_positions=self.predator_positions,
                    action_vectors=self.action_vectors,
                    step_size=self.prey_step_size,
                    low=[self.x_min, self.y_min],
                    high=[self.x_max, self.y_max]
                )

            else:
                raise ValueError(
                    f"Unknown prey policy: {self.prey_policy}"
                )

        # 3. Update agent positions
        self._apply_actions(predator_actions, prey_actions)

        # 4. Increment time step
        self.current_step += 1

        # 5. Check newly captured prey
        captured_prey = self._check_capture()

        # 6. Check termination conditions
        all_prey_captured = not np.any(self.prey_active)

        timeout = (
            self.current_step >= self.max_steps
            and not all_prey_captured
        )

        self.done = all_prey_captured or timeout

        # 7. Compute shared rewards
        rewards = self._compute_rewards(captured_prey, timeout)

        # 8. Generate updated observations
        observations = self._get_observations()

        # 9. Collect additional information
        info = {
            "current_step": self.current_step,
            "captured": all_prey_captured,
            "newly_captured_prey": captured_prey,
            "num_newly_captured": len(captured_prey),
            "num_captured_prey": int(np.sum(~self.prey_active)),
            "num_remaining_prey": int(np.sum(self.prey_active)),
            "timeout": timeout,
            "prey_actions": prey_actions.copy()
        }

        return observations, rewards, self.done, info
# from environments.predator_prey import PredatorPreyEnv


if __name__ == "__main__":

    env = PredatorPreyEnv(
    config_path="configs/environment.yaml"
    )

    env.reset(seed=42)

    rng = np.random.default_rng(42)

    done = False
    episode_rewards = np.zeros(env.num_predators)

    while not done:

        predator_actions = rng.integers(
            0,
            env.num_actions,
            size=env.num_predators
        )

        observations, rewards, done, info = env.step(
            predator_actions
        )

        episode_rewards += rewards

        if info["num_newly_captured"] > 0:
            print("Step:", info["current_step"])
            print("Capture event:", info["newly_captured_prey"])
            print("Remaining prey:", info["num_remaining_prey"])

    print("\nEpisode completed!")
    print("Final information:", info)
    print("Episode rewards:", episode_rewards)