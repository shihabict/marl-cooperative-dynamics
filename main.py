import numpy as np
import matplotlib.pyplot as plt

from environments import PredatorPreyEnv
from visualization import render
from agents import greedy_pursuit


if __name__ == "__main__":

    env = PredatorPreyEnv(
        config_path="configs/environment.yaml"
    )

    # Simulation settings
    num_episodes = 2
    
    rng = np.random.default_rng()

    # Initialize visualization only once
    plt.ion()
    fig, ax = plt.subplots(figsize=(7, 7))

    # Episode loop
    for episode in range(num_episodes):

        print(f"\nEpisode {episode + 1}/{num_episodes}")

        # Initialize a new episode
        observations = env.reset(
            seed=42 if episode == 0 else None
        )

        done = False
        episode_rewards = np.zeros(env.num_predators)

        # Render initial positions
        render(env, ax, pause=0.3)

        # Time-step loop
        while not done:

            # predator_actions = []

            # for observation in observations:

            #     action = greedy_pursuit(
            #         observation=observation,
            #         action_vectors=env.action_vectors,
            #         step_size=env.predator_step_size,
            #         low=[env.x_min, env.y_min],
            #         high=[env.x_max, env.y_max]
            #     )

            #     predator_actions.append(action)
            
            predator_actions = rng.integers(
                0,
                env.num_actions,
                size=env.num_predators
            )

            # Execute environment step
            observations, rewards, done, info = env.step(
                predator_actions
            )

            episode_rewards += rewards

            # Visualize environment
            render(env, ax, pause=0.1)

        # Print episode results
        print("Episode completed!")
        print("Total steps:", info["current_step"])
        print("Captured:", info["captured"])
        print("Episode rewards:", episode_rewards)

    # Keep final frame visible after all episodes
    plt.ioff()
    plt.show()