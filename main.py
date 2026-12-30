import numpy as np
import matplotlib.pyplot as plt


from environments import PredatorPreyEnv
from visualization import render


if __name__ == "__main__":

    env = PredatorPreyEnv(
        config_path="configs/environment.yaml"
    )

    observations = env.reset(seed=87)

    rng = np.random.default_rng(87)

    done = False
    episode_rewards = np.zeros(env.num_predators)

    # Initialize visualization
    plt.ion()
    fig, ax = plt.subplots(figsize=(7, 7))

    # Render initial positions
    render(env, ax)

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

        # Render updated environment
        render(env, ax, pause=0.1)

    print("\nEpisode completed!")
    print("Total steps:", info["current_step"])
    print("Captured:", info["captured"])
    print("Episode rewards:", episode_rewards)

    # Keep final frame visible
    plt.ioff()
    plt.show()