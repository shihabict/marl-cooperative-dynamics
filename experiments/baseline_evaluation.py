import numpy as np
import csv
import json
from pathlib import Path
import random

from environments import PredatorPreyEnv
from agents import greedy_pursuit


def run_episode(env, seed=None):

    observations = env.reset(seed=seed)

    done = False

    while not done:

        predator_actions = []

        for observation in observations:

            action = greedy_pursuit(
                observation=observation,
                action_vectors=env.action_vectors,
                step_size=env.predator_step_size,
                low=[env.x_min, env.y_min],
                high=[env.x_max, env.y_max]
            )

            predator_actions.append(action)

        observations, rewards, done, info = env.step(
            predator_actions
        )

    return {
        "seed": seed,
        "captured": info["captured"],
        "total_steps": info["current_step"],
        "capturing_predators": info["capturing_predators"]
    }
    

def evaluate(env, num_episodes=100, base_seed=1000):

    results = []

    for episode in range(num_episodes):

        seed = base_seed + episode
        
        seed = random.randint(0, base_seed)

        result = run_episode(env, seed=seed)

        results.append(result)

    return results

def save_episode_results(
    results,
    env,
    experiment_id,
    output_path
):

    output_path = Path(output_path)

    # Create output directory
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Define CSV columns
    fieldnames = [
        "experiment_id",
        "episode",
        "seed",
        "num_predators",
        "min_predators_for_capture",
        "predator_policy",
        "prey_policy",
        "captured",
        "total_steps",
        "capturing_predators"
    ]

    # Create CSV file
    with open(output_path, "x", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        # Save each episode
        for episode, result in enumerate(results, start=1):

            writer.writerow({
                "experiment_id": experiment_id,
                "episode": episode,
                "seed": result["seed"],
                "num_predators": env.num_predators,
                "min_predators_for_capture":
                    env.min_predators_for_capture,
                "predator_policy": "greedy_pursuit",
                "prey_policy": env.prey_policy,
                "captured": result["captured"],
                "total_steps": result["total_steps"],
                "capturing_predators": json.dumps(
                    result["capturing_predators"]
                )
            })

    print(f"Results saved to: {output_path}")

if __name__ == "__main__":

    env = PredatorPreyEnv(
        config_path="configs/environment.yaml"
    )

    results = evaluate(
        env=env,
        num_episodes=100,
        base_seed=1000
    )
    
    filename = (
        f"exp04e"
        f"_n{env.num_predators}"
        f"_k{env.min_predators_for_capture}"
        f"_{env.prey_policy}"
        f"_episode_results.csv"
    )

    # Save experimental data
    save_episode_results(
        results=results,
        env=env,
        experiment_id="EXP-04E",
        output_path=f"results/baseline/{filename}"
    )

    print("Total episodes:", len(results))