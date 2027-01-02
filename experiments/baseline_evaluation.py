import numpy as np
import csv
import json
from pathlib import Path
import random

from environments import PredatorPreyEnv
from agents import greedy_pursuit


# def run_episode(env, seed=None):

#     observations = env.reset(seed=seed)

#     done = False

#     while not done:

#         predator_actions = []

#         for observation in observations:

#             action = greedy_pursuit(
#                 observation=observation,
#                 action_vectors=env.action_vectors,
#                 step_size=env.predator_step_size,
#                 low=[env.x_min, env.y_min],
#                 high=[env.x_max, env.y_max]
#             )

#             predator_actions.append(action)

#         observations, rewards, done, info = env.step(
#             predator_actions
#         )

#     return {
#         "seed": seed,
#         "captured": info["captured"],
#         "total_steps": info["current_step"],
#         "capturing_predators": info["capturing_predators"]
#     }
    
    

def run_episode(env, seed=None):

    observations = env.reset(seed=seed)

    done = False

    episode_rewards = np.zeros(env.num_predators)

    capture_events = []

    capture_participation = np.zeros(
        env.num_predators, dtype=int
    )

    while not done:

        predator_actions = []

        # 1. Select predator actions
        for observation in observations:

            action = greedy_pursuit(
                observation=observation,
                action_vectors=env.action_vectors,
                step_size=env.predator_step_size,
                low=[env.x_min, env.y_min],
                high=[env.x_max, env.y_max],
                num_prey=env.num_prey
            )

            predator_actions.append(action)

        # 2. Execute environment step
        observations, rewards, done, info = env.step(
            predator_actions
        )

        episode_rewards += rewards

        # 3. Record every new capture event
        for prey_id, predator_ids in info["newly_captured_prey"].items():

            capture_events.append({
                "step": info["current_step"],
                "prey_id": prey_id,
                "predator_ids": predator_ids
            })

            # 4. Record individual participation
            for predator_id in predator_ids:
                capture_participation[predator_id] += 1

    # 5. Calculate first capture time
    first_capture_time = (
        capture_events[0]["step"]
        if capture_events else None
    )

    # 6. Return episode results
    return {
        "seed": seed,
        "captured": info["captured"],
        "timeout": info["timeout"],
        "total_steps": info["current_step"],
        "num_captured_prey": info["num_captured_prey"],
        "num_remaining_prey": info["num_remaining_prey"],
        "first_capture_time": first_capture_time,
        "completion_time": (
            info["current_step"]
            if info["captured"] else None
        ),
        "episode_rewards": episode_rewards.tolist(),
        "capture_participation": capture_participation.tolist(),
        "capture_events": capture_events
    }

def evaluate(env, num_episodes=100, base_seed=1000):

    results = []

    for episode in range(num_episodes):

        seed = base_seed + episode

        result = run_episode(env, seed=seed)

        result["episode"] = episode + 1

        results.append(result)

    return results

def save_episode_results(results, env, experiment_id, output_path):

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "experiment_id",
        "episode",
        "seed",
        "num_predators",
        "num_prey",
        "min_predators_for_capture",
        "predator_policy",
        "prey_policy",
        "max_steps",
        "capture_radius",
        "captured",
        "timeout",
        "total_steps",
        "num_captured_prey",
        "num_remaining_prey",
        "first_capture_time",
        "completion_time",
        "episode_rewards",
        "capture_participation"
    ]

    with open(output_path, "x", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for result in results:

            writer.writerow({
                "experiment_id": experiment_id,
                "episode": result["episode"],
                "seed": result["seed"],
                "num_predators": env.num_predators,
                "num_prey": env.num_prey,
                "min_predators_for_capture": (
                    env.min_predators_for_capture
                ),
                "predator_policy": "greedy_pursuit",
                "prey_policy": env.prey_policy,
                "max_steps": env.max_steps,
                "capture_radius": env.capture_radius,
                "captured": result["captured"],
                "timeout": result["timeout"],
                "total_steps": result["total_steps"],
                "num_captured_prey": result["num_captured_prey"],
                "num_remaining_prey": result["num_remaining_prey"],
                "first_capture_time": result["first_capture_time"],
                "completion_time": result["completion_time"],
                "episode_rewards": json.dumps(
                    result["episode_rewards"]
                ),
                "capture_participation": json.dumps(
                    result["capture_participation"]
                )
            })

    print(f"Episode results saved to: {output_path}")


def save_capture_events(results, experiment_id, output_path):

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "experiment_id",
        "episode",
        "seed",
        "step",
        "prey_id",
        "predator_ids",
        "num_participating_predators"
    ]

    with open(output_path, "x", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for result in results:

            for event in result["capture_events"]:

                writer.writerow({
                    "experiment_id": experiment_id,
                    "episode": result["episode"],
                    "seed": result["seed"],
                    "step": event["step"],
                    "prey_id": event["prey_id"],
                    "predator_ids": json.dumps(
                        event["predator_ids"]
                    ),
                    "num_participating_predators": len(
                        event["predator_ids"]
                    )
                })

    print(f"Capture events saved to: {output_path}")

if __name__ == "__main__":

    env = PredatorPreyEnv(
        config_path="configs/environment.yaml"
    )

    experiment_id = "exp05a"

    results = evaluate(
        env,
        num_episodes=100,
        base_seed=1000
    )

    # Generate experiment-specific filename
    file_prefix = (
        f"{experiment_id}"
        f"_n{env.num_predators}"
        f"_m{env.num_prey}"
        f"_k{env.min_predators_for_capture}"
        f"_{env.prey_policy}"
    )

    output_dir = Path("results/baseline")

    # Save episode-level results
    save_episode_results(
        results,
        env,
        experiment_id,
        output_dir / f"{file_prefix}_episode_results.csv"
    )

    # Save capture-level results
    save_capture_events(
        results,
        experiment_id,
        output_dir / f"{file_prefix}_capture_events.csv"
    )