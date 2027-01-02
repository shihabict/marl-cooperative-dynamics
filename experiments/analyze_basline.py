import csv
import numpy as np
import json


def load_episode_results(file_path):

    with open(file_path, "r", newline="") as file:

        reader = csv.DictReader(file)
        results = list(reader)

    return results

def compute_metrics(results):

    total_episodes = len(results)

    if total_episodes == 0:
        raise ValueError("No episode results found.")

    # 1. Episode success and failure
    successful_episodes = sum(
        row["captured"] == "True"
        for row in results
    )

    failed_episodes = total_episodes - successful_episodes

    timeout_episodes = sum(
        row["timeout"] == "True"
        for row in results
    )

    # 2. Prey capture statistics
    total_prey = sum(
        int(row["num_prey"])
        for row in results
    )

    captured_prey = sum(
        int(row["num_captured_prey"])
        for row in results
    )

    # 3. First capture times
    first_capture_times = [
        int(row["first_capture_time"])
        for row in results
        if row["first_capture_time"] != ""
    ]

    # 4. Completion times
    completion_times = [
        int(row["completion_time"])
        for row in results
        if row["completion_time"] != ""
    ]

    # 5. Episode lengths
    episode_lengths = [
        int(row["total_steps"])
        for row in results
    ]

    # 6. Shared episode returns
    episode_returns = [
        np.mean(json.loads(row["episode_rewards"]))
        for row in results
    ]

    # 7. Compute summary metrics
    metrics = {
        "total_episodes": total_episodes,
        "successful_episodes": successful_episodes,
        "failed_episodes": failed_episodes,

        "success_rate": (
            successful_episodes / total_episodes * 100
        ),

        "timeout_rate": (
            timeout_episodes / total_episodes * 100
        ),

        "total_prey": total_prey,
        "captured_prey": captured_prey,

        "prey_capture_rate": (
            captured_prey / total_prey * 100
        ),

        "mean_captured_prey": (
            captured_prey / total_episodes
        ),

        "mean_first_capture_time": (
            np.mean(first_capture_times)
            if first_capture_times else None
        ),

        "std_first_capture_time": (
            np.std(first_capture_times)
            if first_capture_times else None
        ),

        "mean_completion_time": (
            np.mean(completion_times)
            if completion_times else None
        ),

        "std_completion_time": (
            np.std(completion_times)
            if completion_times else None
        ),

        "mean_episode_length": np.mean(episode_lengths),

        "mean_shared_return": np.mean(episode_returns),

        "std_shared_return": np.std(episode_returns)
    }

    return metrics
    

if __name__ == "__main__":

    file_path = (
        "results/baseline/"
        "exp05a_n3_m3_k2_random_episode_results.csv"
    )

    results = load_episode_results(file_path)

    metrics = compute_metrics(results)

    print("\nExperiment Summary")
    print("-" * 40)

    for key, value in metrics.items():

        if value is None:
            print(f"{key}: N/A")

        elif isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.2f}")

        else:
            print(f"{key}: {value}")