import csv
import numpy as np

def load_episode_results(file_path):

    with open(file_path, "r", newline="") as file:

        reader = csv.DictReader(file)
        results = list(reader)

    return results

def compute_metrics(results):

    total_episodes = len(results)

    if total_episodes == 0:
        raise ValueError("No episode results found.")

    # Extract successful episodes
    successful_episodes = [
        result for result in results
        if result["captured"] == "True"
    ]

    num_successful = len(successful_episodes)
    num_failed = total_episodes - num_successful

    # Success and timeout rates
    success_rate = (
        num_successful / total_episodes
    ) * 100

    timeout_rate = (
        num_failed / total_episodes
    ) * 100

    # Extract successful capture times
    capture_times = [
        int(result["total_steps"])
        for result in successful_episodes
    ]

    # Calculate capture time statistics
    if num_successful > 0:

        mean_capture_time = float(np.mean(capture_times))
        std_capture_time = float(np.std(capture_times))

    else:

        mean_capture_time = None
        std_capture_time = None

    return {
        "total_episodes": total_episodes,
        "successful_episodes": num_successful,
        "failed_episodes": num_failed,
        "success_rate": success_rate,
        "timeout_rate": timeout_rate,
        "mean_capture_time": mean_capture_time,
        "std_capture_time": std_capture_time
    }
    

if __name__ == "__main__":

    file_path = (
        "results/baseline/"
        "exp04e_n3_k2_random_episode_results.csv"
    )

    results = load_episode_results(file_path)

    metrics = compute_metrics(results)

    print("\nExperiment Summary")
    print("-" * 40)

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")