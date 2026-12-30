import numpy as np


def greedy_escape(
    prey_position,
    predator_positions,
    action_vectors,
    step_size,
    low,
    high
):

    # Calculate possible next positions
    candidate_positions = (
        prey_position + step_size * action_vectors
    )

    # Enforce arena boundaries
    candidate_positions = np.clip(
        candidate_positions, low, high
    )

    scores = []

    # Evaluate each candidate position
    for position in candidate_positions:

        distances = np.linalg.norm(
            predator_positions - position,
            axis=1
        )

        # Distance to nearest predator
        min_distance = np.min(distances)

        scores.append(min_distance)

    # Select action maximizing minimum distance
    best_action = np.argmax(scores)

    return int(best_action)