import numpy as np


def greedy_pursuit(
    observation,
    action_vectors,
    step_size,
    low,
    high
):

    # Extract own position
    own_position = observation[:2]

    # Extract relative prey position
    relative_prey_position = observation[-2:]

    # Reconstruct prey position
    prey_position = own_position + relative_prey_position

    # Calculate all possible next positions
    candidate_positions = (
        own_position + step_size * action_vectors
    )

    # Enforce arena boundaries
    candidate_positions = np.clip(
        candidate_positions, low, high
    )

    # Calculate distance for each possible action
    distances = np.linalg.norm(
        candidate_positions - prey_position,
        axis=1
    )

    # Select the action with minimum distance
    best_action = np.argmin(distances)

    return int(best_action)