import numpy as np


import numpy as np


def greedy_pursuit(
    observation,
    action_vectors,
    step_size,
    low,
    high,
    num_prey
    ):
    

    # 1. Extract own absolute position
    own_position = observation[:2]

    # 2. Extract information about all prey
    prey_information = observation[-3 * num_prey:].reshape(
        num_prey, 3
    )

    # 3. Identify active prey
    active_mask = prey_information[:, 2] == 1.0

    # Stay if no active prey remain
    if not np.any(active_mask):
        return 0

    # 4. Extract relative positions of active prey
    relative_positions = prey_information[active_mask, :2]

    # 5. Calculate distances to active prey
    distances = np.linalg.norm(
        relative_positions,
        axis=1
    )

    # 6. Select the nearest active prey
    nearest_index = np.argmin(distances)

    target_position = (
        own_position + relative_positions[nearest_index]
    )

    # 7. Calculate possible next positions
    candidate_positions = (
        own_position + action_vectors * step_size
    )

    candidate_positions = np.clip(
        candidate_positions,
        low,
        high
    )

    # 8. Calculate distances from candidate positions
    candidate_distances = np.linalg.norm(
        candidate_positions - target_position,
        axis=1
    )

    # 9. Select the best action
    return int(np.argmin(candidate_distances))