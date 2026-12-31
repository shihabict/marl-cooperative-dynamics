# Cooperative MARL: Predator–Prey

A research project investigating emergent cooperation, individual agent contributions, and collective robustness in multi-agent systems.

## Research questions

- Does cooperation emerge under a shared team reward without predefined roles?
- How can individual agent contributions and role specialization be quantified?
- How does an impaired agent affect collective performance, and can teammates compensate?

## 1. Environment design

### Baseline settings

| Parameter | Value |
|---|---|
| Environment | Continuous 2D arena, discrete time |
| Arena bounds | x, y ∈ [-1, 1] |
| Predators / prey | 3 / 1 |
| Obstacles | 0 |
| Episode limit | 100 steps |
| Predator / prey step size | 0.10 / 0.12 |
| Capture radius | 0.10 |
| Actions | Stay (0), up (1), down (2), left (3), right (4) |
| Reward | +1 to every predator on capture; 0 otherwise |
| Communication | None |

### Game rules

- Initialize distinct random positions, with no predator inside or on the prey's capture region.
- Predators observe their own position, relative teammate positions in a consistent order, and relative prey position (8 features with three predators).
- All agents choose actions from the current state and move simultaneously; no inertia, acceleration, or predator–predator collision response.
- Clip positions to arena bounds without a boundary penalty.
- Capture occurs if any predator is within the capture radius after movement. End the episode on capture or timeout; capture on the final step takes priority.
- Predators will learn policies without assigned roles; the prey uses a fixed, non-learning policy. Until MARL training, predators also use non-learning baselines.

**Design rationale:** Continuous positions support spatial coordination, while discrete actions and simple dynamics make the first implementation manageable. A slightly faster prey makes direct pursuit potentially harder. A sparse shared reward allows cooperation to emerge without prescribing it; it does not guarantee cooperation. Obstacles are deferred to later experiments.

## 2. Implementation and validation

- Predators interact with the shared environment and observe own position, relative teammate positions, and relative prey position.
- Prey randomly moves in the environment

<p align="center">
  <img src="assets/environment-interaction.webp" alt="Predator policies exchange actions and observations with the environment; random prey policy and state transition are internal" width="700">
</p>

*Initial environment interaction: fixed random prey; predator policies supply actions and receive observations and rewards.*


## 3. Experiment log



### EXP — Greedy pursuit vs. random prey

- **Setup:** Each predator independently selects the action that minimizes distance to the prey's current position; the prey remains random.

<p align="center">
  <img src="assets/greedy-pursuit.webp" alt="Greedy pursuit evaluates movement candidates and selects the one nearest the prey" width="620">
</p>

### EXP — Greedy pursuit vs. greedy escape

- **Setup:** Predators use greedy pursuit. The prey selects the action maximizing the minimum distance to all predators' current positions.
- **Purpose:** Make the prey actively avoid predators without introducing another learning agent.
- **Observation:** The prey moves away from predators but was observed stopping at a corner and subsequently being captured.
- **Interpretation:** Boundary clipping and a one-step distance objective can make staying at the corner locally optimal. This is a limitation of the heuristic, not confirmed evidence of cooperation.

<p align="center">
  <img src="assets/greedy-escape.webp" alt="Greedy escape evaluates candidate positions and maximizes distance to the nearest predator" width="620">
</p>

### Change in Game rule
- Instead of one predator minimum two predators have to be in the capture radius of prey to be considered as **capture**.

<p align="center">
  <img src="assets/multiPredatorsCapture.png" alt="Greedy escape evaluates candidate positions and maximizes distance to the nearest predator" width="620">
</p>