## Project Overview

This project investigates emergent cooperation, individual agent contributions, and collective robustness in a multi-agent predator–prey environment.

## Environment Settings

| Parameter | Value |
|---|---|
| Environment | Continuous 2D world |
| Arena bounds | [-1, 1] × [-1, 1] |
| Predators | 3 (learning) |
| Prey | 1 (non-learning) |
| Obstacles | 0 |
| Maximum episode length | 100 steps |
| Predator step size | 0.10 |
| Prey step size | 0.12 |
| Capture radius | 0.10 |
| Action space | Discrete |

## Game Rules

- Agents start at random, distinct positions outside any initial capture condition.
- Each agent can move up, down, left, right, or stay stationary.
- All agents move simultaneously within the arena boundaries.
- Predators observe their own position and the relative positions of other agents.
- Predators learn independently without predefined roles or explicit communication.
- The prey initially follows a fixed random policy.
- Capture occurs when any predator comes within the capture radius of the prey after a movement update.
- All predators receive +1 upon capture and 0 otherwise.
- An episode ends upon successful capture or reaching the maximum number of steps.

## Research Questions

- How does cooperation emerge among agents?
- Do agents develop specialized cooperative roles?
- How can individual agent contributions be quantified?
- How does individual agent failure affect collective performance?
- Can remaining agents compensate for an impaired agent?