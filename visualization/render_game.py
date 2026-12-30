import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def render(env, ax, pause=0.1):

    # Clear previous frame
    ax.clear()

    # Set arena boundaries
    ax.set_xlim(env.x_min, env.x_max)
    ax.set_ylim(env.y_min, env.y_max)

    # Maintain equal scaling
    ax.set_aspect("equal")

    # Plot predators
    ax.scatter(
        env.predator_positions[:, 0],
        env.predator_positions[:, 1],
        color="red",
        s=100,
        label="Predators",
        zorder=3
    )

    # Add predator identifiers
    for i, position in enumerate(env.predator_positions):

        ax.annotate(
            f"P{i + 1}",
            position,
            xytext=(7, 7),
            textcoords="offset points"
        )

    # Plot prey
    ax.scatter(
        env.prey_position[0],
        env.prey_position[1],
        color="green",
        s=100,
        label="Prey",
        zorder=3
    )

    # Draw capture region
    capture_circle = Circle(
        env.prey_position,
        radius=env.capture_radius,
        edgecolor="green",
        facecolor="none",
        linestyle="--",
        label="Capture radius"
    )

    ax.add_patch(capture_circle)

    # Configure plot
    ax.set_title(
        f"Predator-Prey | Step: "
        f"{env.current_step}/{env.max_steps}"
    )

    ax.set_xlabel("X Position")
    ax.set_ylabel("Y Position")

    ax.grid(alpha=0.2)
    ax.legend(loc="upper right")

    # Update visualization
    plt.pause(pause)