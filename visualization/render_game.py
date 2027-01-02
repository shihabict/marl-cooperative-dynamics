import matplotlib.pyplot as plt
from matplotlib.patches import Circle


import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def render(env, ax, pause=0.1):

    ax.clear()

    # Arena settings
    ax.set_xlim(env.x_min, env.x_max)
    ax.set_ylim(env.y_min, env.y_max)
    ax.set_aspect("equal")

    # 1. Render all predators
    for i, position in enumerate(env.predator_positions):

        x, y = position

        ax.scatter(
            x, y,
            color="red",
            s=100,
            label="Predator" if i == 0 else None
        )

        ax.text(x, y + 0.05, f"P{i + 1}", ha="center")

    # 2. Render active prey
    first_active_prey = True

    for i, position in enumerate(env.prey_positions):

        if not env.prey_active[i]:
            continue

        x, y = position

        ax.scatter(
            x, y,
            color="green",
            s=100,
            label="Prey" if first_active_prey else None
        )

        first_active_prey = False

        ax.text(x, y + 0.05, f"E{i + 1}", ha="center")

        capture_circle = Circle(
            (x, y),
            env.capture_radius,
            color="green",
            fill=False,
            linestyle="--"
        )

        ax.add_patch(capture_circle)

    # 3. Display episode information
    remaining_prey = int(env.prey_active.sum())
    captured_prey = env.num_prey - remaining_prey

    ax.set_title(
        f"Step: {env.current_step} | "
        f"Captured: {captured_prey}/{env.num_prey}"
    )

    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2)

    plt.pause(pause)