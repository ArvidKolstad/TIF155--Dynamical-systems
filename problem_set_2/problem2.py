import numpy as np
import matplotlib.pyplot as plt


def x(starting_point: float, t: np.ndarray, sigma: float) -> np.ndarray:
    return (
        starting_point
        * np.exp(t * sigma)
        / 5
        * (5 * np.cos(np.sqrt(5) * t) + 4 * np.sqrt(5) * np.sin(np.sqrt(5) * t))
    )


def y(starting_point: float, t: np.ndarray, sigma: float) -> np.ndarray:
    return (
        starting_point
        * np.exp(t * sigma)/5
        * (5*np.cos(np.sqrt(5) * t) - 3 * np.sqrt(5)*np.sin(np.sqrt(5) * t) / np.sqrt(5))
    )


def main():

    sigmas = [-1 / 10, 0, 1 / 10]

    t = np.linspace(0, 10, 1000)

    inital_positions = [
        [1, -1],
        [1, 1],
        [1, 0],
        [0, 1],
        [-1, 1],
        [-1, 0],
        [0, -1],
        [0, 0],
        [-1, -1],
    ]
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))

    for idx, sigma in enumerate(sigmas):
        for pos in inital_positions:
            x_traj = x(pos[0], t, sigma)
            y_traj = y(pos[1], t, sigma)
            ax[idx].plot(x_traj, y_traj)
            ax[idx].scatter(*pos, label=f"starting pos: {pos}")
        ax[idx].set_title(f"sigma = {sigma}")
        ax[idx].legend()
        ax[idx].set_xlim(-4, 4)
        ax[idx].set_ylim(-4, 4)
    fig.tight_layout()
    fig.savefig("plot_problem2.pdf")


if __name__ == "__main__":
    main()
