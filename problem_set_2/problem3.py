import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


alphas = [0, 2, 4]
x_fixed_points = [0, np.pi]
y_fixed_points = [0, 0]
fig, ax = plt.subplots(2, 3, figsize=(15, 9))


def system(tau, u):
    x, y = u
    dx_dtau = y
    dy_dtau = -np.sin(x) - alpha * y
    return [dx_dtau, dy_dtau]


ax = ax.flatten()
tau_span = (0, 100)
tau = np.linspace(0, 100, 1000)
starting_values = [
    [np.pi, 0],
    [np.pi, 1],
    [np.pi, -1],
    [np.pi + 1, 0],
    [np.pi - 1, 0],
    [np.pi + 1, 1],
    [np.pi - 1, 1],
    [np.pi + 1, -1],
    [np.pi - 1, -1],
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
    [-1, 0],
    [1, -1],
    [0, -1],
    [-1, -1],
    [-1, 1],
]

for fixed_point in range(2):
    for idx, alpha in enumerate(alphas):
        for i in starting_values:
            sol = solve_ivp(system, tau_span, i, max_step=0.1, dense_output=True)
            x, y = sol.sol(tau)
            ax[idx + 3 * fixed_point].plot(x, y)
            ax[idx + 3 * fixed_point].scatter(x[0], y[0])
            ax[idx + 3 * fixed_point].set_title(f"alpha= {alpha}")
            if fixed_point == 0:
                ax[idx + 3 * fixed_point].set_xlim(-2, 2)
                ax[idx + 3 * fixed_point].set_ylim(-2, 2)
            else:
                ax[idx + 3 * fixed_point].set_xlim(-2 + np.pi, np.pi + 2)
                ax[idx + 3 * fixed_point].set_ylim(-2, 2)

        ax[idx + 3 * fixed_point].scatter(100, 100, label= "starting point", c="black")
        ax[idx + 3 * fixed_point].legend()

fig.savefig("plot_3.pdf")


fig, ax = plt.subplots()
ax.axis("tight")
ax.axis("off")
ax.set_title("fixed point = (0,0)")
labels = [r"$\alpha$", r"$\lambda_1$", r"$\lambda_2$", "stability"]
alpha = [f"0", r"$0< \alpha < 2$", "2", r"$\alpha >2 $"]
lambda_1 = [r"$-i$", r"Re($\lambda_1$) < 0, Im($\lambda_1$) < 0", r"-1", "<0 and real"]
lambda_2 = [r"$i$", r"Re($\lambda_2$) < 0, Im($\lambda_2$) > 0", r"-1", "<0 and real"]
stability = ["center point of loop", "stable spiral", "stable", "stable"]
table = np.array([alpha, lambda_1, lambda_2, stability]).T
ax.table(cellText=table, colLabels=labels, loc="center")
fig.savefig("table_problem3_1.pdf")

fig, ax = plt.subplots()
ax.axis("tight")
ax.axis("off")
ax.set_title(f"fixed point = ({np.pi:.3f},0)")
labels = [r"$\alpha$", r"$\lambda_1$", r"$\lambda_2$", "stability"]
alpha = [f"0", r"$0< \alpha "]
lambda_1 = [r"$-i$", r"Re($\lambda_1$) < 0, Im($\lambda_1$) =0"]
lambda_2 = [r"$i$", r"Re($\lambda_2$) > 0, Im($\lambda_2$)  =0"]
stability = ["saddle node", "saddle node"]
table = np.array([alpha, lambda_1, lambda_2, stability]).T
ax.table(cellText=table, colLabels=labels, loc="center")
fig.savefig("table_problem3_2.pdf")
