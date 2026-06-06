import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


def lorenz(t, X):
    x, y, z = X
    dx = 10 * (y - x)
    dy = x * (28 - z) - y
    dz = x * y - 8 / 3 * z
    return [dx, dy, dz]


t_span = (0, 50)
t_eval = np.linspace(10, 50, 50000)

X0 = [0.1, 0.1, 0.1]

sol = solve_ivp(lorenz, t_span, X0, max_step = 0.05, dense_output=True)
x,y,z= sol.sol(t_eval)


fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.plot(x, y, z)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")
fig.tight_layout()
fig.savefig("plots_problem1/b.pdf")
