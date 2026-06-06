import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

def system(t, XY, sigma):
    x, y = XY
    dx = (sigma + 3)*x + 4*y
    dy = -(9/4)*x + (sigma - 3)*y
    return [dx, dy]

initial_conditions = [
    [1,1], [-1,1], [1,-1], [-1,-1],
    [2,0], [0,2], [-2,0], [0,-2]
]

sigmas = [-1, 0, 1]

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, sigma in enumerate(sigmas):
    ax = axes[i]
    
    # Skapa vektorfält
    x_vals = np.linspace(-10, 10, 1000)
    y_vals = np.linspace(-10, 10, 1000)
    X, Y = np.meshgrid(x_vals, y_vals)
    U = (sigma + 3)*X + 4*Y
    V = -(9/4)*X + (sigma - 3)*Y
    
    ax.streamplot(X, Y, U, V, density=1.0)
    
    
    A = np.array([[sigma+3, 4], [-9/4, sigma-3]])
    eigenvalues = np.linalg.eigvals(A)
    print(eigenvalues)
    
    if np.all(eigenvalues < 0):
        classification = "Stable node"
    elif np.all(eigenvalues > 0):
        classification = "Unstable node"
    elif np.real(eigenvalues[0]) * np.real(eigenvalues[1]) < 0:

        classification = "Degenerate node"
    else:
        classification = "Spiral (focus)"
    
    ax.set_title(f"σ = {sigma}\n{classification}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(-10, 10)
    ax.set_ylim(-10, 10)
    ax.grid(True)

plt.tight_layout()
plt.savefig("trajectory_plots.png", dpi=300)
plt.show()

