import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from numpy.linalg import eigvals


def system(t, u):
    x, y = u
    x_dot = 1 / 10 * x -y**3 - x*y**2 -x**2*y-y-x**3
    y_dot = x + 1 / 10 * y +x*y**2 + x**3 -y**3 -x**2*y
    return [x_dot, y_dot]





def problemB():
    time_span = (0, 100)
    time_range = np.linspace(0, 10, 10000)
    starting_values = [[0.1, 0.0], [1 / np.sqrt(10), 0], [2, 0]]
    fig, ax = plt.subplots()

    for start_val in starting_values:
        sol = solve_ivp(system, time_span, start_val, max_step=0.05, dense_output=True)
        x, y = sol.sol(time_range)
        ax.plot(x, y, label=f"{start_val}")
        ax.scatter(x[0], y[0], color="black")

    ax.scatter(0, 0, label="unstable fixed point")
    ax.legend()
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig("plots_problem2/b.pdf")

def jacobian(t):
    print(t)
    sol = solve_ivp(
        system, (0,t*2), [1 / np.sqrt(10), 0], max_step=0.05, dense_output=True
    )
    x, y = sol.sol(t)
    j11 = 1/10 - y**2 - 2*x*y - 3*x**2
    j12 = -3*y**2 - 2*x*y - x**2 - 1
    j21 = 1 + y**2 + 3*x**2 - 2*x*y
    j22 = 1/10 + 2*x*y - 3*y**2 - x**2
    j = np.array([[j11, j12], [j21, j22]])
    return j

def m_system(t, u):
    m11, m12, m21, m22 = u
    m = np.array([[m11, m12], [m21, m22]])
    m_prick = jacobian(t) @ m
    m_flat = m_prick.flatten()
    return m_flat

def problemD():
    T = 2*np.pi/(1+1/10)

    time_span = (0,2*T)
    time_range = np.linspace(0, T, 10000)
    starting_value_x = [1 / np.sqrt(10), 0]
    starting_value_m = [1, 0, 0, 1]
    fig, ax = plt.subplots()

    sol_x = solve_ivp(
        system, time_span, starting_value_x, max_step=0.05, dense_output=True
    )
    sol_m = solve_ivp(
        m_system, time_span, starting_value_m, max_step=0.05, dense_output=True
    )

    x, y = sol_x.sol(time_range)
    m11, m12, m21, m22 = sol_m.sol(time_range)

    ax.plot(time_range, x, label="x")
    ax.plot(time_range, y, label="y")
    ax.plot(time_range, m11, label="m11")
    ax.plot(time_range, m12, label="m12")
    ax.plot(time_range, m21, label="m21")
    ax.plot(time_range, m22, label="m22")

    ax.legend()
    ax.set_xlabel("time")
    ax.set_ylabel("value")
    fig.tight_layout()
    fig.savefig("plots_problem2/d.pdf")

    m11, m12, m21, m22 = sol_m.sol(T)

    print(f"[[{m11:.5f}, {m12:.5f}], [{m21:.5f}, {m22:.5f}]]")
    m = np.array([[m11,m12], [m21,m22]])

    eig_vals= eigvals(m)
    print(eig_vals)
    stability_coeff = 1/T * np.log(eig_vals)

    print(np.round(stability_coeff, 4))

def main():
    problemB()
    problemD()


if __name__ == "__main__":
   main()
