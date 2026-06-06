from mimetypes import init
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import fsolve
from scipy.integrate import solve_ivp

# -----------------------
# Parametrar
# -----------------------
a = 4 / 9
b = 5 / 9
epsilon = 1
c_hopf = 68 / 405
c_vals = np.linspace(0, 1, 200)


# -----------------------
# Fixpunkt och egenvärden
# -----------------------
def fixed_point(c):
    def equations(vars):
        x, y = vars
        eq1 = x - x**3 / 3 - y + c
        eq2 = x + a - b * y
        return [eq1, eq2]

    x0 = np.array([0.0, 0.0])
    xstar, ystar = fsolve(equations, x0)
    return xstar, ystar


def eigenvalues(xstar, ystar):
    J = np.array([[1 - xstar**2, -1], [epsilon, -epsilon * b]])
    return np.linalg.eigvals(J)


# Lista för egenvärden
Re1, Re2 = [], []
Im1, Im2 = [], []

for c in c_vals:
    xstar, ystar = fixed_point(c)
    lam = eigenvalues(xstar, ystar)
    Re1.append(lam[0].real)
    Re2.append(lam[1].real)
    Im1.append(abs(lam[0].imag))
    Im2.append(abs(lam[1].imag))

# -----------------------
# Plot 1: Egenvärden vs c
# -----------------------
plt.figure(figsize=(8, 5))
plt.plot(c_vals, Re1, label="Re[λ1]")
plt.plot(c_vals, Re2, label="Re[λ2]")
plt.plot(c_vals, Im1, label="|Im[λ1]|")
plt.plot(c_vals, Im2, label="|Im[λ2]|")
plt.axvline(x=c_hopf, color="red", linestyle="--", label="Hopf bifurcation")
plt.xlabel("c")
plt.ylabel("λ")
plt.title("Egenvärden vs c med Hopf-bifurkation markerad")
plt.legend()
plt.grid(True)
plt.savefig("plot2b.pdf")

# -----------------------
# Plot 2: Fasplan för två värden av I
# -----------------------
# Dynamiskt system

a = 1
b = 1
epsilon = 1 / 100


def fhn(t, z, I):
    x, y = z
    dxdt = (x - x**3 / 3 - y + I) / epsilon
    dydt = x + a - b * y
    return [dxdt, dydt]
def x_nullclince(x,I):
    y =  (x - x**3 / 3 + I)
    return y
def y_nullclince(x):
    y = (x + a )/b
    return y


# x_range = np.arange(-0.5, 0.5, 0.2)
# y_range = np.arange(-0.5, 0.5, 0.2)

x_plot = np.arange(-2, 2, 0.01)
y_plot = np.arange(-2, 2, 0.01)
X, Y = np.meshgrid(x_plot, y_plot)
# init_conditions = [[x0, y0] for x0 in x_range for y0 in y_range]

init_conditions = [
    [-np.sqrt(99) / 10, 1 - np.sqrt(99) / 10 - 0.01],
    [-np.sqrt(99) / 10, 1 - np.sqrt(99) / 10 -0.1],
]

t_span = (0, 100)
t_eval = np.linspace(t_span[0], t_span[1], 10000)
ic  = 1-(99*np.sqrt(11)/1000)

I =ic -0.05

figt,axt = plt.subplots()

fig, ax= plt.subplots()

label= ["lower perturbation", "higher perturbation"]

y_nullx = x_nullclince(x_plot,I)
y_nully = y_nullclince(x_plot)
for i,ic in enumerate(init_conditions):
    sol = solve_ivp(fhn, t_span, ic, t_eval=t_eval, args=(I,))
    ax.plot(sol.y[0], sol.y[1], linewidth=4, label=label[i])
    axt.plot(t_eval,sol.y[0], label=label[i])
U, V = fhn(t_eval, [X, Y], I)
ax.streamplot(X, Y, U, V)

ax.scatter(
    [init_conditions[0][0], init_conditions[1][0]],
    [init_conditions[0][1], init_conditions[1][1]],
color ="red" )
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.grid(True)
ax.plot(x_plot,y_nullx, label =" x nullcline")
ax.plot(x_plot,y_nully, label = "y nullcline")

ax.legend()
axt.legend()
ax.set_xlim(-2,2)
ax.set_ylim(-2,2)

fig.tight_layout()
fig.savefig("plot2d.pdf")
axt.set_xlim(-1,8)
axt.set_xlabel("time")
axt.set_ylabel("activation")
figt.savefig("plot2dt.pdf")




