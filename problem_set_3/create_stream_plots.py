import numpy as np
import matplotlib.pyplot as plt

def plot_streamplot(file_name,dx_func, dy_func, stable_point = None, Index = False):
    fig, ax = plt.subplots()
    if stable_point:
        x_vals = np.linspace(-2+stable_point[0], stable_point[0]+2, 1000)
        y_vals = np.linspace(-2+stable_point[1], stable_point[1]+2, 1000)
    else:
        x_vals = np.linspace(-5, 5, 1000)
        y_vals = np.linspace(-5, 5, 1000)
    X, Y = np.meshgrid(x_vals, y_vals)

    if stable_point and Index:
        index = poincare_index(dx_func,dy_func,stable_point[0],stable_point[1])
        ax.scatter(stable_point[0],stable_point[1], label= f"index = {index:.0f}", color = "black")
        ax.legend()
    
    ax.streamplot(X, Y, dx_func(X,Y), dy_func(X,Y), density=1)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(file_name)

def poincare_index(x_dot, y_dot, x0, y0, r=0.1, n=200):
    theta = np.linspace(0, 2*np.pi, n)
    xs = x0 + r * np.cos(theta)
    ys = y0 + r * np.sin(theta)

    u = np.array([x_dot(x, y) for x, y in zip(xs, ys)])
    v = np.array([y_dot(x, y) for x, y in zip(xs, ys)])

    angles = np.arctan2(v, u)
    dtheta = np.unwrap(np.diff(angles))
    
    return np.sum(dtheta) / (2*np.pi)

def x1(X,Y):
    dx = Y-X
    return dx

def y1(X,Y):
    dy= X**2
    return dy

def x2(X,Y):
    dx = X
    return dx

def y2(X,Y):
    dy= Y
    return dy

def x3(X,Y):
    dx = Y**3
    return dx

def y3(X,Y):
    dy= X
    return dy

def x4(X,Y, n = 2):
    dx = (X**2 + Y*2)**(np.abs(n)/2)*np.cos(n*np.arctan(Y/X))
    return dx

def y4(X,Y, n = 2):
    dy = (X**2 + Y*2)**(np.abs(n)/2)*np.sin(n*np.arctan(Y/X))
    return dy
    
def main():
    plot_streamplot("plots_problem1/system1.pdf", x1,y1, [0,0], True)
    plot_streamplot("plots_problem1/system2.pdf", x2,y2, [0,0], True)
    plot_streamplot("plots_problem1/system3.pdf", x3,y3, [0,0], True)
    plot_streamplot("plots_problem1/system4.pdf", x4,y4)

if __name__ == "__main__":
    main()


