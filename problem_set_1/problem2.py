import numpy as np
import matplotlib.pyplot as plt
from problem1 import Bifurcations
import sympy as sp


def main():
    r = sp.symbols("r")
    h = sp.symbols("h")
    x = sp.symbols("x")
    x_dot = h + x * (r - x)
    x_star = sp.solve(sp.Eq(x_dot, 0), x)

    f_rr = sp.diff(x_star[-1], r, r)
    f_rh = sp.diff(x_star[-1], r, h)
    f_hh = sp.diff(x_star[-1], h, h)
    H = sp.Matrix([[f_rr, f_rh],
                   [f_rh, f_hh]])

    # Riktning (symboliska variabler)
    u_r, u_h = sp.symbols('u_r u_h')
    u = sp.Matrix([u_r, u_h])

    # Andra riktningsderivatan
    D2 = (u.T * H * u)
    print(D2)

    # Lös D2 = 0 för riktningen
    lösning_u_h= sp.solve(D2[0], u_h)

    lösningar_u_h = [ sol.subs(h,-r**2/4) for sol in lösning_u_h]
    print(lösningar_u_h[0].subs(u_r,r))


    x_star_func_m = sp.lambdify((r, h), x_star[0], "numpy")
    x_star_func_p = sp.lambdify((r, h), x_star[1], "numpy")

    fig, ax = plt.subplots()
    r_plot = np.linspace(-10, 10, 400)
    h_plot = -(r_plot**2) / 4  # bifurcation curve

    ax.plot(r_plot, h_plot, "k", label="h = -r^2 / 4")  # curve

    # Shade regions
    ax.fill_between(
        r_plot, h_plot, 2, alpha=0.3, label="Two imaginary fixed points(h < -r²/4)"
    )
    ax.fill_between(
        r_plot, -10, h_plot, alpha=0.3, label="Two fixed points (h >- r²/4)"
    )
    ax.scatter(0, 0, label="1 fixed point (saddle point)")

    ax.set_xlabel("r")
    ax.set_ylabel("h")
    ax.legend()
    ax.set_ylim(-10, 2)
    ax.set_xlim(-5, 5)
    ax.text(-3,-5, "if x*_+ unstable")
    ax.text(-3,-6, "if x*_- stable")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig("h_over_r.pdf")

    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    r_2 = np.linspace(-100, 100, 1000)
    h_2 = np.linspace(-100, 100, 1000)
    R, H = np.meshgrid(r_2, h_2)

    x_star_plot_m = x_star_func_m(R, H)
    x_star_plot_p = x_star_func_p(R, H)

    ax.plot_surface(
        R,
        H,
        x_star_plot_m,
        edgecolor="royalblue",
        lw=0.5,
        rstride=25,
        cstride=25,
        alpha=0.3,
    )
    ax.plot_surface(
        R,
        H,
        x_star_plot_p,
        edgecolor="royalblue",
        lw=0.5,
        rstride=25,
        cstride=25,
        alpha=0.3,
    )
    ax.set_xlabel("r")
    ax.set_ylabel("h")
    ax.set_zlabel("x*")
    fig.tight_layout()
    fig.savefig("3d_plots.pdf")

    fig, ax =plt.subplots(2,1)

    h= 0
    r = 0
    r_new_plot = np.linspace(-10,10,100)
    h_new_plot = np.linspace(-10,10,100)
    ax[0].scatter(r_new_plot,x_star_func_m(r_new_plot,h))
    ax[0].scatter(r_new_plot,x_star_func_p(r_new_plot,h))
    ax[0].set_xlabel("r")
    ax[1].scatter(h_new_plot,x_star_func_m(r,h_new_plot))
    ax[1].scatter(h_new_plot,x_star_func_p(r,h_new_plot))
    ax[1].set_xlabel("h")
    fig.tight_layout()
    fig.savefig("2dplotsproblem2.pdf")
    


if __name__ == "__main__":

    main()
