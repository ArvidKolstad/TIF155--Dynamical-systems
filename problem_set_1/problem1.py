import numpy as np
import matplotlib.pyplot as plt
from sympy import symbols, nsolve, exp, diff,solve, simplify


class Bifurcations:
    def __init__(
        self,
        function,
        stable_var,
        varying_var,
        number_of_varying_variabels: int,
        ranges: np.ndarray,
        precision: int,
    ):

        self.function = function
        self.stable_var = stable_var
        self.varying_var = varying_var
        self.number_of_variable_variables = number_of_varying_variabels
        self.precision = precision
        self.range_limits = ranges

        if self.number_of_variable_variables == 1:
            self.ranges = np.linspace(ranges[0], ranges[1], precision)

        else:
            self.ranges = np.array(
                [
                    np.linspace(ranges[idx], precision)
                    for idx in range(self.number_of_variable_variables)
                ]
            )

    def get_zeros_over_range(
        self,
        range_index: int,
        steady_points: np.ndarray,
        guesses: list[float],
        dfdx,
    ) -> tuple:

        if self.number_of_variable_variables == 1:
            variable = self.varying_var
            var_range = self.ranges
            func = self.function
        else:
            variable = self.varying_var[range_index]
            mask = np.ones(self.number_of_variable_variables, dtype=bool)
            mask[range_index] = False
            needed_points = steady_points[mask]
            needed_variables = self.varying_var[mask]
            point_dict = {
                needed_variables[idx]: needed_points[idx]
                for idx, __ in enumerate(needed_points)
            }
            func = self.function.subs(point_dict)

            var_range = self.ranges[range_index, :]

        solutions = []
        stability = []
        for idx, value in enumerate(var_range):
            sol_at_r = []
            print(idx)
            evaluated_func = func.subs(variable, value)
            evaluated_dfdx = dfdx.subs(variable, value)
            for guess in guesses:
                try:
                    sol = nsolve(evaluated_func, self.stable_var, guess)
                    sol_float = float(sol)
                    if (sol_float not in sol_at_r) and (
                        min(guesses) <= sol_float <= max(guesses)
                    ):
                        stability_for_point = self.get_stability_for_point(
                            sol_float, evaluated_dfdx
                        )
                        stability.append(stability_for_point)
                        sol_at_r.append(sol_float)

                except ValueError:
                    continue

            solutions.append(sol_at_r)

        return var_range, solutions, stability

    def get_stability_for_point(self, x, dfdx):
        slope= dfdx.subs(self.stable_var, x)
        if np.sign(float(slope)) == -1:
            stability = 1
        else:
            stability = -1

        return stability


    def get_bifurcation(self, range_index, steady_points, guesses, dfdx):
        var_range, solutions, stability = self.get_zeros_over_range(
            range_index, steady_points, guesses, dfdx
        )
        varying_points = [
            [var_range[idx]] * len(solutions[idx]) for idx, __ in enumerate(var_range)
        ]
        varying_points = np.hstack(varying_points)
        solution_array = np.hstack(solutions)
        stability_array = np.hstack(stability)

        return (varying_points, solution_array, stability_array)



def classify_points(varying_points, solutions_array, stability_array):
    points = np.vstack((varying_points, solutions_array, stability_array))
    points = points[:, points[1, :].argsort()]
    stable_mask = points[2, :] == 1
    unstable_mask = points[2, :] == -1

    stable_points = points[:, stable_mask]
    unstable_points = points[:, unstable_mask]

    return stable_points, unstable_points


def main():
    x = symbols("x")
    r = symbols("r")
    number_of_varying_variables = 1
    function = 1 / 5 + 7 / 10 * (1 / (1 + exp(80 * (1 - x)))) - r * x**4
    dfdx = diff(function,x)
    r_function = solve(function,r)[0]

    ranges_for_r = np.array([0, 1])
    precision = 1000
    guesses_for_x = np.linspace(0.6, 2, 100)

    bifurcation = Bifurcations(
        function, x, r, number_of_varying_variables, ranges_for_r, precision
    )
    stable_points, unstable_points= classify_points(
        *bifurcation.get_bifurcation(0, 0, guesses_for_x, dfdx)
    )
    tipping_points_x = [0.9486,1.03372]
    tipping_points_r = [r_function.subs(x,solutions) for solutions in tipping_points_x]
    print(tipping_points_x)
    print(tipping_points_r)
    lower_points = stable_points[:,stable_points[1,:] <=1.0]
    higer_points = stable_points[:,stable_points[1,:] >=1.0]
    plt.plot(lower_points[0, :], lower_points[1, :], label="stable points", color="black")
    plt.plot(higer_points[0, :], higer_points[1, :], color = "black")
    plt.plot(unstable_points[0, :], unstable_points[1, :], label="unstable points", linestyle = "dashed", color="black")
    plt.scatter(tipping_points_r, tipping_points_x, label="saddel point bifurcation", color="red")
    plt.xlabel("r")
    plt.ylabel("x*")
    plt.legend()
    plt.tight_layout()
    plt.savefig("bifurcation_dia_class.pdf")


if __name__ == "__main__":
    main()
