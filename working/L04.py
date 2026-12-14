from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate
import scipy.linalg


def exercise_01() -> None:
    def gauss(x: np.ndarray) -> np.ndarray:
        return np.exp(-x * x)

    integral = scipy.integrate.quad(gauss, -5, 5)
    integral = cast(tuple[float, float], integral)  # make type checker happy
    print("Quadrature:", integral[0], "+/-", integral[1])

    true = 1.7724538509027909507649211099378135487891563769
    print("True value = 1.7724538509027909507649211099378135487891563769")

    Ns = np.pow(2, np.arange(3, 10))
    last_error = None
    errs: list[float] = []
    for N in Ns:
        x = np.linspace(-5, 5, N)
        f = np.exp(-x * x)

        integral = scipy.integrate.simpson(f, x)
        integral = cast(float, integral)  # make type checker happy
        err = true - integral
        errs.append(err)

        print(f"N = {N:4}, integral =", integral, end="")
        if last_error is not None:
            print(f", improvement = {last_error / err:8.1f}")
        else:
            print()
        last_error = err

    plt.plot(Ns, errs, "o-")
    plt.xscale("log")
    plt.xlabel("Number of function evaluations")
    plt.yscale("log")
    plt.ylabel("Absolute error")
    plt.show()

    # Monte Carlo integration
    # Terrible in low dimensions, only way in high dimensions
    rng = np.random.default_rng(123)
    # Samples over [0, 5] since function is even
    N_samples = 100_000
    samples = rng.random(N_samples) * 5
    samples = gauss(samples)
    mean = np.mean(samples, keepdims=True)
    sem = np.std(samples, ddof=1, mean=mean) / np.sqrt(N_samples)
    # 10 = 5 * 2  # 5 is interval size, 2 is for even parity
    mean = mean.squeeze() * 10
    sem *= 10
    print("MC integration:", mean, "+/-", sem)
    print("z-score       :", (mean - true) / sem)


# This function is defined at the module level so that it can be imported in
# exercise 2 of lecture 8
def hilbert(n: int) -> np.ndarray:
    row = np.arange(1, n + 1, dtype=np.float64)[:, np.newaxis]
    col = np.arange(1, n + 1, dtype=np.float64)

    hil = row + col - 1

    hil = np.reciprocal(hil)
    return hil


def exercise_06() -> None:
    diffs: list[np.float64] = []
    dims = range(2, 14)
    rng = np.random.default_rng(123)
    for dim in dims:
        hil = hilbert(dim)
        # print("Condition number:", np.linalg.cond(hil))
        x = rng.random(dim)
        b = hil @ x
        x_scipy = scipy.linalg.solve(hil, b)
        diff = np.max(np.abs(x - x_scipy))
        # print("Maximum absolute difference:", diff)
        diffs.append(diff)
    plt.plot(dims, diffs, "o-")
    plt.xlabel("Matrix size")
    plt.ylabel("Maximum absolute difference")
    plt.yscale("log")
    plt.show()


if __name__ == "__main__":
    exercise_01()
    exercise_06()
