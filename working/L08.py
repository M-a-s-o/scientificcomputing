import cProfile
import pstats
import time

import matplotlib.pyplot as plt
import numpy as np
from numba import jit


@jit
def get_counts(x, y, Nmax, max_abs, ship):
    counts = np.zeros((len(x), len(y)), dtype=np.int64)
    for i in range(len(x)):
        for j in range(len(y)):
            zr = zi = 0.0
            for _ in range(Nmax):
                if ship:
                    zr, zi = abs(zr), abs(zi)
                zr, zi = zr * zr - zi * zi + x[i], 2 * zr * zi + y[j]
                if zr * zr + zi * zi > max_abs * max_abs:
                    break
                counts[i, j] += 1
    return counts


def L03_exercise_07() -> None:
    print("Exercise 7:")
    fractal = "mandelbrot"
    fractal = "burning ship"
    Nmax = 128
    Nx = 1280
    Ny = 720

    if "mandelbrot" in fractal.lower():
        ship = False
        max_abs = 2
        xmin, xmax = -2, 1
        ymin, ymax = -1.5, 1.5
    elif "burning ship" in fractal.lower():
        ship = True
        max_abs = 4
        # Full ship
        xmin, xmax = -2.6, 1.9
        ymin, ymax = -2.3, 1.9
        # Ship on lower left
        xmin, xmax = -1.815, -1.7
        ymin, ymax = -0.085, 0.012
    else:
        raise UserWarning("Choose either Mandelbrot or Burning Ship fractals")

    x = np.linspace(xmin, xmax, Nx)
    y = np.linspace(ymin, ymax, Ny)

    counts = get_counts(x, y, Nmax, max_abs, ship)

    counts[counts == 0] = 1
    vals = np.log(Nmax / counts)
    _, ax = plt.subplots()
    ax.imshow(
        vals.T,
        extent=(xmin, xmax, ymin, ymax),
        aspect="equal",
        origin="lower",
        cmap="magma",
    )
    if "burning ship" in fractal.lower():
        ax.invert_yaxis()
    plt.show()


def exercise_04() -> None:
    print("Exercise 4:")
    import L03
    import matplotlib

    matplotlib.use("Agg")  # No window, so plt.show does not block

    ### Slow
    L03.exercise_07()  # Warm-up

    start = time.perf_counter()
    L03.exercise_07()
    print(f"Wall time: {time.perf_counter() - start:.3f} s")

    with cProfile.Profile() as pr:
        L03.exercise_07()
    # Print top 5
    pstats.Stats(pr).sort_stats("tottime").print_stats(5)
    # Bottleneck: masked complex-array loop.
    # Real arithmetic per pixel avoids both the complex type and
    # the temporary arrays.

    ### Fast
    L03_exercise_07()  # Warm-up, compile with Numba

    start = time.perf_counter()
    L03_exercise_07()
    print(f"Wall time: {time.perf_counter() - start:.3f} s")

    with cProfile.Profile() as pr:
        L03_exercise_07()
    # Print top 5
    pstats.Stats(pr).sort_stats("tottime").print_stats(5)


if __name__ == "__main__":
    exercise_04()
