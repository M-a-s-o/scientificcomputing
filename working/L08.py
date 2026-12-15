import cProfile
import pstats
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from L01 import get_triangle
from L04 import hilbert
from numba import jit


def exercise_02() -> None:
    print("Exercise 02: run this file with pytest")


def reference_count(
    cx: float, cy: float, nmax: int, max_abs: float, ship: bool
) -> int:
    z, c, k = 0j, complex(cx, cy), 0
    for _ in range(nmax):
        if ship:
            z = complex(abs(z.real), abs(z.imag))
        z = z * z + c
        if abs(z) > max_abs:
            break
        k += 1
    return k


def test_get_counts_known_points() -> None:
    for ship in (False, True):
        counts = get_counts(np.array([0.0, 10.0]), np.array([0.0]), 50, 2, ship)
        assert counts.shape == (2, 1)
        assert counts[0, 0] == 50  # c = 0 never escapes
        assert counts[1, 0] == 0  # c = 10 escapes


def test_get_counts_reference() -> None:
    x = np.linspace(-2, 1, 15)
    y = np.linspace(-1.5, 1.5, 11)
    for ship, max_abs in ((False, 2), (True, 4)):
        counts = get_counts(x, y, 30, max_abs, ship)
        for i, cx in enumerate(x):
            for j, cy in enumerate(y):
                assert counts[i, j] == reference_count(
                    cx, cy, 30, max_abs, ship
                )


def test_hilbert() -> None:
    expected = np.array(
        [[1, 1 / 2, 1 / 3], [1 / 2, 1 / 3, 1 / 4], [1 / 3, 1 / 4, 1 / 5]]
    )
    assert np.allclose(hilbert(3), expected)
    assert np.array_equal(hilbert(6), hilbert(6).T)


def test_get_triangle() -> None:
    assert get_triangle(1) == [[1]]
    assert get_triangle(5) == [
        [1],
        [1, 1],
        [1, 2, 1],
        [1, 3, 3, 1],
        [1, 4, 6, 4, 1],
    ]


def test_get_triangle_errors() -> None:
    for bad, error in ((0, ValueError), (-3, ValueError), (2.5, TypeError)):
        try:
            get_triangle(bad)  # pyright: ignore
        except error:
            continue
        raise AssertionError(
            f"get_triangle({bad!r}) should raise {error.__name__}"
        )


@jit
def get_counts(
    x: np.ndarray, y: np.ndarray, Nmax: int, max_abs: float, ship: bool
) -> np.ndarray:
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
    # fractal = "burning ship"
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
    exercise_02()
    exercise_04()
