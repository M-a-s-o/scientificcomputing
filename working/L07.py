import statistics
import timeit
from functools import partial

import matplotlib.pyplot as plt
import numba as nb
import numpy as np


def fmt_time(seconds):
    if seconds >= 1:
        return f"{seconds:.3g} s"
    for unit, scale in (("ms", 1e-3), ("µs", 1e-6), ("ns", 1e-9)):
        if seconds >= scale:
            return f"{seconds / scale:.3g} {unit}"
    return f"{seconds / 1e-12:.3g} ps"


def pytimeit(func, repeat=5):
    timer = timeit.Timer(func)
    number, _ = timer.autorange()
    raw = timer.repeat(repeat=repeat, number=number)
    per_loop = [t / number for t in raw]

    mean = statistics.mean(per_loop)
    std = statistics.stdev(per_loop) if repeat > 1 else 0.0
    print(
        f"{fmt_time(mean)} ± {fmt_time(std)} per loop "
        f"(mean ± std. dev. of {repeat} runs, {number:,} loops each)"
    )


def exercise_01() -> None:
    print("Exercise 01:")
    rng = np.random.default_rng(123)

    def simulate_chain(
        rng: np.random.Generator,
        transition_matrix: np.ndarray,
        state: np.int64,
        num_samples: int,
    ):
        distribution = np.zeros(3, dtype=np.int64)
        cumulative_mat = np.cumsum(transition_matrix, axis=0)
        for _ in range(num_samples):
            r = rng.random()
            if r <= cumulative_mat[0, state]:
                state = np.int64(0)
            elif cumulative_mat[0, state] < r <= cumulative_mat[1, state]:
                state = np.int64(1)
            else:  # cumulative_mat[1, state] < r <= cumulative_mat[2, state]:
                state = np.int64(2)
            distribution[state] += 1
        return distribution / distribution.sum()

    # Opposite convention to typical Markov chain textbooks
    # In this case sum along column is normalized to 1
    # Order: Bull, Bear, Stagnation
    transition_matrix = np.array(
        [
            [0.9, 0.15, 0.25],
            [0.075, 0.8, 0.25],
            [0.025, 0.05, 0.5],
        ],
        dtype=np.float64,
    )

    state = rng.integers(0, 3)

    pi = simulate_chain(rng, transition_matrix, state, 10_000)
    print("Stationary distribution (simulation)     :", pi)
    print("Timing pure python                       : ", end="")
    time_simulate_chain = partial(
        simulate_chain, rng, transition_matrix, state, 10_000
    )
    pytimeit(time_simulate_chain)

    simulate_chain_numba = nb.jit(  # Eager compilation
        (
            nb.typeof(rng),
            nb.typeof(transition_matrix),
            nb.typeof(state),
            nb.types.int64,
        ),
        nopython=True,
    )(simulate_chain)
    pi = simulate_chain_numba(rng, transition_matrix, state, 100_000)
    print("Stationary distribution (simul.) (numba) :", pi)
    print("Timing numba                             : ", end="")
    time_simulate_chain = partial(
        simulate_chain_numba, rng, transition_matrix, state, 10_000
    )
    pytimeit(time_simulate_chain)

    print("\nReference values")
    # From theory, the initial probability distribution does not matter so take
    # a random normalized vector
    res = rng.random(3)
    res /= res.sum()
    for _ in range(1_000):
        res = transition_matrix @ res
    print("Stationary distribution (power iteration):", res)

    # From theory, only the eigenvalues equal to 1 survive in the infinite
    # iteration limit
    vals, vecs = np.linalg.eig(transition_matrix)
    if np.allclose(vals.imag, 0):
        vals = vals.real
    if np.allclose(vecs.imag, 0):
        vecs = vecs.real
    mask = np.isclose(vals, 1)
    # More than one eigenvalue equal to 1 implies a reducible chain
    if mask.sum() > 1:
        raise ValueError(
            "Stationary distribution is not unique (reducible chain)."
        )
    v = vecs[:, mask].ravel()
    pi = v / v.sum()
    print("Stationary distribution (theory)         :", pi)


def exercise_02() -> None:
    print("\nExercise 02:")

    def myplot(function):
        def wrapper():
            with plt.rc_context(
                {
                    "font.size": 12,
                    "axes.labelsize": 14,
                    "axes.spines.top": False,
                    "axes.spines.right": False,
                    "lines.linewidth": 2,
                    "figure.figsize": (5, 3.5),
                    "figure.constrained_layout.use": True,
                }
            ):
                fig = function()
                fig.savefig(f"{function.__name__}.pdf")
            return fig

        return wrapper

    @myplot
    def scatter():
        rng = np.random.default_rng()
        x, y = rng.random((2, 10))

        fig, ax = plt.subplots()
        ax.scatter(x, y)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

        return fig

    print("Saving figure...")
    scatter()


if __name__ == "__main__":
    exercise_01()
    exercise_02()
