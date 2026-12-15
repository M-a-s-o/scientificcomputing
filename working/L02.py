import os
import zipfile

import numpy as np
import requests


def exercise_01() -> None:
    print("Exercise 1, part A:")

    array = np.arange(1, 16, 1).reshape(3, 5).T
    array2 = array[1:4:2]
    print(array)
    print(array2)

    print("Exercise 1, part B:")
    dim = 4
    array2d = np.ones((dim, dim), dtype=int)
    print(array2d)
    array2d[1:-1, 1:-1] = 0
    print(array2d)


def exercise_06() -> None:
    print("\n\nExercise 6:")

    def get_point(file) -> tuple[float, float]:
        return (
            int(file.read(15)) / int("9" * 15),
            int(file.read(15)) / int("9" * 15),
        )

    def download() -> None:
        url = "https://files.pilookup.com/pi/1-100000000.zip"

        response = requests.get(url, stream=True)
        response.raise_for_status()

        with open("1-100000000.zip", "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)

    filename = "1-100000000.zip"
    if not os.path.exists(filename.replace("zip", "txt")):
        if not os.path.exists(filename):
            print("Downloading first 100 000 000 digits of pi...")
            download()
            print("Download finished.")

        with zipfile.ZipFile(filename, "r") as zip_f:
            zip_f.extractall(".")

    rng = np.random.default_rng()
    with open("1-100000000.txt") as file:
        file.read(rng.integers(50, 100, dtype=int))

        samples = 100_000
        count_area = 0  # Count points within quarter circle
        sum = 0  # Estimate integral sqrt(1-x**2) dx over [0,1]
        for _ in range(samples):
            x, y = get_point(file)
            x2, y2 = x * x, y * y
            if x2 + y2 <= 1.0:
                count_area += 1
            sum += np.sqrt(1.0 - x2) + np.sqrt(1.0 - y2)

    print("Samples       :", samples, "(x2 for integration)")
    print("Digits used   :", samples*15*2)
    print("pi            :", np.pi)
    print("Area method   :", count_area / samples * 4)
    print("MC integration:", sum / (2 * samples) * 4)


if __name__ == "__main__":
    exercise_01()
    exercise_06()
