"""Воспроизвести численные проверки, приведённые в отчёте."""

from math import atan2, cos, pi, sin, sqrt

import numpy as np

from quantum_well import K, analytical_potential, solve


def phase_at_right(energy, start, potential, step, a):
    """Интегрировать фазовое уравнение методом Рунге–Кутты четвёртого порядка."""
    count = round(a / step)
    h = a / count
    grid = np.linspace(0, a, 2 * count + 1)
    coefficient = (energy - potential(grid)) / K
    phase = start

    def derivative(value, index):
        return cos(value)**2 + coefficient[index] * sin(value)**2

    for i in range(0, 2 * count, 2):
        k1 = derivative(phase, i)
        k2 = derivative(phase + h * k1 / 2, i + 1)
        k3 = derivative(phase + h * k2 / 2, i + 1)
        k4 = derivative(phase + h * k3, i + 2)
        phase += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return phase


def bisect(function, left, right):
    if not function(left) < 0 < function(right):
        raise ValueError("На концах интервала поиска должны быть разные знаки.")
    for _ in range(42):
        middle = (left + right) / 2
        if function(middle) > 0:
            right = middle
        else:
            left = middle
    return (left + right) / 2


def verify():
    a = 8.0

    def potential(x):
        return analytical_potential(x, a)

    print("h, нм | L, нм | энергии, мэВ")
    for h, padding in ((0.04, 10), (0.02, 10), (0.01, 10), (0.01, 15)):
        _, _, energies, states = solve(potential, a, h, padding)
        print(f"{h:.2f}  | {padding:5} |", *(f"{1000 * e:.6f}" for e in energies))
        if energies.size != 3:
            raise RuntimeError("Расчёт должен дать три связанных уровня.")

    norm_error = np.max(np.abs(h * states.T @ states - np.eye(energies.size)))
    print(f"Максимальная ошибка ортонормировки: {norm_error:.2e}")
    if norm_error > 1e-10:
        raise RuntimeError("Проверка ортонормировки не пройдена.")

    def phase(energy, start):
        return phase_at_right(energy, start, potential, step=0.005, a=a)

    def matching_condition(energy, n):
        kappa = sqrt(-energy / K)
        return phase(energy, atan2(1, kappa)) - atan2(1, -kappa) - n * pi

    shooting = np.array([
        bisect(lambda energy: matching_condition(energy, n), -0.15, -1e-8)
        for n in range(3)
    ])
    print("Пристрелка, мэВ:", *(f"{1000 * e:.6f}" for e in shooting))
    if np.max(np.abs(energies - shooting)) > 1e-6:
        raise RuntimeError("Расчёт энергий не согласуется с методом пристрелки.")

    # При ψ′ = 0 фаза равна π/2 с точностью до целого числа π.
    fourth = bisect(lambda energy: phase(energy, pi / 2) - (pi / 2 + 3 * pi),
                    -0.15, 0.02)
    print(f"Четвёртый уровень с условиями Неймана: {1000 * fourth:+.6f} мэВ")


if __name__ == "__main__":
    verify()
