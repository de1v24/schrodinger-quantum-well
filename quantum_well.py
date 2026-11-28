"""Связанные состояния электрона в одномерной конечной яме.

Установка: python -m pip install -r requirements.txt
Запуск: python quantum_well.py
Табличный потенциал: python quantum_well.py --csv examples/potential.csv --width 8
CSV содержит заголовок x_nm,U_eV и два столбца с разделителем «запятая».
Вне [0, a] потенциал равен нулю. Координаты в нм, энергии в эВ.
"""

import argparse
from contextlib import closing
from math import ceil, pi
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas


PLANCK_J_S = 6.62607015e-34
ELECTRON_MASS_KG = 9.1093837139e-31
EV_IN_J = 1.602176634e-19
K = (PLANCK_J_S / (2 * pi)) ** 2 / (2 * ELECTRON_MASS_KG * EV_IN_J) * 1e18
STATE_COLORS = ("#1C5C90", "#B04730", "#326952", "#7452A0")


def analytical_potential(x, a):
    """Профиль с двумя минимумами и внутренним барьером на [0, a]."""
    s = x / a
    envelope = 16 * s**2 * (1 - s)**2
    profile = 1 + 0.45 * (s - 0.50) - 0.72 * np.exp(-((s - 0.54) / 0.09) ** 2)
    return -0.150 * envelope * profile


def load_tabulated_potential(path, a):
    """Линейная интерполяция значений из CSV внутри [0, a]."""
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2, encoding="utf-8-sig")
    if data.shape[0] < 2 or data.shape[1] != 2 or not np.isfinite(data).all():
        raise ValueError("В CSV нужны два числовых столбца и минимум две строки данных.")
    coordinates, values = data.T
    if (not np.all(np.diff(coordinates) > 0)
            or not np.isclose(coordinates[0], 0, rtol=0, atol=1e-10)
            or not np.isclose(coordinates[-1], a, rtol=0, atol=1e-10)):
        raise ValueError("Координаты CSV должны строго возрастать от 0 до a.")

    def interpolate(x):
        return np.interp(x, coordinates, values)

    return interpolate


def solve(potential, a=8.0, step=0.01, padding=15.0):
    """Вычислить состояния для функции potential(x), определённой на [0, a]."""
    if not all(np.isfinite(value) and value > 0 for value in (a, step, padding)):
        raise ValueError("Ширина, шаг и длина внешней области должны быть положительными.")
    # Выбираем шаг так, чтобы края ямы приходились точно на узлы.
    inside = max(2, ceil(a / step))
    h = a / inside
    outside = ceil(padding / h)
    x = np.arange(-outside, inside + outside + 1) * h
    x[outside + inside] = a
    well = slice(outside, outside + inside + 1)
    u = np.zeros_like(x)
    u[well] = potential(x[well])
    if not np.isfinite(u).all():
        raise ValueError("Потенциал на узлах сетки должен быть конечным.")
    t = K / h**2
    diagonal = 2 * t + u[1:-1]

    # На концах расчётного отрезка psi = 0. Матрица содержит внутренние узлы.
    hamiltonian = np.diag(diagonal)
    neighbors = np.arange(diagonal.size - 1)
    hamiltonian[neighbors, neighbors + 1] = -t
    hamiltonian[neighbors + 1, neighbors] = -t
    energies, vectors = np.linalg.eigh(hamiltonian)
    bound = energies < 0
    # eigh нормирует сумму квадратов до 1. Множитель sqrt(h) учитывает интеграл.
    psi = np.pad(vectors[:, bound] / np.sqrt(h), ((1, 1), (0, 0)))
    for column in psi.T:
        peak = np.argmax(np.abs(column))
        if column[peak] < 0:
            column *= -1
    return x, u, energies[bound], psi


def draw_axes(canvas, box, limits, x_ticks, y_ticks, a, x_label, y_label,
              font="Helvetica", russian=False):
    """Подготовить оси и вернуть преобразования координат в пункты PDF."""
    left, bottom, width, height = box
    x_min, x_max, y_min, y_max = limits

    def px(x):
        return left + width * (x - x_min) / (x_max - x_min)

    def py(y):
        return bottom + height * (y - y_min) / (y_max - y_min)

    def tick_label(value):
        label = f"{value:g}"
        return label.replace(".", ",").replace("-", "−") if russian else label

    canvas.setFillColor(HexColor("#F0F5F8"))
    canvas.rect(px(0), bottom, px(a) - px(0), height, stroke=0, fill=1)
    canvas.setFont(font, 8.5)
    canvas.setFillColor(HexColor("#394E60"))
    canvas.setLineWidth(0.4)
    for y in y_ticks:
        canvas.setStrokeColor(HexColor("#93A5B5" if y == 0 else "#D6E1E8"))
        canvas.line(left, py(y), left + width, py(y))
        canvas.drawRightString(left - 6, py(y) - 3, tick_label(y))
    for x in x_ticks:
        canvas.setStrokeColor(HexColor("#ABBAC6"))
        canvas.line(px(x), bottom, px(x), bottom - 3)
        canvas.drawCentredString(px(x), bottom - 13, tick_label(x))
    canvas.setStrokeColor(HexColor("#ABBAC6"))
    canvas.rect(left, bottom, width, height)
    canvas.drawString(left, bottom + height + 7, y_label)
    canvas.drawRightString(left + width, bottom - 27, x_label)
    return px, py


def draw_curve(canvas, x, y, px, py, color, width=1.65):
    path = canvas.beginPath()
    path.moveTo(px(x[0]), py(y[0]))
    for xi, yi in zip(x[1:], y[1:]):
        path.lineTo(px(xi), py(yi))
    canvas.setStrokeColor(HexColor(color))
    canvas.setLineWidth(width)
    canvas.drawPath(path)


def draw_spectrum(canvas, box, x, u, e, a, font="Helvetica", russian=False):
    low = min(1000 * float(np.min(u)), 0)
    high = max(1000 * float(np.max(u)), 0)
    scale = max(high - low, 1.0)
    limits = (-0.25 * a, 1.36 * a, low - 0.10 * scale, high + 0.14 * scale)
    tick_size = 10 ** np.floor(np.log10(scale / 4))
    tick_size *= next(m for m in (1, 2, 5, 10) if m * tick_size >= scale / 4)
    ticks = np.arange(np.ceil(limits[2] / tick_size), np.floor(limits[3] / tick_size) + 1)
    px, py = draw_axes(canvas, box, limits, np.arange(-1, 6) * a / 4,
                       ticks * tick_size, a,
                       "x, нм" if russian else "x (nm)",
                       "U, E, мэВ" if russian else "U, E (meV)", font, russian)
    x_plot = np.linspace(limits[0], limits[1], 901)
    draw_curve(canvas, x_plot, np.interp(x_plot, x, 1000 * u), px, py, "#223445")
    canvas.setFont(font, 9)
    for i, energy in enumerate(e):
        color = HexColor(STATE_COLORS[i % len(STATE_COLORS)])
        canvas.setStrokeColor(color)
        canvas.setFillColor(color)
        canvas.setLineWidth(0.9)
        y_level = py(1000 * energy)
        canvas.setDash(4, 2.7)
        canvas.line(px(0), y_level, px(a), y_level)
        canvas.setDash()
        # При близких уровнях горизонтальные линии сохраняют точное положение.
        if all(abs(y_level - py(1000 * previous)) >= 11 for previous in e[:i]):
            canvas.drawString(px(a) + 6, y_level - 3, f"E{i + 1}")


def draw_state(canvas, box, x, psi, a, state, y_bound, font="Helvetica",
               russian=False):
    limits = (-0.5 * a, 1.5 * a, -y_bound, y_bound)
    ticks = np.array([-1.0, 0.0, 1.0]) * y_bound / 2
    label = "ψ(x), 1/√нм" if russian else f"psi_{state}(x), nm^(-1/2)"
    px, py = draw_axes(canvas, box, limits, np.arange(-2, 7) * a / 4,
                       ticks, a, "x, нм" if russian else "x (nm)", label, font, russian)
    x_plot = np.linspace(limits[0], limits[1], 901)
    color = STATE_COLORS[(state - 1) % len(STATE_COLORS)]
    draw_curve(canvas, x_plot, np.interp(x_plot, x, psi, left=0, right=0), px, py, color)


def save_plots(path, x, u, e, psi, a):
    canvas = Canvas(str(path), pagesize=A4)
    canvas.setTitle("One-dimensional potential well")
    y_bound = max(0.2, ceil(10 * np.max(np.abs(psi), initial=0)) / 10)
    for start in range(0, max(1, e.size), 3):
        canvas.setFont("Helvetica-Bold", 17)
        canvas.drawString(53, 790, "Potential and bound states")
        draw_spectrum(canvas, (60, 564, 473, 170), x, u, e, a)
        for offset, energy in enumerate(e[start:start + 3]):
            index = start + offset
            bottom = 410 - offset * 144
            draw_state(canvas, (60, bottom, 473, 96), x, psi[:, index], a, index + 1, y_bound)
            canvas.setFont("Helvetica", 9)
            canvas.setFillColor(HexColor("#394E60"))
            canvas.drawRightString(533, bottom + 103, f"E = {1000 * energy:.4f} meV")
        canvas.showPage()
    canvas.save()


def export_word_figures(pdf_path, output_dir, state_count):
    """Выгрузить диаграммы из PDF в PNG для вставки в Word."""
    from pypdfium2 import PdfDocument

    with PdfDocument(pdf_path) as document:
        for page_index in range(len(document)):
            with closing(document[page_index]) as page:
                page_width, page_height = page.get_size()
                if page_index == 0:
                    crop = (26, 529, page_width - 547, page_height - 754)
                    image = page.render(scale=3, crop=crop).to_pil()
                    image.save(output_dir / "potential.png", dpi=(216, 216))
                count = min(3, state_count - 3 * page_index)
                if count:
                    bottom = 378 - 144 * (count - 1)
                    crop = (26, bottom, page_width - 547, page_height - 525)
                    image = page.render(scale=3, crop=crop).to_pil()
                    image.save(output_dir / f"wavefunctions_{page_index + 1}.png", dpi=(216, 216))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, help="CSV с заголовком x_nm,U_eV")
    parser.add_argument("--width", type=float, default=8.0, help="ширина ямы в нм")
    parser.add_argument("--step", type=float, default=0.01, help="максимальный шаг в нм")
    parser.add_argument("--padding", type=float, default=15.0, help="область с каждой стороны, нм")
    parser.add_argument("--out", type=Path, default=Path("."), help="папка для результатов")
    parser.add_argument("--png", action="store_true", help="сохранить отдельные рисунки для Word")
    args = parser.parse_args()

    try:
        if args.csv:
            potential = load_tabulated_potential(args.csv, args.width)
        else:
            potential = lambda x: analytical_potential(x, args.width)
        x, u, e, psi = solve(potential, args.width, args.step, args.padding)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    args.out.mkdir(parents=True, exist_ok=True)
    columns = ["x_nm", "U_eV", *(f"psi_{i}_nm^-1/2" for i in range(1, e.size + 1))]
    np.savetxt(args.out / "sostoyaniya.csv", np.column_stack((x, u, psi)),
               delimiter=",", header=",".join(columns), comments="", fmt="%.12g")
    plots = args.out / "grafiki.pdf"
    save_plots(plots, x, u, e, psi, args.width)
    if args.png:
        export_word_figures(plots, args.out, e.size)
    print(f"Связанных состояний: {e.size}")
    for i, energy in enumerate(e, 1):
        print(f"E{i} = {1000 * energy:.6f} мэВ")
    print(f"Графики и данные: {args.out.resolve()}")


if __name__ == "__main__":
    main()
