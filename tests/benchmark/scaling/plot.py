"""Render self-contained GitHub SVG charts from the 1.0.0 DTLZ summary."""

import argparse
import csv
from html import escape
import math
from pathlib import Path
from statistics import median


INK = "#102842"
MUTED = "#47617A"
GRID = "#D8E3EC"
BLUE = "#145DC1"
ORANGE = "#C44B10"
ALGORITHMS = (("nsga3", "NSGA-III", BLUE), ("rvea", "RVEA", ORANGE))
POWERS = tuple(range(14, 26))
METRICS = {
    "mean_ms": ("runtime", "Time per generation", "Mean CUDA event time in ms", "log", "Lower is faster"),
    "igd": ("igd", "Distance to the Pareto front", "IGD from 131,072 reference points", "log", "Lower is better"),
    "hv": ("hv", "Dominated hypervolume", "Exact 3D HV at a fixed reference point per problem",
           "linear", "Higher is better"),
}
WIDTH = 1440


def superscript(n):
    return str(n).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def population(exponent):
    return "2" + superscript(exponent)


class SVG:
    def __init__(self, title, description, height):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" role="img" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}" aria-labelledby="title description">',
            f'<title id="title">{escape(title)}</title><desc id="description">{escape(description)}</desc>',
            '<rect width="100%" height="100%" fill="white"/>',
            '<g font-family="Inter, Segoe UI, Arial, DejaVu Sans, sans-serif" '
            'style="font-variant-numeric:tabular-nums">',
        ]

    def text(self, x, y, label, size=18, color=INK, weight=400, anchor="start", tracking=0):
        self.parts.append(
            f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}" letter-spacing="{tracking}">'
            f'{escape(str(label))}</text>')

    def box(self, x, y, width, height, color, radius=0):
        self.parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
            f'fill="{color}" rx="{radius}"/>')

    def line(self, x1, y1, x2, y2, color=GRID, width=1.3, dash=""):
        self.path([(x1, y1), (x2, y2)], color, width, dash)

    def path(self, points, color, width=3.6, dash=""):
        coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        pattern = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="{width}" '
                          f'fill="none" stroke-linecap="round" stroke-linejoin="round"{pattern}/>')

    def mark(self, x, y, color, title=""):
        tip = f"<title>{escape(title)}</title>" if title else ""
        if color == BLUE:
            self.parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5.7" stroke="{color}" '
                              f'stroke-width="2.8" fill="white">{tip}</circle>')
        else:
            self.parts.append(f'<path d="M{x:.2f} {y - 4.7:.2f}l4.7 4.7 -4.7 4.7 -4.7 -4.7z" '
                              f'fill="{color}" stroke="white" stroke-width="0.8">{tip}</path>')

    def save(self, path):
        path.write_text("\n".join(self.parts + ["</g>", "</svg>", ""]), encoding="utf-8")


def header(svg, title, description, subtitle):
    svg.box(40, 31, 28, 6, BLUE, 3)
    svg.box(72, 31, 13, 6, ORANGE, 3)
    svg.text(100, 40, "CUDA-MOEA   /   1.0.0", 17, MUTED, 700, tracking=1.25)
    svg.text(40, 98, title, 45, INK, 700)
    svg.text(40, 137, description, 21, MUTED)
    for position, (_, name, color) in enumerate(ALGORITHMS):
        x = 1008 + 225 * position
        svg.line(x, 82, x + 61, 82, color, 3.8, "8 6" if color == ORANGE else "")
        svg.mark(x + 30, 82, color)
        svg.text(x + 77, 89, name, 22, INK, 700)
    svg.text(1397, 137, subtitle, 19, MUTED, 500, anchor="end")
    svg.line(40, 162, 1400, 162, GRID, 1.6)


def footer(svg, y):
    svg.line(40, y, 1400, y)
    svg.text(40, y + 35, "Population size N  ·  Log₂ spacing", 19, INK, 600)
    svg.text(1399, y + 35, "3 objectives    /    500 variables    /    4,001 generations    /    Seed 2887",
             18, MUTED, 500, "end")


def log_labels(values):
    lo, hi = min(values), max(values)
    if lo <= 0:
        raise ValueError("Log scale requires positive measurements")
    a, b = math.log10(lo), math.log10(hi)
    gap = max(.045, (b - a) * .055)
    a, b = a - gap, b + gap
    if b - a < .55:
        center = .5 * (a + b)
        a, b = center - .275, center + .275
    multiples = (1,) if b-a > 2.65 else ((1, 2, 5) if b-a > 1.1 else (1, 1.5, 2, 3, 4, 6, 8))
    ticks = []
    for exponent in range(math.floor(a), math.ceil(b) + 1):
        for m in multiples:
            y = exponent + math.log10(m)
            if a <= y <= b:
                if -2 <= exponent <= 2:
                    label = f"{m * 10**exponent:g}"
                elif exponent == 3:
                    label = f"{m:g}k"
                else:
                    label = ("" if m == 1 else f"{m:g}×") + "10" + superscript(exponent)
                if not ticks or (y - ticks[-1][0]) / (b-a) >= .145:
                    ticks.append((y, label))
    return a, b, ticks


def linear_labels(values):
    lo, hi = min(values), max(values)
    span = hi - lo or max(abs(hi) * .1, .01)
    lo -= .095 * span
    hi += .095 * span
    raw = (hi - lo) / 4.5
    order = math.floor(math.log10(raw))
    step = next(j * 10**order for j in (1, 2, 2.5, 5, 10) if j * 10**order >= raw)
    decimals = max(0, -math.floor(math.log10(step))) + (1 if step / 10**order == 2.5 else 0)
    ticks = [(i * step, f"{i * step:.{decimals}f}") for i in
             range(math.ceil(lo / step), math.floor(hi / step) + 1)]
    return lo, hi, ticks


def value_text(metric, v):
    if metric == "mean_ms":
        return f"{v:.2f}" if v < 100 else f"{v:,.1f}"
    if metric == "igd":
        return f"{v:.3g}".replace("e-0", "e−")
    return f"{v:.5f}" if v else "0"


def chart(data, metric, powers, destination):
    slug, title, description, scale, direction = METRICS[metric]
    subtitle = ("Shared log scale" if metric == "mean_ms" else
                ("Log scales by panel" if metric == "igd" else "Linear scales by panel"))
    svg = SVG(title, f"NSGA-III and RVEA, DTLZ1 to DTLZ7. {description}. {direction}.", 831)
    header(svg, title, f"{description}   ·   {direction}", subtitle)
    log = scale == "log"
    common = log_labels([float(v[metric]) for v in data.values()]) if metric == "mean_ms" else None
    for j in range(7):
        problem = f"DTLZ{j+1}"
        cx = 39 + 348 * (j % 4)
        cy = 190 + 295 * (j // 4)
        svg.text(cx, cy + 16, problem, 23, INK, 700)
        x0, x1 = cx + 72, cx + 303
        y0, y1 = cy + 41, cy + 231
        series = {algo: [float(data[algo, problem, k][metric]) for k in powers]
                  for algo, _, _ in ALGORITHMS}
        values = sum(series.values(), [])
        lo, hi, ticks = common or (log_labels(values) if log else linear_labels(values))
        x = lambda k: x0 + (k - powers[0]) / (powers[-1] - powers[0]) * (x1 - x0)
        y = lambda t: y1 - (t - lo) / (hi - lo) * (y1 - y0)
        for tick, label in ticks:
            svg.line(x0, y(tick), x1 + 5, y(tick))
            svg.text(x0 - 12, y(tick) + 5.8, label, 16.5, MUTED, 400, "end")
        major = {powers[0], powers[len(powers)//3], powers[2*len(powers)//3], powers[-1]}
        for k in powers:
            svg.line(x(k), y1 + 5, x(k), y1 + (11 if k in major else 8), "#A4B6C8", 1.4)
            if k in major:
                svg.text(x(k), y1 + 33, population(k), 17.5, MUTED, 500, "middle")
        svg.line(x0, y1 + 4, x1, y1 + 4, "#A4B6C8", 1.5)
        coords = {}
        for algo, name, color in ALGORITHMS:
            points = [(x(k), y(math.log10(v) if log else v)) for k, v in zip(powers, series[algo])]
            coords[algo] = points
            svg.path(points, color, 3.5, "8 5" if color == ORANGE else "")
        for algo, name, color in ALGORITHMS:
            for k, (xx, yy), v in zip(powers, coords[algo], series[algo]):
                svg.mark(xx, yy, color, f"{name} · {problem} · N = {2**k:,} · {v:.7g}")

    x, y = 1072, 474
    svg.box(x, y, 331, 289, "#F0F5FA", 13)
    svg.text(x+16, y+34, f"At N = {2**powers[-1]:,}", 21, INK, 700)
    svg.text(x+198, y+65, "NSGA-III", 17.5, BLUE, 700, "end")
    svg.text(x+312, y+65, "RVEA", 17.5, ORANGE, 700, "end")
    svg.line(x+17, y+77, x+312, y+77, "#C5D5E5")
    for j in range(7):
        problem = f"DTLZ{j+1}"
        baseline = y+103 + j*27.7
        svg.text(x+17, baseline, problem, 17.5, MUTED, 600)
        for index, (algo, _, color) in enumerate(ALGORITHMS):
            value = float(data[algo, problem, powers[-1]][metric])
            svg.text(x+198+114*index, baseline, value_text(metric, value), 18,
                     INK, 500, "end")
    footer(svg, 778)
    svg.save(destination / f"{slug}.svg")


def memory_chart(data, powers, destination):
    """Peak usage across problems and the decision storage at the largest N."""
    svg = SVG("Device memory", "Peak NVML memory increase on one GPU. Lines give medians "
              "over seven problems and whiskers give the full range.", 605)
    header(svg, "Device memory", "Peak increase in GiB   ·   One GPU per run",
           "Median and range across DTLZ1–7")
    x0, x1, y0, y1 = 103, 841, 220, 470
    n = 2**powers[-1]
    matrix = n * 500 * 4 / 2**30
    x = lambda k: x0 + (k - powers[0]) / (powers[-1] - powers[0]) * (x1 - x0)
    stats = {}
    for algo, _, _ in ALGORITHMS:
        for k in powers:
            values = [float(data[algo, f"DTLZ{i}", k]["peak_delta_gib"]) for i in range(1, 8)]
            stats[algo, k] = (min(values), median(values), max(values))
    svg.text(40, 203, "Peak device-memory increase", 22, INK, 700)
    maximum = max(v[2] for v in stats.values())
    step = max(1, math.ceil(maximum / 4 / 5) * 5)
    y = lambda v: y1 - (y1 - y0) * v / (4 * step)
    for v in range(0, 4 * step + 1, step):
        svg.line(x0, y(v), x1, y(v))
        svg.text(x0-17, y(v)+6, v, 17, MUTED, 400, "end")
    for k in powers:
        svg.text(x(k), y1+37, population(k), 18, MUTED, 400, "middle")
        svg.line(x(k), y1+5, x(k), y1+13, "#A4B6C8", 1.5)
    for algo, _, color in ALGORITHMS:
        points = [(x(k), y(stats[algo, k][1])) for k in powers]
        svg.path(points, color, 3.5, "8 5" if color == ORANGE else "")
        for k in powers:
            low, mid, high = stats[algo, k]
            svg.line(x(k), y(low), x(k), y(high), color, 2.2)
            for v in (low, high):
                svg.line(x(k)-5, y(v), x(k)+5, y(v), color, 2.2)
            svg.mark(x(k), y(mid), color, f"{algo} · {low:.2f} to {high:.2f} GiB · median {mid:.2f}")

    svg.box(903, 187, 497, 330, "#F0F5FA", 13)
    svg.text(930, 226, f"At N = {n:,}", 24, INK, 700)
    svg.text(930, 262, "Decision storage in FP32", 18, MUTED, 600)
    for i, (label, size) in enumerate([("One matrix", matrix), ("Two matrices", 2 * matrix)]):
        yy = 293 + 41 * i
        svg.text(930, yy, label, 17.5, INK)
        svg.box(1066, yy-13, size/(matrix*2)*177, 12, "#6F88A1", 3)
        svg.text(1370, yy, f"{size:.2f} GiB", 18, INK, 600, "end")
    svg.line(930, 355, 1371, 355, "#C5D5E5")
    svg.text(930, 387, "Measured peak including workspaces", 18, MUTED, 600)
    for j, (algo, name, color) in enumerate(ALGORITHMS):
        low, _, high = stats[algo, powers[-1]]
        yy = 430 + j * 47
        svg.mark(938, yy-6, color)
        svg.text(958, yy, name, 20, color, 700)
        svg.text(1370, yy, f"{low:.2f} – {high:.2f} GiB", 20, INK, 600, "end")
    footer(svg, 549)
    svg.save(destination / "memory.svg")


def load_data(source, powers=POWERS):
    with source.open() as file:
        rows = list(csv.DictReader(file))
    data = {(r["algorithm"], r["problem"], int(r["power"])): r for r in rows}
    expected = {(a, f"DTLZ{p}", k) for a, _, _ in ALGORITHMS for p in range(1, 8) for k in powers}
    if len(rows) != len(data) or set(data) != expected:
        raise ValueError("Charts require a complete set of distinct paired DTLZ runs")
    for (_, _, k), row in data.items():
        if ([int(row[t]) for t in ("capacity", "dimension", "objectives", "seed", "generations")]
                != [2**k, 500, 3, 2887, 4001]):
            raise ValueError(f"Configuration mismatch at {row['problem']} {k}")
        if any(not math.isfinite(float(row[t])) for t in METRICS):
            raise ValueError(f"Invalid metric in {row}")
    return data


def write_tables(data, output, powers=POWERS):
    """Keep the figures accessible even in readers without SVG support."""
    lines = ["# CUDA-MOEA 1.0.0 population scaling", "",
             "[Protocol](../README.md) · [Raw statistics](summary.csv) · "
             "[Time](runtime.svg) · [IGD](igd.svg) · [HV](hv.svg) · [Memory](memory.svg)", "",
             "Each value comes from one run with three objectives, 500 variables, "
             "4,001 generations and seed 2887. Time is the mean in milliseconds per generation. "
             "Lower IGD and higher HV indicate better coverage of the analytical front. "
             "Compare HV only within a problem. Memory is the peak increase in device usage in GiB.",
             "", " · ".join(f"[DTLZ{p}](#dtlz{p})" for p in range(1, 8)), ""]
    for number in range(1, 8):
        problem = f"DTLZ{number}"
        example = data["nsga3", problem, powers[0]]
        lines.extend([f"## {problem}", "", f"HV reference point `({', '.join(example['hv_ref'].split())})`", "",
                      "| Population | NSGA-III ms | RVEA ms | NSGA-III IGD | RVEA IGD | NSGA-III HV | RVEA HV | NSGA-III GiB | RVEA GiB |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for k in powers:
            cells = [f"{2**k:,}"]
            for name, spec in [("mean_ms", ".4f"), ("igd", ".6g"), ("hv", ".7f"),
                               ("peak_delta_gib", ".3f")]:
                for algo, _, _ in ALGORITHMS:
                    cells.append(format(float(data[algo, problem, k][name]), spec))
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        if number == 6:
            lines.extend(["A zero HV means no dominated volume lies inside the fixed box. "
                          "The CSV also contains a sensitivity check using (2.2, 2.2, 2.2).", ""])
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--max-power", type=int, choices=POWERS[1:], default=POWERS[-1],
                        help="Require a complete paired CSV from 2^14 through this power (default 25)")
    args = parser.parse_args()
    powers = tuple(range(POWERS[0], args.max_power + 1))
    data = load_data(args.summary, powers)
    args.output.mkdir(exist_ok=True, parents=True)
    for metric in METRICS:
        chart(data, metric, powers, args.output)
    memory_chart(data, powers, args.output)
    write_tables(data, args.output, powers)


if __name__ == "__main__":
    main()
