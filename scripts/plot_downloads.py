"""Refresh the CUDA-MOEA README chart with PyPI Stats daily downloads."""

import argparse
import calendar
import csv
import json
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from itertools import accumulate
from pathlib import Path
from urllib.request import urlopen

ASSETS = Path(__file__).resolve().parents[1] / "assets"
URL = "https://pypistats.org/api/packages/cuda-moea/overall?mirrors=false"
LAUNCH = date(2026, 7, 24)
DAY = timedelta(days=1)


def tick_step(peak):
    """Select a round interval for four evenly spaced ticks above zero."""
    unit = 10 ** max(0, len(str(peak // 4)) - 1)
    return next(n * unit // 2 for n in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20)
                if (n * unit // 2) * 4 >= peak)


def chart(daily):
    """Show up to twelve months with a running total from first release."""
    end = max(daily)
    monthly = Counter()
    for day, count in sorted(daily.items()):
        monthly[day.replace(day=1)] += count
    months = list(monthly)[-12:]
    totals = list(accumulate(monthly.values()))[-12:]
    partial = (end + DAY).month == end.month
    left, right, top, base = 88, 992, 155, 427
    slot = (right - left) / len(months)
    width = min(72, slot * .51)
    blue = tick_step(max(monthly[m] for m in months))
    orange = tick_step(totals[-1] * 11 // 10)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="536" '
           'viewBox="0 0 1080 536" role="img" aria-labelledby="title desc">',
           '<title id="title">CUDA-MOEA downloads on PyPI</title>',
           f'<desc id="desc">Monthly downloads and cumulative downloads since {LAUNCH}. '
           f'{totals[-1]:,} downloads through {end}, excluding known mirrors.</desc>',
           """<style>
text {font-family:Inter,"Segoe UI",Arial,"DejaVu Sans",sans-serif;fill:#122d48}
.muted {fill:#526a81} .blue {fill:#145dc1} .orange {fill:#ba480b}
.bar {fill:#216ad1} .line {stroke:#e2671a} .dot {fill:#e2671a}
.grid {stroke:#8499af;stroke-opacity:.32}
@media (prefers-color-scheme: dark) {
  text {fill:#f0f6fc} .muted {fill:#a3b6ca} .blue {fill:#75b6ff} .orange {fill:#ffab69}
  .bar {fill:#388bfd} .line {stroke:#ff994c} .dot {fill:#ff994c}
}
</style>"""]
    add = svg.append

    def label(x, y, value, size=17, color="muted", anchor="start", weight=500):
        add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
            f'class="{color}" text-anchor="{anchor}">{value}</text>')

    add('<rect x="36" y="28" width="28" height="6" rx="3" class="bar"/>')
    add('<rect x="68" y="28" width="13" height="6" rx="3" class="dot"/>')
    label(94, 37, "CUDA-MOEA", 17, weight=700)
    label(36, 83, "PyPI downloads", 38, "heading", weight=700)
    label(1044, 37, "ALL TIME", 16, anchor="end", weight=700)
    label(1044, 83, f"{totals[-1]:,}", 40, "orange", "end", 700)
    add('<rect x="38" y="105" width="14" height="14" rx="3" class="bar"/>')
    label(62, 119, "Monthly downloads", 18, "blue", weight=600)
    add('<path d="M 802 112 h 32" class="line" stroke-width="3"/>')
    add('<circle cx="818" cy="112" r="5" class="dot"/>')
    label(1044, 119, "Cumulative downloads", 18, "orange", "end", 600)
    for i in range(5):
        y = base - i * (base - top) / 4
        add(f'<path d="M{left} {y} H{right}" class="grid"/>')
        label(left - 14, y + 6, f"{blue*i:,}", 16, "blue", "end")
        label(right + 14, y + 6, f"{orange*i:,}", 16, "orange")

    points = []
    for i, (month, total) in enumerate(zip(months, totals)):
        x = left + slot * (i + .5)
        count = monthly[month]
        y = base - count * (base - top) / (4 * blue)
        cy = base - total * (base - top) / (4 * orange)
        points.append((x, cy))
        add(f'<rect x="{x-width/2:.1f}" y="{y:.1f}" width="{width:.1f}" '
            f'height="{base-y:.1f}" rx="4" class="bar"/>')
        # Keep the number clear of both segments meeting at this marker.
        rise = count * (base - top) / (4 * orange)
        next_count = monthly[months[i + 1]] if i + 1 < len(months) else 0
        fall = next_count * (base - top) / (4 * orange)
        margin = (6 * len(f"{count:,}") + 4) / slot
        label_y = y - 10
        if cy + rise * margin > label_y - 21 and cy - fall * margin < label_y + 9:
            label_y = min(label_y, cy - fall * margin - 12)
        label(x, label_y, f"{count:,}", 18, "heading", "middle", 700)
        name = calendar.month_abbr[month.month]
        if partial and month == months[-1]:
            name += "*"
        label(x, base + 28, name, 17, "heading", "middle", 600)
        if i == 0 or month.month == 1:
            label(x, base + 50, month.year, 15, anchor="middle")
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    add(f'<polyline points="{coords}" fill="none" stroke-width="3.5" '
        'stroke-linejoin="round" class="line"/>')
    for x, y in points:
        add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" class="dot"/>')
    add('<path d="M36 491 H1044" class="grid"/>')
    label(36, 519, "PyPI Stats · Known mirrors excluded", 16)
    if partial:
        label(540, 519, "* Month to date", 16, anchor="middle")
    label(1044, 519, f"Through {end:%d %b %Y} UTC", 16, anchor="end")
    return "\n".join([*svg, "</svg>", ""])


def read_history(path):
    """A contiguous archive distinguishes zero-download days from lost history."""
    daily = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                day = date.fromisoformat(row["date"])
                count = int(row["downloads"])
                if day != LAUNCH + len(daily) * DAY or count < 0:
                    raise ValueError(f"Invalid download history at {day}")
                daily[day] = count
    return daily


def merge(daily, payload, today, month_to_date=False):
    """Refresh overlapping dates by replacement. PyPI Stats omits zero days."""
    if payload["package"] != "cuda-moea" or payload["type"] != "overall_downloads":
        raise ValueError("Unexpected PyPI Stats response")
    fresh = {}
    for row in payload["data"]:
        day = date.fromisoformat(row["date"])
        count = row["downloads"]
        if (row["category"] != "without_mirrors" or day in fresh or
                type(count) is not int or count < 0 or not LAUNCH <= day <= today):
            raise ValueError(f"Invalid PyPI Stats row for {day}")
        fresh[day] = count
    if not fresh:
        raise ValueError("Empty PyPI Stats response")

    # The API retains only 180 days. Never bridge a gap with invented zeroes.
    last = max(daily, default=LAUNCH - DAY)
    if last + DAY < today - 180 * DAY:
        raise ValueError("Restore the missing CSV history before updating")
    if not daily and min(fresh) != LAUNCH:
        raise ValueError("Missing first release data")
    last_download = max((d for d, n in daily.items() if n), default=LAUNCH)
    if last >= today or max(fresh) < last_download:
        raise ValueError("Stale data or inconsistent archive date")

    cutoff = max(last, today.replace(day=1) - DAY)
    if month_to_date:
        cutoff = max(cutoff, min(max(fresh), today - DAY))
    merged = daily.copy()
    for day, count in fresh.items():
        if day <= cutoff:
            merged[day] = count
    for offset in range(1, (cutoff - last).days + 1):
        merged.setdefault(last + offset * DAY, 0)
    return dict(sorted(merged.items()))


def update(payload, today, month_to_date=False, assets=ASSETS):
    path = assets / "pypi_downloads.csv"
    daily = merge(read_history(path), payload, today, month_to_date)
    svg = chart(daily)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("date", "downloads"))
        writer.writerows(daily.items())
    (assets / "pypi_downloads.svg").write_text(svg, encoding="utf-8")
    print(f"Archived {sum(daily.values()):,} downloads through {max(daily)} UTC")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month-to-date", action="store_true",
                        help="include the latest available day of the current month")
    args = parser.parse_args()
    with urlopen(URL, timeout=30) as response:
        update(json.load(response), datetime.now(timezone.utc).date(), args.month_to_date)
