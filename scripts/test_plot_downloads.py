"""Offline checks for the monthly README workflow."""

import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from plot_downloads import DAY, LAUNCH, chart, merge, read_history, update


def payload(*rows):
    return {
        "package": "cuda-moea",
        "type": "overall_downloads",
        "data": [{"category": "without_mirrors", "date": day.isoformat(), "downloads": n}
                 for day, n in rows],
    }


class DownloadTests(unittest.TestCase):
    def test_partial_month_then_year_rollover(self):
        snapshot = payload((LAUNCH, 4), (date(2026, 12, 28), 3))
        partial = merge({}, snapshot, date(2026, 12, 29), month_to_date=True)
        self.assertIn("Dec*", chart(partial))
        # Re-running in December must not discard the initial partial month.
        self.assertEqual(merge(partial, snapshot, date(2026, 12, 29)), partial)
        january = date(2027, 1, 3)
        revised = payload((date(2026, 12, 28), 5), (date(2026, 12, 30), 2),
                          (date(2027, 1, 1), 10))
        final = merge(partial, revised, january)
        self.assertEqual(max(final), date(2026, 12, 31))
        self.assertEqual(final[max(final)], 0)
        self.assertEqual(sum(final.values()), 11)
        self.assertNotIn("Dec*", chart(final))
        self.assertEqual(merge(final, revised, january), final)

    def test_rolling_chart_keeps_all_time_total(self):
        end = date(2028, 2, 29)
        daily = {LAUNCH + i * DAY: 0 for i in range((end - LAUNCH).days + 1)}
        daily[LAUNCH] = 100
        result = merge(daily, payload((end, 7)), date(2028, 3, 3))
        svg = ElementTree.fromstring(chart(result))
        points = svg.find("{*}polyline").attrib["points"].split()
        self.assertEqual(len(points), 12)
        self.assertIn("107 downloads through 2028-02-29", "".join(svg.itertext()))

    def test_bad_responses_leave_files_unchanged(self):
        with TemporaryDirectory() as tmp:
            assets = Path(tmp)
            now = date(2026, 8, 3)
            update(payload((LAUNCH, 4)), now, assets=assets)
            before = {p: p.read_bytes() for p in assets.iterdir()}
            self.assertEqual(len(read_history(assets / "pypi_downloads.csv")), 8)
            mirrors = payload((LAUNCH, 99))
            mirrors["data"][0]["category"] = "with_mirrors"
            for bad in [mirrors, payload(), payload((LAUNCH, -1)),
                        payload((LAUNCH, 1), (LAUNCH, 2))]:
                with self.assertRaises(ValueError):
                    update(bad, now, assets=assets)
            self.assertEqual(before, {p: p.read_bytes() for p in assets.iterdir()})

    def test_missing_history_outside_retention(self):
        with self.assertRaisesRegex(ValueError, "Restore"):
            merge({LAUNCH: 3}, payload((date(2027, 2, 1), 1)), date(2027, 2, 3))


if __name__ == "__main__":
    unittest.main()
