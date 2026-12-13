"""Compute runtime statistics, IGD and exact 3-D HV from completed GPU runs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from scipy.spatial import cKDTree


COUNT = 2**17
# Keep the same reference box across algorithms and population sizes.
# A wider box measures sensitivity on DTLZ6 when the primary HV is zero.
TIGHT = {1: (0.55,) * 3, 7: (1.1, 1.1, 6.6)}
WIDE = {6: (2.2,) * 3}


def reference(problem, count=COUNT):
    """Deterministic analytical fronts for the unconstrained three-objective problems."""
    i = np.arange(count, dtype=np.float64)
    u = (i + .5) / count
    v = (i * ((math.sqrt(5) - 1) / 2) + .5) % 1
    if problem == 1:
        t = np.sqrt(u)
        return .5 * np.column_stack((1 - t, t * (1 - v), t * v))
    if problem in (2, 3, 4):
        # Uniform area on a sphere means uniform z and azimuth. Keep the
        # same azimuth origin as the earlier DTLZ2 population experiment.
        phi = ((i * ((math.sqrt(5) - 1) / 2)) % 1) * (np.pi / 2)
        rho = np.sqrt(1 - u * u)
        return np.column_stack((rho * np.cos(phi), rho * np.sin(phi), u))
    if problem in (5, 6):
        theta = u * (np.pi / 2)
        f = np.cos(theta) / math.sqrt(2)
        return np.column_stack((f, f, np.sin(theta)))
    if problem == 7:
        # Uniform in the projection onto (f1, f2) over four disjoint patches.
        a, b, c = .251411836, .631626531, .859400856
        xy = np.column_stack((u, v)) * (a + c - b)
        xy[xy >= a] += b - a
        f3 = 6 - (xy * (1 + np.sin(3 * np.pi * xy))).sum(axis=1)
        return np.column_stack((xy, f3))
    raise ValueError(f"Unsupported DTLZ problem {problem}")


def igd(points, targets, threads):
    # For a query bounded by R, the point of minimum norm is within r_min+R.
    # The triangle inequality excludes all points farther than r_min+2R from
    # the origin. This speeds up the difficult, far-from-optimal snapshots.
    if len(points) > 65536:
        norm2 = np.einsum("ij,ij->i", points, points, dtype=np.float64)
        radius = np.sqrt(norm2.min()) + 2 * np.linalg.norm(targets, axis=1).max()
        keep = norm2 <= np.nextafter(radius**2, np.inf)
        if not keep.all():
            points = points[keep]
    dist = cKDTree(points).query(targets, workers=threads)[0]
    return float(np.mean(dist)), float(np.quantile(dist, .95))


def checksum(path):
    with path.open("rb") as file:
        h = hashlib.sha256()
        for chunk in iter(lambda: file.read(4 * 1024**2), b""):
            h.update(chunk)
        return h.hexdigest()


def evaluate(path, executable, threads):
    data = json.loads((path / "run.json").read_text())
    p = data["problem"]
    box = TIGHT.get(p, (1.1,) * 3)
    wide = WIDE.get(p, box)
    snapshot = path / "fitness.f32"
    with tempfile.TemporaryDirectory() as folder:
        front_path = Path(folder) / "unique.f32"
        result = subprocess.check_output(
            [executable, snapshot, front_path, *map(str, box + wide)], text=True)
        n, front, unique, hv, wide_hv = result.split()
        points = np.fromfile(front_path, dtype=np.float32).reshape(-1, 3)
    n, front, unique = int(n), int(front), int(unique)
    if not (n == int(data["active"]) and 0 < len(points) == unique <= front <= n):
        raise ValueError(f"Invalid first front in {path}")
    log = (path / "stdout.log").read_text()
    if data["algorithm"] == "rvea":
        match = re.search(r"Front-zero count: (\d+) / (\d+)", log)
        if not match or tuple(map(int, match.groups())) != (front, n):
            raise ValueError(f"CPU and GPU front counts disagree in {path}: {front} vs {match}")
    mean_igd, p95_igd = igd(points, reference(p), threads)
    timing = np.loadtxt(path / "generations.csv", delimiter=",", skiprows=1, ndmin=2)
    ms = timing[:, 1]
    if (len(ms) != data["generations"] or not np.all(np.isfinite(ms) & (ms > 0))
            or not np.array_equal(timing[:, 0], np.arange(1, len(ms) + 1))):
        raise ValueError(f"Invalid generation records in {path}")
    lo, mid, hi = np.quantile(ms, [.05, .5, .95])
    row = dict(algorithm=data["algorithm"], problem=f"DTLZ{p}", power=data["power"],
               capacity=int(data["capacity"]), objectives=int(data["objectives"]),
               dimension=data["dimension"], generations=data["generations"], seed=data["seed"],
               references=int(data["references"]), active=n, front=front, unique=unique,
               gpu=data["gpu"], mean_ms=float(ms.mean()), p05_ms=float(lo), median_ms=float(mid),
               p95_ms=float(hi), loop_s=float(ms.sum() / 1000),
               peak_delta_gib=data["peak_bytes"] / 2**30, nvml_samples=data["samples"],
               replay=int("single matrix with replay" in log),
               igd=mean_igd, igd_p95=p95_igd, hv=float(hv), hv_wide=float(wide_hv),
               hv_ref=" ".join(map(str, box)), wide_ref=" ".join(map(str, wide)),
               fitness_sha256=checksum(snapshot), timing_sha256=checksum(path / "generations.csv"),
               binary_sha256=data["binary_sha256"], library_sha256=data["library_sha256"])
    if (row["capacity"] != 2**row["power"] or row["objectives"] != 3
            or not 0 <= row["hv"] <= math.prod(box) * (1 + 1e-6)
            or not 0 <= row["hv_wide"] <= math.prod(wide) * (1 + 1e-6)):
        raise ValueError(f"Invalid measurement in {path}")
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--front", required=True, type=Path)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--require-full", action="store_true",
                        help="require the 168 runs used for the 1.0.0 figures")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--resume", action="store_true", help="reuse results from unchanged snapshots")
    args = parser.parse_args()
    cache = {}
    if args.resume and args.csv.exists():
        with args.csv.open() as file:
            for row in csv.DictReader(file):
                cache[row["algorithm"], row["problem"], int(row["power"])] = row

    def process(record):
        data = json.loads(record.read_text())
        key = data["algorithm"], f"DTLZ{data['problem']}", data["power"]
        row = cache.get(key)
        if (row and row["fitness_sha256"] == checksum(record.parent / "fitness.f32")
                and row.get("timing_sha256") == checksum(record.parent / "generations.csv")
                and row["binary_sha256"] == data["binary_sha256"]
                and row.get("library_sha256") == data["library_sha256"]
                and all(int(row[name]) == int(data[name]) for name in ("dimension", "generations", "seed", "gpu"))
                and float(row["peak_delta_gib"]) == data["peak_bytes"] / 2**30):
            return row
        row = evaluate(record.parent, args.front.resolve(), args.threads)
        print(record.parent.name, row["igd"], row["hv"], flush=True)
        return row

    records = sorted(args.data.glob("[nr]*/run.json"))
    if not records:
        parser.error("No completed runs")
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(process, records))
    rows.sort(key=lambda r: (r["problem"], int(r["power"]), r["algorithm"]))
    if args.require_full:
        keys = {(r["algorithm"], r["problem"], int(r["power"])) for r in rows}
        expected = {(a, f"DTLZ{p}", k) for a in ("nsga3", "rvea")
                    for p in range(1, 8) for k in range(14, 26)}
        if len(rows) != len(expected) or keys != expected:
            raise ValueError(f"Expected 168 distinct runs, missing {sorted(expected - keys)}")
        for r in rows:
            if (int(r["generations"]) != 4001 or int(r["dimension"]) != 500
                    or int(r["seed"]) != 2887 or int(r["objectives"]) != 3
                    or int(r["capacity"]) != 2**int(r["power"])):
                raise ValueError(f"Unexpected run configuration {r}")
        for algo in ("nsga3", "rvea"):
            builds = {(r["binary_sha256"], r["library_sha256"]) for r in rows if r["algorithm"] == algo}
            if len(builds) != 1:
                raise ValueError(f"Mixed builds for {algo}")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
