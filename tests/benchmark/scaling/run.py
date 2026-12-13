"""Run the two 3-objective DTLZ population sweeps on idle Linux CUDA devices."""

import argparse
import csv
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import statistics
import subprocess
import time


class Process(ct.Structure):
    _fields_ = [("pid", ct.c_uint), ("used", ct.c_ulonglong),
                ("instance", ct.c_uint), ("compute", ct.c_uint)]


class Memory(ct.Structure):
    _fields_ = [(name, ct.c_ulonglong) for name in ("total", "free", "used")]


class Utilization(ct.Structure):
    _fields_ = [("gpu", ct.c_uint), ("memory", ct.c_uint)]


def check(code):
    if code:
        raise RuntimeError(f"NVML failure {code}")


class Device:
    def __init__(self, lib, index):
        self.lib = lib
        self.index = index
        self.handle = ct.c_void_p()
        self.uuid = subprocess.check_output(
            ["nvidia-smi", "-i", str(index), "--query-gpu=uuid", "--format=csv,noheader"],
            text=True).strip()
        check(lib.nvmlDeviceGetHandleByUUID(self.uuid.encode(), ct.byref(self.handle)))

    def sample(self):
        procs, num = (Process * 256)(), ct.c_uint(256)
        util, mem = Utilization(), Memory()
        check(self.lib.nvmlDeviceGetComputeRunningProcesses_v3(self.handle, ct.byref(num), procs))
        check(self.lib.nvmlDeviceGetUtilizationRates(self.handle, ct.byref(util)))
        check(self.lib.nvmlDeviceGetMemoryInfo(self.handle, ct.byref(mem)))
        return {p.pid for p in procs[:num.value]}, util.gpu, mem.used


def digest(path):
    with path.open("rb") as file:
        return hashlib.sha256(file.read()).hexdigest()


def runtime_library(binary_dir):
    for directory in (binary_dir, binary_dir.parent / "lib"):
        library = directory / "libcuda_moea_native.so"
        if library.is_file():
            return library
    raise FileNotFoundError("Cannot find libcuda_moea_native.so beside the runners or in ../lib")


def label(job):
    algorithm, problem, power = job
    return f"{algorithm}-dtlz{problem}-p{power}"


def measure(args, card, job):
    algorithm, problem, power = job
    tag = label(job)
    binary = args.bin_dir / f"cuda_{algorithm}"
    data = args.output / tag
    stage = args.output / f".{tag}-{time.time_ns()}"
    cmd = [str(binary), "--M", "3", "--D", str(args.dimension),
           "--N", str(1 << power), "--problem", f"DTLZ{problem}",
           "--N_iter", str(args.generations), "--N_prt", "100",
           "--seed", str(args.seed), "--output", str(stage)]
    if algorithm == "rvea":
        cmd.append("--exact-N")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=card.uuid, CUDA_MODULE_LOADING="EAGER")
    log = stage.with_suffix(".log")
    with (args.lock_dir / f"gpu{card.index}.measure.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        idle = 0
        while idle < 6:
            if args.stop_file and args.stop_file.exists():
                return False
            pids, load, initial = card.sample()
            idle = 0 if pids or load > 10 else idle + 1
            time.sleep(0.15)
        print("start", time.strftime("%X"), card.index, tag, flush=True)
        peak, samples, foreign, stopped = initial, 0, set(), False
        with log.open("x") as output:
            proc = subprocess.Popen(cmd, stdout=output, stderr=subprocess.STDOUT, env=env)
            try:
                while proc.poll() is None:
                    pids, _, used = card.sample()
                    peak = max(peak, used)
                    samples += 1
                    foreign.update(pids - {proc.pid})
                    stopped = args.stop_file and args.stop_file.exists()
                    if foreign or stopped:
                        break
                    time.sleep(0.025)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                rc = proc.wait()
    if stopped:
        return False
    if foreign:
        print("discard", tag, "device became busy", flush=True)
        return False
    if rc:
        raise RuntimeError(f"{tag} exited with {rc}, see {log}")
    with (stage / "shape.csv").open() as file:
        shape = next(csv.DictReader(file))
    with (stage / "generations.csv").open() as file:
        times = [float(row["ms"]) for row in csv.DictReader(file)]
    if (int(shape["capacity"]) != 1 << power or int(shape["objectives"]) != 3
            or not 0 < int(shape["active"]) <= 1 << power
            or (stage / "fitness.f32").stat().st_size != 16 * int(shape["active"])
            or len(times) != args.generations or not all(math.isfinite(t) and t > 0 for t in times)):
        raise ValueError(f"Incomplete or inconsistent output in {stage}")
    record = dict(algorithm=algorithm, problem=problem, power=power, dimension=args.dimension,
                  seed=args.seed, generations=args.generations, gpu=card.index, samples=samples,
                  peak_bytes=peak-initial, binary_sha256=digest(binary),
                  library_sha256=digest(runtime_library(args.bin_dir)), **shape)
    (stage / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    log.rename(stage / "stdout.log")
    stage.rename(data)
    print("done", time.strftime("%X"), card.index, tag, f"{statistics.mean(times):.5f} ms",
          f"{(peak-initial)/2**30:.2f} GiB", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lock-dir", type=Path, default=Path("/tmp/cuda-moea-measure"))
    parser.add_argument("--devices", type=int, nargs="+", default=[0])
    parser.add_argument("--powers", type=int, nargs="+", default=list(range(14, 26)))
    parser.add_argument("--problems", type=int, nargs="+", default=list(range(1, 8)))
    parser.add_argument("--algorithms", choices=("nsga3", "rvea"), nargs="+", default=["nsga3", "rvea"])
    parser.add_argument("--dimension", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2887)
    parser.add_argument("--generations", type=int, default=4001)
    parser.add_argument("--stop-file", type=Path)
    args = parser.parse_args()
    if (args.dimension < 3 or args.generations < 1 or args.seed < 0
            or not all(1 <= p <= 28 for p in args.powers)
            or not all(1 <= p <= 7 for p in args.problems)):
        parser.error("Use D >= 3, positive generations, nonnegative seed, powers 1..28 and problems 1..7")
    library_sha256 = digest(runtime_library(args.bin_dir))
    binaries = {a: digest(args.bin_dir / f"cuda_{a}") for a in set(args.algorithms)}
    args.output.mkdir(exist_ok=True, parents=True)
    args.lock_dir.mkdir(exist_ok=True, parents=True)
    lib = ct.CDLL("libnvidia-ml.so.1")
    check(lib.nvmlInit_v2())
    jobs = queue.Queue()
    for power in dict.fromkeys(args.powers):
        for problem in dict.fromkeys(args.problems):
            for algorithm in dict.fromkeys(args.algorithms):
                job = algorithm, problem, power
                record = args.output / label(job) / "run.json"
                if record.exists():
                    saved = json.loads(record.read_text())
                    if (saved.get("binary_sha256") != binaries[algorithm]
                            or saved.get("library_sha256") != library_sha256):
                        raise ValueError(f"Different build in {record}, use a new output directory")
                    for field in ("dimension", "generations", "seed"):
                        if saved[field] != getattr(args, field):
                            raise ValueError(f"Incompatible {field} in {record}")
                    continue
                jobs.put(job)

    def worker(index):
        device = Device(lib, index)
        while not (args.stop_file and args.stop_file.exists()):
            try:
                job = jobs.get_nowait()
            except queue.Empty:
                return
            if not measure(args, device, job):
                jobs.put(job)

    try:
        with ThreadPoolExecutor(len(args.devices)) as pool:
            list(pool.map(worker, dict.fromkeys(args.devices)))
    finally:
        check(lib.nvmlShutdown())


if __name__ == "__main__":
    main()
