"""Standard-library CPU budgets, cgroup hard limits and available scratch space."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path


def _cgroup_limit(controller: str, groups: list[str], mounts: list[str]) -> int | float | str | None:
    """Find the tightest readable limit across the current cgroup and visible parents."""
    limits = []
    unlimited = False
    for group in groups:
        _, controllers, path = group.split(":", 2)
        if controllers and controller not in controllers.split(","):
            continue
        for mount in mounts:
            left, right = mount.split(" - ", 1)
            fs, _, opts = right.split()[:3]
            if controllers:
                if fs != "cgroup" or controller not in opts.split(","):
                    continue
            elif fs != "cgroup2":
                continue
            root, base = map(Path, left.split()[3:5])
            # A private cgroup namespace may report paths relative to its own root.
            leaf = Path(path)
            rel = leaf.relative_to(root) if leaf.is_relative_to(root) else leaf.relative_to("/")
            directory = base if ".." in rel.parts else base / rel
            while True:
                try:
                    if controller == "memory":
                        filename = "memory.limit_in_bytes" if controllers else "memory.max"
                        raw = (directory / filename).read_text().strip()
                        # cgroup v1 represents no hard limit as LONG_MAX rounded down to a page.
                        if raw in ("max", "-1") or (controllers and int(raw) >= _v1_memory_max()):
                            unlimited = True
                        else:
                            limits.append(int(raw))
                    else:
                        if controllers:
                            quota = (directory / "cpu.cfs_quota_us").read_text().strip()
                            period = (directory / "cpu.cfs_period_us").read_text().strip()
                        else:
                            quota, period = (directory / "cpu.max").read_text().split()
                        if quota in ("max", "-1"):
                            unlimited = True
                        elif int(quota) > 0 and int(period) > 0:
                            limits.append(int(quota) / int(period))
                except (OSError, ValueError):
                    pass
                if directory == base:
                    break
                directory = directory.parent
    return min(limits) if limits else ("unlimited" if unlimited else None)


def _v1_memory_max() -> int:
    page_size = os.sysconf("SC_PAGE_SIZE")
    return sys.maxsize // page_size * page_size


def _free_bytes(path: str | None = None) -> int | None:
    try:
        return shutil.disk_usage(path or tempfile.gettempdir()).free
    except OSError:
        return None


def cpu_resources() -> dict:
    """Return visible resource limits and the integer CPU budget for scheduling."""
    host = os.cpu_count()
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    try:
        groups = Path("/proc/self/cgroup").read_text().splitlines()
        mounts = Path("/proc/self/mountinfo").read_text().splitlines()
    except OSError:
        groups, mounts = [], []
    quota = _cgroup_limit("cpu", groups, mounts)
    effective = min((n for n in (host, affinity, quota) if isinstance(n, (int, float))), default=None)
    n_cpus = max(1, int(effective)) if effective is not None else 4
    return {
        "host_cpus": host, "affinity_cpus": affinity, "quota_cpus": quota,
        "effective_cpus": effective, "budget_cpus": n_cpus,
        "memory_limit_bytes": _cgroup_limit("memory", groups, mounts),
        "tmp_free_bytes": _free_bytes(),
        "shm_free_bytes": _free_bytes("/dev/shm") if Path("/dev/shm").is_dir() else None,
    }


def _tree_counters():
    """Sum Linux process counters for this process and its descendants only."""
    stats, children = {}, {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            # Field 3 starts after the final ')' of the possibly space-containing comm.
            fields = (entry / "stat").read_bytes().rsplit(b")", 1)[1].split()
            pid, ppid = int(entry.name), int(fields[1])
            # Fields 14–17 count own CPU time plus waited-for children, in clock ticks.
            stats[pid] = (sum(map(int, fields[11:15])), int(fields[21]), fields[0] == b"D")
            children.setdefault(ppid, []).append(pid)
        except (OSError, ValueError, IndexError):
            continue  # A process may disappear during the scan.
    ticks = pages = waiting = 0
    tree = [os.getpid()]
    for pid in tree:
        cpu, rss, blocked = stats[pid]
        ticks += cpu
        pages += rss
        waiting += blocked
        tree.extend(children.get(pid, ()))
    return ticks / os.sysconf("SC_CLK_TCK"), len(tree), pages * os.sysconf("SC_PAGE_SIZE"), waiting


class ProcessTreeSampler:
    """Measure CPU seconds per wall second and summed RSS, including shared pages."""

    def __init__(self):
        self.previous = None
        self.sample()

    def sample(self) -> dict:
        try:
            cpu, count, rss, waiting = _tree_counters()
            now = time.perf_counter()
            cores = None
            if self.previous is not None:
                last_time, last_cpu = self.previous
                if now > last_time and cpu >= last_cpu:
                    cores = round((cpu - last_cpu) / (now - last_time), 3)
            self.previous = now, cpu
            return {"processes": count, "cpu_cores": cores, "rss_mib": round(rss / 2**20, 2),
                    "io_waiting": waiting}
        except (OSError, KeyError, ValueError, AttributeError, ArithmeticError):
            self.previous = None
            return dict.fromkeys(("processes", "cpu_cores", "rss_mib", "io_waiting"))
