"""Run a build in an isolated process tree. Aggregate resident bytes can count shared pages twice."""

import sys
import time
import psutil
import subprocess
import json
from pathlib import Path


def measure(argv):
    path = Path(argv[argv.index("--metrics") + 1])
    cmd = [sys.executable, "-m", *argv]
    with subprocess.Popen(cmd) as proc:
        job = psutil.Process(proc.pid)
        peak = 0
        while proc.poll() is None:
            total = 0
            try:
                for process in [job] + job.children(recursive=True):
                    try:
                        total += process.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
            except psutil.NoSuchProcess:
                pass
            peak = max(total, peak)
            time.sleep(0.2)
        if proc.returncode:
            raise SystemExit(proc.returncode)
    metrics = json.loads(path.read_text())
    metrics["driver_tree_peak_rss_bytes"] = peak
    path.write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    measure(sys.argv[1:])
