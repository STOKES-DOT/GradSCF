"""Enforce wall time and process-group RSS limits for a Linux Slurm step."""

import argparse
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import time


def rss_group(pid):
    total = 0
    for process in Path("/proc").iterdir():
        if not process.name.isdigit():
            continue
        try:
            stat = (process / "stat").read_text().split(") ", 1)[1].split()
            if int(stat[2]) == pid:
                total += int(stat[21]) * os.sysconf("SC_PAGE_SIZE")
        except (OSError, IndexError, ValueError):
            # Processes can exit or become unreadable during enumeration.
            continue
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument("--rss-bytes", type=int, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.seconds <= 0 or args.rss_bytes <= 0:
        parser.error("Provide a command and positive time and RSS limits.")
    if args.output.exists():
        parser.error("Raw process records are immutable.")

    start, peak, status = time.monotonic(), 0, "ok"
    child = subprocess.Popen(command, start_new_session=True)
    while child.poll() is None:
        peak = max(peak, rss_group(child.pid))
        if time.monotonic() - start > args.seconds:
            status = "timeout"
        elif peak > args.rss_bytes:
            status = "rss_guard"
        if status != "ok":
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
            break
        time.sleep(0.2)
    code = child.wait()
    if status == "ok" and code:
        status = "error"
    record = dict(
        command=command, status=status, returncode=code,
        wall_seconds=time.monotonic() - start, timeout_seconds=args.seconds,
        rss_limit_bytes=args.rss_bytes, sampled_group_rss_peak_bytes=peak,
        sample_seconds=0.2,
        child_ru_maxrss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024,
    )
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)
    return {"timeout": 124, "rss_guard": 137}.get(status, code)


if __name__ == "__main__":
    raise SystemExit(main())
