"""Stop only the explicitly named, current Linux fusion A/B suite via its supervisor."""
import os
import re
import signal
import sys
import time
from pathlib import Path

ROOT = Path("/tmp/bgmfold_fusion_ab")


def matches(argv, training):
    prefix = ["-m", "bgmfold.training.run", "--experiment", "fusion_ab"]
    if argv[1:5] != prefix or argv.count("--output") != 1:
        return False
    i = argv.index("--output") + 1
    return i < len(argv) and Path(argv[i]).resolve() == training.resolve()


def supervisors(training):
    found = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            argv = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
        except (ProcessLookupError, FileNotFoundError, PermissionError):
            continue
        if matches(argv, training):
            found.append(int(proc.name))
    return found


def stop(run):
    if not re.fullmatch(r"bgmfold_fusion_ab7?_\d{8}_\d{6}", run):
        raise SystemExit("Expected a timestamped BGMFold fusion A/B run")
    if run != (ROOT / "latest").read_text().strip():
        raise SystemExit("Fusion run changed. Refusing to stop another run.")
    folder = ROOT / run
    training = folder / "training"
    pids = supervisors(training)
    if not pids and (folder / "launcher.exit").is_file():
        print(f"{run} already exited")
        return
    if len(pids) != 1:
        raise SystemExit(f"Cannot uniquely identify {run} supervisor: {pids}. Nothing stopped.")
    for role in sorted(training.glob("*/checkpoints")):
        saved = sorted(p.name for p in role.glob("*.pt"))
        print(role.parent.name, "local weights:", saved)
    print("Published weights:", Path("/primus_oss/save_checkpoint") / run)
    pid = pids[0]
    print(f"Stopping {run} supervisor PID {pid}. Unsaved progress will be lost.", flush=True)
    os.kill(pid, signal.SIGTERM)
    for _ in range(90):
        if pid not in supervisors(training):
            print("Fusion supervisor exited.")
            return
        time.sleep(1)
    raise SystemExit("Fusion supervisor still present. No forced kill attempted.")


if __name__ == "__main__":
    stop(sys.argv[1])
