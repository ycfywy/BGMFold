"""Snapshot the latest live P2 logs in a local ZIP, then copy to output and project OSS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from time import strftime, gmtime
from zipfile import ZipFile, ZIP_DEFLATED

OSS = "oss://medical-aigc-agent/ycf/code/symfold/outputs/p2/"


def snapshot(folder, summary):
    run = folder.parent.name
    if not re.fullmatch(r"bgmfold_p2_\d{8}_\d{6}", run):
        raise ValueError(f"Unexpected P2 run: {run}")
    training = folder / "training"
    status = training / "training_status.json"
    if not status.is_file():
        raise FileNotFoundError(f"Missing training status. Check {folder}/launcher.log")
    models = json.loads(status.read_text())["models"]
    if not models:
        raise ValueError("No P2 jobs found")
    stamp = strftime("%Y%m%dT%H%M%SZ", gmtime())
    target = folder / f"{run}_snapshot_{stamp}_{os.getpid()}.zip"
    with ZipFile(target, "x", ZIP_DEFLATED, compresslevel=3) as z:
        def add(path, label):
            if path.is_file() and not path.is_symlink() and ".partial" not in path.name:
                z.write(path, label)
        for name in ("launcher.log", "cards.json", "exit_code", "training/training_status.json"):
            add(folder / name, name)
        for role in models:
            if not re.fullmatch(r"[a-z0-9_]+", role):
                raise ValueError(f"Unexpected job name: {role}")
            src = training / role
            for pattern in ("logs/*.log", "logs/*.json", "logs/*.csv", "configs/*.yaml",
                            "resolved_config.yaml", "checkpoints/training_state.json"):
                for path in sorted(src.glob(pattern)):
                    add(path, path.relative_to(folder))
            tb = summary / run / role / "tensorboard"
            for pattern in ("events.out.tfevents.*", "epoch_metrics.jsonl", "val_scan_epoch_*.csv"):
                for path in sorted(tb.glob(pattern)):
                    add(path, f"tensorboard/{role}/{path.name}")
            print(role, "evaluations" if (src / "logs/evaluations.json").exists() else "no evaluations yet")
    with ZipFile(target) as z:
        bad = z.testzip()
        if bad:
            raise IOError(f"ZIP integrity failure: {bad}")
    return target


def publish(path):
    env = os.environ.copy()
    if env.get("ACCESS_KEY") and env.get("ACCESS_SECRET"):
        env["OSS_ACCESS_KEY_ID"] = env["ACCESS_KEY"]
        env["OSS_ACCESS_KEY_SECRET"] = env["ACCESS_SECRET"]
    url = OSS + path.name
    rc = subprocess.run(["ossutil", "cp", str(path), url, "-f", "-e",
                         "oss-cn-hangzhou.aliyuncs.com", "--region", "cn-hangzhou"], env=env).returncode
    if rc:
        raise SystemExit(f"OSS upload failed (exit {rc}). Local copy: {path}")
    print(f"UPLOADED={url}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload", action="store_true", help="Also publish to the project outputs/p2/ prefix")
    args = parser.parse_args()
    latest = Path("/tmp/bgmfold_p2/latest")
    if not latest.is_file():
        raise SystemExit(f"Missing {latest}. Run inside the P2 training container.")
    folder = Path(latest.read_text().strip())
    path = snapshot(folder, Path("/primus_oss/summary"))
    print(f"LOCAL={path} SIZE={path.stat().st_size} SHA256={hashlib.sha256(path.read_bytes()).hexdigest()}")
    output = Path("/primus_oss/output")
    if output.is_dir():
        try:
            shutil.copyfile(path, output / path.name)
            print(f"OUTPUT={output / path.name}")
        except OSError as exc:
            print(f"Output mount copy failed: {exc}")
    if args.upload:
        publish(path)


if __name__ == "__main__":
    main()
