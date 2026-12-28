"""Collect the four P2 TS0 runs and the bpRNA-new run, publishing the small ZIP before weights."""
import argparse
import csv
import io
import importlib.metadata
import json
import re
import tempfile
from pathlib import Path
from zipfile import ZipFile

from backup_archiveii import PROJECT, publish, write_entry

ROLES = ("1d_only", "2d_only", "concat_mlp", "full", "bprna_new_tr1")
STAGE = "tr0_100_tr1_40"
RECORDS = "P2_TS0_bpRNAnew_5runs.zip"


def add_run(out, src, role, state):
    if role == "bprna_new_tr1":
        dataset, total, count = "bprna-new-test", 40, 5401
    else:
        dataset, total, count = "bprna-spot0-test", 100, 1305
    with ZipFile(src / f"{role}.zip") as z:
        best = json.loads(z.read("logs/best_test.json"))
        history = json.loads(z.read("logs/evaluations.json"))
        steps = z.read("tensorboard/epoch_metrics.jsonl").splitlines()
        epochs = list(range(5, total + 1, 5))
        if ([json.loads(x)["epoch"] for x in steps if x.strip()] != list(range(1, total + 1))
                or [e["epoch"] for e in history] != epochs
                or json.loads(state)["checkpoint_epoch"] + 1 != total):
            raise ValueError(f"{role}: incomplete training or evaluations")
        selected = best["best_epoch"]
        rows = best["per_rna"]
        scores = best["metrics"]
        if (best["dataset"] != dataset or selected not in epochs
                or any(e["dataset"] != dataset for e in history)
                or best["vl0_f1"] != max(e["vl0_f1"] for e in history)
                or history[selected // 5 - 1]["f1"] != scores["f1"]
                or len(rows) != count or len({x["id"] for x in rows}) != count
                or any(not isinstance(x.get("pairs_0based"), list) for x in rows)):
            raise ValueError(f"{role}: check VL0 selection or {dataset} predictions")
        if not any(f.filename.startswith("tensorboard/events.out.tfevents.") and f.file_size
                   for f in z.infolist()):
            raise ValueError(f"{role}: missing TensorBoard events")
        for epoch in epochs:
            if not z.getinfo(f"tensorboard/val_scan_epoch_{epoch:04d}.csv").file_size:
                raise ValueError(f"{role}: empty VL0 scan at epoch {epoch}")
        for name in ("config.yaml", "logs/train.log"):
            if not z.getinfo(name).file_size:
                raise ValueError(f"{role}: empty {name}")
        for f in sorted(z.infolist(), key=lambda x: x.filename):
            name = f.filename
            if f.is_dir() or name.endswith(".pt") or ".." in Path(name).parts:
                continue
            if name == "config.yaml" or name.startswith(("logs/", "tensorboard/")):
                write_entry(out, f"{role}/{name}", z.read(f))
        write_entry(out, f"{role}/training_state.json", state)
    print(f"{role}: selected={selected} {dataset}={len(rows)} F1={scores['f1']:.6f}", flush=True)


def backup(run, mount, root):
    src = mount / "output" / run / STAGE
    weights = mount / "save_checkpoint" / run / STAGE
    target = mount / "output" / "BGMFold_P2_5runs" / run
    status = json.loads((src / "training_status.json").read_text())
    status["models"] = {r: status["models"][r] for r in ROLES}
    if any(m["status"] != "completed" for m in status["models"].values()):
        raise ValueError("Not all five P2 runs have completed")
    folders = sorted((root / run).glob(STAGE + ".*"))
    print(f"OUTPUT={target}", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        record = Path(tmp) / RECORDS
        with ZipFile(record, "w") as z:
            write_entry(z, "training_status.json", json.dumps(status, indent=2))
            for role in ROLES:
                state = (weights / role / "training_state.json").read_bytes()
                add_run(z, src, role, state)
            for name in ("bprna_p2.csv", "evaluations.csv"):
                with (src / name).open(newline="") as file:
                    reader = csv.DictReader(file)
                    table = io.StringIO()
                    writer = csv.DictWriter(table, fieldnames=reader.fieldnames)
                    writer.writeheader()
                    writer.writerows(row for row in reader if row["run"] in ROLES)
                    write_entry(z, name, table.getvalue())
            for split in ("bprna-spot0/train", "bprna-spot0/validation", "bprna-spot0/test",
                          "bprna-tr1-depfold/train", "bprna-new/test"):
                key = f"data/{split}.parquet"
                write_entry(z, key, (PROJECT / key).read_bytes())
            versions = {}
            for name in ("torch", "tensorboard", "transformers", "pyarrow", "numpy", "pyyaml"):
                try:
                    versions[name] = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    versions[name] = None
            write_entry(z, "environment_at_export.json", json.dumps(versions, indent=2))
            for pattern in ("bgmfold/**/*.py", "scripts/train_bprna_*.sh", "requirements.txt"):
                for path in sorted(PROJECT.glob(pattern)):
                    write_entry(z, f"code_at_export/{path.relative_to(PROJECT)}", path.read_bytes())
            for folder in folders:
                for name in ("cards.json", "exit_code"):
                    if (folder / name).is_file():
                        write_entry(z, f"{folder.name}/{name}", (folder / name).read_bytes())
        with ZipFile(record) as z:
            if z.testzip() is not None:
                raise IOError("ZIP CRC check failed")
        checks = [f"{publish(record, target / RECORDS)}  {RECORDS}"]
        print(f"RESULTS_OK {target / RECORDS}", flush=True)
        for i, role in enumerate(ROLES, 1):
            key = f"checkpoints/{role}/best.pt"
            source = weights / role / "best.pt"
            if len(folders) == 1:
                local = folders[0] / "training" / role / "checkpoints/best.pt"
                if local.is_file() and local.stat().st_size == source.stat().st_size:
                    source = local
            if not source.stat().st_size:
                raise ValueError(f"Empty checkpoint: {source}")
            print(f"[{i}/{len(ROLES)}] Copying and verifying {key}", flush=True)
            checks.append(f"{publish(source, target / key)}  {key}")
        receipt = Path(tmp) / "SHA256SUMS"
        receipt.write_text("\n".join(checks) + "\n")
        publish(receipt, target / receipt.name)
    print(f"BACKUP_OK {len(ROLES)} best.pt and records verified: {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    args = parser.parse_args()
    if not re.fullmatch(r"bgmfold_p2_\d{8}_\d{6}", args.run):
        parser.error("Expected bgmfold_p2_YYYYMMDD_HHMMSS")
    backup(args.run, Path("/primus_oss"), Path("/tmp/bgmfold_p2"))
