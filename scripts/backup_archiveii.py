"""Export eight completed ArchiveII folds or merge their backup with a later 5S run."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

PROJECT = Path(__file__).resolve().parents[1]
RECORDS = "archiveii_10epoch_8families.zip"
NINE = "archiveii_10epoch_9families.zip"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def publish(source, destination):
    """Write sequentially to the mount. Reuse only byte-identical files on retry."""
    expected = sha256(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        partial = destination.with_name(destination.name + ".partial")
        with source.open("rb") as src, partial.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=8 << 20)
        if partial.stat().st_size != source.stat().st_size:
            raise IOError(f"Incomplete copy: {partial}")
        os.replace(partial, destination)
    if sha256(destination) != expected:
        raise IOError(f"Checksum mismatch. Inspect existing file: {destination}")
    print(f"Verified {destination}  SHA256={expected}", flush=True)
    return expected


def write_entry(z, name, data):
    # Fixed ZIP metadata makes an interrupted export reproducible on retry.
    info = ZipInfo(name)
    info.compress_type = ZIP_DEFLATED
    z.writestr(info, data)


def add_file(z, name, path):
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"Missing or empty file: {path}")
    write_entry(z, name, path.read_bytes())


def add_family(z, folder, tensorboard, fam, n):
    role = folder / "training" / fam
    logs = role / "logs"
    tb = tensorboard / fam / "tensorboard"
    for split in ("train", "val", "test"):
        add_file(z, f"data/{fam}/{split}.parquet", folder / "data" / fam / f"{split}.parquet")
    add_file(z, f"configs/{fam}/training.yaml", role / "configs/training.yaml")
    add_file(z, f"configs/{fam}/resolved_config.yaml", role / "resolved_config.yaml")
    add_file(z, f"logs/{fam}/training_state.json", role / "checkpoints/training_state.json")
    for name in ("launcher.log", "train.log", "history.json"):
        add_file(z, f"logs/{fam}/{name}", logs / name)
    events = sorted(tb.glob("events.out.tfevents.*"))
    if not events:
        raise ValueError(f"{fam}: missing TensorBoard events")
    for path in events + sorted(tb.glob("val_scan_epoch_*.csv")):
        add_file(z, f"tensorboard/{fam}/{path.name}", path)
    for name in ("epoch_metrics.jsonl", "final_best_model.json"):
        add_file(z, f"tensorboard/{fam}/{name}", tb / name)

    def score(name):
        raw = (logs / name).read_bytes()
        result = json.loads(raw)
        if result["n_test"] != n or len(result["per_rna"]) != n:
            raise ValueError(f"{fam}/{name}: expected {n} test RNAs")
        write_entry(z, f"results/{fam}/{name}", raw)
        return result

    final = score("archiveii_result.json")
    if not 1 <= final["best_epoch"] <= 10:
        raise ValueError(f"{fam}: invalid selected epoch")
    for epoch in range(1, 11):
        test = score(f"archiveii_test_epoch_{epoch:04d}.json")
        name = f"threshold_scan_epoch_{epoch:04d}.json"
        raw = (logs / name).read_bytes()
        scan = json.loads(raw)
        if (test["epoch"] != epoch or scan["epoch"] != epoch
                or scan["selected_threshold"] != test["validation_selected_threshold"]
                or len(scan["results"]["mean_f1"]) != 110):
            raise ValueError(f"{fam}: incomplete evaluation at epoch {epoch}")
        write_entry(z, f"results/{fam}/{name}", raw)
    return dict(family=fam, n_test=n, best_epoch=final["best_epoch"],
                best_exact_f1=final["metrics"]["exact_f1"],
                best_shift_f1=final["metrics"]["relaxed_f1"],
                epoch10_exact_f1=test["metrics"]["exact_f1"],
                epoch10_shift_f1=test["metrics"]["relaxed_f1"])


def copy_eight(z, out, families):
    """Read the original export without requiring its training container."""
    checks = {name: digest for digest, name in (
        line.split("  ", 1) for line in (out / "SHA256SUMS").read_text().splitlines()
    )}
    keys = [RECORDS] + [f"checkpoints/{fam}/best.pt" for fam in families]
    for key in keys:
        print(f"Checking existing {key}", flush=True)
        if sha256(out / key) != checks[key]:
            raise IOError(f"Checksum mismatch: {out / key}")
    with ZipFile(out / RECORDS) as old:
        manifest = json.loads(old.read("manifest.json"))
        rows = list(csv.DictReader(io.StringIO(old.read("summary.csv").decode())))
        if (manifest["run"] != out.name or manifest["folds"] != families
                or manifest["epochs"] != 10 or len(rows) != 8
                or {r["family"]: int(r["n_test"]) for r in rows} != families):
            raise ValueError("Unexpected eight-fold backup or summary")
        for name in old.namelist():
            if name not in ("manifest.json", "summary.csv"):
                write_entry(z, name, old.read(name))
    return rows, [f"{checks[key]}  {key}" for key in keys[1:]]


def backup(folder, mount, counts, merge_5s=None):
    families = {k: v for k, v in counts.items() if k != "5s"}
    if len(families) != 8 or (not merge_5s and not (folder / "launcher.exit").is_file()):
        raise ValueError("Expected a stopped ArchiveII run with eight non-5S folds")
    run = folder.name
    out = mount / "output" / "BGMFold_ArchiveII_10epoch" / run
    new = families
    records, receipt_name = RECORDS, "SHA256SUMS"
    manifest = dict(run=run, folds=families, epochs=10, weights="checkpoints/<family>/best.pt")
    if merge_5s:
        folder = folder.parent / merge_5s
        if (folder / "launcher.exit").read_text().strip() != "0":
            raise ValueError("5S training did not exit successfully")
        state = json.loads((folder / "training/training_status.json").read_text())
        if (state["status"] != "completed" or set(state["models"]) != {"5s"}
                or state["models"]["5s"]["status"] != "completed"):
            raise ValueError("Expected a completed single-family 5S run")
        new = {"5s": counts["5s"]}
        records, receipt_name = NINE, "SHA256SUMS_9families"
        manifest.update(folds=counts, run_5s=merge_5s)
    summary = mount / "summary" / folder.name
    print(f"Output: {out}", flush=True)
    with tempfile.TemporaryDirectory(dir=folder.parent) as temp:
        archive = Path(temp) / records
        with ZipFile(archive, "w") as z:
            rows, checks = copy_eight(z, out, families) if merge_5s else ([], [])
            rows.extend(add_family(z, folder, summary, f, n) for f, n in new.items())
            table = io.StringIO()
            writer = csv.DictWriter(table, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            write_entry(z, "summary.csv", table.getvalue())
            write_entry(z, "manifest.json", json.dumps(manifest, indent=2))
            prefix = "code/5s/" if merge_5s else "code/"
            for path in sorted(PROJECT.glob("bgmfold/**/*.py")):
                if not path.is_symlink():
                    write_entry(z, prefix + path.relative_to(PROJECT).as_posix(), path.read_bytes())
            for name in ("configs/train_rnastralign_multitask.yaml", "scripts/train_archiveii.sh",
                         "requirements.txt"):
                add_file(z, prefix + name, PROJECT / name)
        with ZipFile(archive) as z:
            bad = z.testzip()
            if bad:
                raise IOError(f"ZIP CRC failed: {bad}")
        digest = publish(archive, out / records)
        total = len(rows)
        print(f"RESULTS_OK folds={total} epochs={total*10} final_RNAs={sum(manifest['folds'].values())}", flush=True)
        checks.insert(0, f"{digest}  {records}")
        for i, fam in enumerate(new, 1):
            key = f"checkpoints/{fam}/best.pt"
            local = folder / "training" / fam / "checkpoints/best.pt"
            stored = mount / "save_checkpoint" / folder.name / fam / "best.pt"
            source = local if local.is_file() else stored
            if not source.stat().st_size:
                raise ValueError(f"Empty checkpoint: {source}")
            print(f"[{i}/{len(new)}] Copying and verifying {key}", flush=True)
            digest = publish(source, out / key)
            checks.append(f"{digest}  {key}")
        receipt = Path(temp) / receipt_name
        receipt.write_text("\n".join(checks) + "\n")
        publish(receipt, out / receipt.name)
        print(f"BACKUP_OK folds={total} best.pt={total} SHA256=verified path={out}", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--completed-eight", action="store_true",
                        help="Export only the eight completed non-5S families and their best.pt")
    mode.add_argument("--merge-5s", metavar="RUN_5S", help="Add a completed 5S run to the existing eight-fold export")
    args = parser.parse_args()
    if not args.run.startswith("bgmfold_archiveii_10e_") or Path(args.run).name != args.run:
        parser.error("Pass the 10-epoch run name, not a path")
    if args.merge_5s is not None and (not args.merge_5s.startswith("bgmfold_archiveii_10e_5s_")
                                      or Path(args.merge_5s).name != args.merge_5s):
        parser.error("Expected a bgmfold_archiveii_10e_5s_* run name")
    mount = Path("/primus_oss")
    if not (os.path.ismount(mount) or os.path.ismount(mount / "output")):
        parser.error("Missing /primus_oss or /primus_oss/output mount")
    sys.path.insert(0, str(PROJECT))
    from bgmfold.data.archiveii import FOLD_TEST_COUNTS
    backup(Path("/tmp/bgmfold_archiveii") / args.run, mount, FOLD_TEST_COUNTS, args.merge_5s)
