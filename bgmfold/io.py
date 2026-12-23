"""Small local result I/O helpers. No platform service or Git dependency."""

import csv
import json
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".partial.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def bundle_reports(output):
    output = Path(output)
    return archive_run_records(
        output / "analysis_bundle.zip",
        {name: output / name for name in ("reports", "logs", "configs")},
    )


def archive_run_records(target, inputs):
    """Build a ZIP locally before publishing to a mounted object store."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + f".partial.{os.getpid()}")
    try:
        with NamedTemporaryFile(suffix=".zip") as local:
            with ZipFile(local, "w", ZIP_DEFLATED) as archive:
                for label, source in inputs.items():
                    source = Path(source)
                    if source.is_file():
                        archive.write(source, label)
                    else:
                        for file in sorted(source.rglob("*")):
                            if (
                                file.is_file()
                                and ".partial" not in file.name
                                and file.suffix != ".pt"
                            ):
                                archive.write(
                                    file, Path(label) / file.relative_to(source)
                                )
            local.flush()
            shutil.copyfile(local.name, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target
