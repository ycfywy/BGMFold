"""Convert the official ArchiveII family folds from CT to BGMFold parquet."""

from __future__ import annotations

import argparse
from pathlib import Path
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.parquet as pq

from bgmfold.data.dotbracket import BRACKET_PAIRS

# The last fold can start as soon as a GPU is free.
FOLD_TEST_COUNTS = {
    "srp": 918, "23s": 15, "telomerase": 35, "16s": 67, "grp1": 74,
    "RNaseP": 454, "tmRNA": 462, "tRNA": 557, "5s": 1283,
}
SPLITS = {"train": "train", "val": "valid", "test": "test"}
ARCHIVE_TOTAL = sum(FOLD_TEST_COUNTS.values())


def parse_ct(handle, name):
    length = int(handle.readline().split()[0])
    rows = [handle.readline().decode("ascii").split() for _ in range(length)]
    sequence = "".join(row[1] for row in rows).upper().replace("T", "U")
    arcs = [(int(row[0]) - 1, int(row[4]) - 1) for row in rows]
    if length > 512 or [i for i, _ in arcs] != list(range(length)):
        raise ValueError(f"Unexpected CT length or positions: {name}")
    if any(j != -1 and (j < 0 or j >= length or j == i or arcs[j][1] != i)
           for i, j in arcs):
        raise ValueError(f"Invalid or asymmetric CT pair: {name}")
    structure = ["."] * length
    levels = []
    for left, right in arcs:
        if left >= right:
            continue
        for tier, previous in enumerate(levels):
            if all(not (i < left < j < right) for i, j in previous):
                break
        else:
            tier = len(levels)
            levels.append([])
        levels[tier].append((left, right))
        structure[left], structure[right] = BRACKET_PAIRS[tier]
    return {
        "id": Path(name).stem,
        "sequence": sequence,
        "secondary_structure": "".join(structure),
    }


def prepare_folds(source, output):
    with ZipFile(source) as archive:
        names = set(archive.namelist())
        records = {}
        for family, count in FOLD_TEST_COUNTS.items():
            fold = {}
            for split, source_split in SPLITS.items():
                prefix = f"rna_ss_data/archiveII/{family}/{source_split}/"
                files = sorted(name for name in names if name.startswith(prefix)
                               and name.endswith(".ct"))
                rows = []
                for name in files:
                    with archive.open(name) as ct:
                        rows.append(parse_ct(ct, name))
                fold[split] = rows
            if (not all(fold.values()) or len(fold["test"]) != count
                    or sum(map(len, fold.values())) != ARCHIVE_TOTAL):
                raise ValueError(f"Unexpected official ArchiveII split sizes: {family}")
            for split, rows in fold.items():
                records[family, split] = rows
    for (family, split), rows in records.items():
        target = output / family / f"{split}.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".parquet.tmp")
        pq.write_table(pa.Table.from_pylist(rows), temporary)
        temporary.replace(target)
    return {family: {split: len(records[family, split]) for split in SPLITS}
            for family in FOLD_TEST_COUNTS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for fold, counts in prepare_folds(args.zip, args.output).items():
        print(f"{fold}: {counts}")
