"""Compare the CPU encoder returned by Transformers with the original GB.RNA shards."""

from pathlib import Path
from zipfile import is_zipfile

import torch


def _equal_values(loaded, source):
    # Compare in the dtype used by the loader, in bounded chunks. No tolerance.
    a, b = loaded.detach().reshape(-1), source.reshape(-1)
    return all(torch.equal(x, y.to(dtype=x.dtype))
               for x, y in zip(a.split(1 << 20), b.split(1 << 20)))


@torch.no_grad()
def verify_loaded_encoder(model, plan):
    params = dict(model.named_parameters())
    if not params or any(p.device.type != "cpu" for p in params.values()):
        raise RuntimeError("GB.RNA shard check requires a materialized CPU encoder")
    buffers = set(dict(model.named_buffers()))
    root, index = Path(plan["source"]), plan["weight_map"]
    seen_keys, seen_params = set(), set()
    issues = []
    matched = skipped = converted = 0

    def scan(path, keys, get_tensor):
        nonlocal matched, skipped, converted
        relative = path.relative_to(root).as_posix()
        for key in keys:
            if key in seen_keys:
                issues.append(f"{relative}: duplicate tensor {key}")
                continue
            seen_keys.add(key)
            if index is not None and index.get(key) != relative:
                issues.append(f"{relative}: {key} does not match the shard index")
                continue
            name = key.removeprefix("bert.")
            if name not in params:
                if (key.startswith("cls.") or name in buffers
                        or (getattr(model, "pooler", None) is None and name.startswith("pooler."))):
                    skipped += 1
                else:
                    issues.append(f"{relative}: unexpected non-encoder entry {key}")
                continue
            if name in seen_params:
                issues.append(f"{relative}: multiple entries for encoder parameter {name}")
                continue
            seen_params.add(name)
            value = get_tensor(key)
            actual = params[name]
            if not torch.is_tensor(value) or value.shape != actual.shape:
                issues.append(f"{relative}: {key} shape/type differs; expected {tuple(actual.shape)}")
                continue
            if value.dtype != actual.dtype and not (value.is_floating_point() and actual.is_floating_point()):
                issues.append(f"{relative}: {key} dtype differs ({value.dtype} vs {actual.dtype})")
                continue
            if not _equal_values(actual, value):
                issues.append(f"{relative}: {key} values differ ({value.dtype} vs {actual.dtype})")
                continue
            matched += 1
            converted += int(value.dtype != actual.dtype)

    for i, filename in enumerate(plan["files"], 1):
        path = Path(filename)
        print(f"[GB.RNA shard check] Comparing {i}/{len(plan['files'])}: {path.name}", flush=True)
        if path.suffix == ".safetensors":
            from safetensors import safe_open
            with safe_open(str(path), framework="pt", device="cpu") as shard:
                scan(path, shard.keys(), shard.get_tensor)
        else:
            # Zip-format torch archives can be mapped instead of copying the full shard into RAM.
            shard = torch.load(path, map_location="cpu", weights_only=True, mmap=is_zipfile(path))
            if not isinstance(shard, dict):
                raise RuntimeError(f"GB.RNA shard check: expected a flat state dict in {path}")
            scan(path, shard.keys(), shard.__getitem__)
            del shard

    if index is not None:
        issues.extend(f"missing indexed entry: {key}" for key in sorted(set(index) - seen_keys))
    issues.extend(f"missing encoder parameter: {name}" for name in sorted(set(params) - seen_params))
    if issues or matched != len(params):
        details = "\n".join(issues[:20])
        raise RuntimeError(f"GB.RNA shard check FAILED ({matched}/{len(params)} matched; "
                           f"{len(issues)} issues):\n{details}")
    print(f"[GB.RNA shard check] PASS matched={matched}/{len(params)} "
          f"cast_to_loaded_dtype={converted} skipped_entries={skipped}", flush=True)
