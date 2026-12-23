"""Analyze partner ranks and stem recovery in frozen RNA encoders."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import traceback

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
from bgmfold.attention_structure_metrics import (
    prepare_structure,
    layer_metrics,
    DEFAULT_STEM_MIN_SEPARATION,
    normalize_stem_coverage_levels,
    stem_metric_name,
)
from bgmfold.data.dotbracket import dotbracket_to_contact_map, BRACKET_PAIRS
from bgmfold.io import archive_run_records


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_encoder(kind, source, config_path, device, precision):
    """Read a local model DIRECTORY shard by shard; require full encoder coverage."""
    import torch
    from bgmfold.gbrna_weight_directory import directory_plan
    from bgmfold.vendor.rnabert.configuration_rnabert import RNABertConfig
    from bgmfold.vendor.rnabert.modeling_rnabert import RNABertModel
    from bgmfold.vendor.rnabert.tokenization_rnabert import RNABertTokenizer

    plan = directory_plan(source, config_path)
    print(
        f"[{kind}] config={plan['config']}; config_fallback={plan['config_fallback']}",
        flush=True,
    )
    config = RNABertConfig.from_pretrained(
        str(Path(plan["config"]).parent), local_files_only=True
    )
    model = RNABertModel(config, add_pooling_layer=False)
    expected = set(model.state_dict())
    loaded, all_keys, skipped, weight_files = set(), set(), [], []
    for filename in plan["files"]:
        path = Path(filename)
        print(f"[{kind}] loading shard {path.name}", flush=True)
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            shard = load_file(str(path), device="cpu")
        else:
            shard = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(shard, dict):
            raise ValueError(f"Expected flat tensor dictionary: {path}")
        selected = {}
        for key, value in shard.items():
            if key in all_keys:
                raise ValueError(f"Duplicate tensor across shards: {key}")
            all_keys.add(key)
            if plan["weight_map"] is not None and plan["weight_map"].get(key) != str(
                path.relative_to(Path(plan["source"]))
            ):
                raise ValueError(f"Tensor disagrees with shard index: {key}")
            if not torch.is_tensor(value):
                raise ValueError(f"Non-tensor weight entry: {key}")
            encoder_key = key.removeprefix("bert.")
            if encoder_key in expected:
                if encoder_key in loaded:
                    raise ValueError(
                        f"Duplicate encoder tensor after prefix removal: {key}"
                    )
                selected[encoder_key] = value
                loaded.add(encoder_key)
            elif key.startswith("cls."):
                skipped.append(
                    key
                )  # MLM head is explicitly outside these attention diagnostics.
            else:
                raise ValueError(f"Unrecognized model tensor: {key}")
        # Each call is partial only because the file is sharded. Shapes are checked
        # here; full missing/unexpected coverage is enforced across ALL shards below.
        result = model.load_state_dict(selected, strict=False)
        if result.unexpected_keys:
            raise ValueError(f"Unexpected encoder tensors: {result.unexpected_keys}")
        weight_files.append(
            dict(name=path.name, size=path.stat().st_size, sha256=digest_file(path))
        )
        del selected, shard
        gc.collect()
    if loaded != expected:
        raise ValueError(f"Incomplete encoder: missing {sorted(expected - loaded)}")
    if plan["weight_map"] is not None and all_keys != set(plan["weight_map"]):
        raise ValueError("Actual shard tensor keys do not match weight index")
    audit = dict(
        kind=kind,
        source=plan["source"],
        config=plan["config"],
        config_fallback=plan["config_fallback"],
        config_sha256=digest_file(plan["config"]),
        index=plan["index"],
        index_sha256=digest_file(plan["index"]) if plan["index"] else None,
        strict_encoder_load=True,
        encoder_tensors=len(loaded),
        skipped_mlm_tensors=skipped,
        weight_files=weight_files,
    )
    audit.update(
        n_layers=model.config.num_hidden_layers,
        n_heads=model.config.num_attention_heads,
    )
    model.requires_grad_(False)
    model.to(dtype=torch.bfloat16 if precision == "bfloat16" else torch.float32)
    model.to(device).eval()
    tokenizer = RNABertTokenizer(
        str(Path(__file__).resolve().parents[1] / "vendor/rnabert/vocab.txt"),
        version="v2",
    )
    return model, tokenizer, audit


def rnaernie_input_policy(source):
    """Read capacity without torch, downloading weights, or extending positions."""
    source = Path(source).expanduser().resolve()
    config = json.loads((source / "config.json").read_text())
    tokenizer = json.loads((source / "tokenizer_config.json").read_text())
    if config.get("model_type") != "rnaernie":
        raise ValueError("Expected RNAErnie model_type=rnaernie")
    if tokenizer.get("nmers", 1) != 1 or tokenizer.get("codon", False):
        raise ValueError("RNAErnie analysis requires single-nucleotide tokenization")
    if tokenizer.get("padding_side", "right") != "right":
        raise ValueError("RNAErnie analysis requires right padding")
    capacity = int(config["max_position_embeddings"])
    tokenizer_capacity = int(tokenizer.get("model_max_length", capacity))
    max_tokens = min(capacity, tokenizer_capacity)
    if max_tokens < 5:
        raise ValueError("Invalid RNAErnie token capacity")
    return dict(
        max_tokens=max_tokens,
        special_tokens=2,
        max_rna_length=max_tokens - 2,
        truncation=False,
        checkpoint="multimolecule/rnaernie",
        implementation="MultiMolecule conversion",
        metadata_sha256={
            name: digest_file(source / name)
            for name in ("config.json", "tokenizer_config.json")
        },
    )


def load_multimolecule_encoder(source, device, precision, family):
    """HF-style RNA encoders share loading/reporting but keep their own config."""
    import torch
    import multimolecule  # noqa: F401 -- registers RNA-FM with AutoModel
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    source = Path(source).expanduser().resolve()
    config = AutoConfig.from_pretrained(str(source), local_files_only=True)
    label = {"rnafm": "RNA-FM", "rinalmo": "RiNALMo", "rnaernie": "RNAErnie"}[family]
    if config.model_type != family:
        raise ValueError(
            f"Expected {label} pretrained directory, got {config.model_type}: {source}"
        )
    tokenizer = AutoTokenizer.from_pretrained(str(source), local_files_only=True)
    if family == "rnaernie":
        if (
            tokenizer.padding_side != "right"
            or tokenizer.num_special_tokens_to_add(pair=False) != 2
        ):
            raise ValueError(
                "RNAErnie tokenizer must use right padding and two boundary tokens"
            )
    model, loading = AutoModel.from_pretrained(
        str(source),
        config=config,
        local_files_only=True,
        attn_implementation="eager",
        add_pooling_layer=False,
        output_loading_info=True,
    )
    # An original pretraining checkpoint can contain a discarded MLM head, but
    # every encoder tensor must load; never analyze randomly initialized layers.
    if any(
        loading.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"{label} encoder did not load completely: {loading}")
    model.requires_grad_(False)
    model.to(dtype=torch.bfloat16 if precision == "bfloat16" else torch.float32)
    model.to(device).eval()
    # Transformers versions return list or set values here. Store stable JSON
    # lists so a successful load cannot fail during report writing/resuming.
    loading_info = {
        key: sorted(value) if isinstance(value, set) else value
        for key, value in loading.items()
    }
    audit = dict(
        kind=family,
        source=str(source),
        config=str(source / "config.json"),
        strict_encoder_load=True,
        loading_info=loading_info,
        add_pooling_layer=False,
        n_layers=model.config.num_hidden_layers,
        n_heads=model.config.num_attention_heads,
        attention_implementation="eager",
        tokenizer_input="unspaced_RNA",
        parameter_dtype=precision,
    )
    if family == "rnaernie":
        audit["input_policy"] = rnaernie_input_policy(source)
        audit["checkpoint_files_sha256"] = {
            p.name: digest_file(p)
            for p in sorted(source.iterdir())
            if p.is_file() and (p.suffix in (".safetensors", ".bin", ".json", ".txt"))
        }
    return model, tokenizer, audit


def encoder_forward_inputs(model, sequences):
    """GB.RNA uses spaced tokens and a vendor-only layer-selection argument."""
    if model.config.model_type in ("rnafm", "rinalmo", "rnaernie"):
        return list(sequences), {}
    return [" ".join(sequence) for sequence in sequences], dict(
        attention_layer_indices=tuple(range(model.config.num_hidden_layers))
    )


def infer_scores(model, tokenizer, sequences, device, precision):
    """Padded batch forward; return nucleotide-only arrays, one per RNA."""
    import torch

    inputs, model_kwargs = encoder_forward_inputs(model, sequences)
    is_rnaernie = model.config.model_type == "rnaernie"
    token_kwargs = (
        dict(return_special_tokens_mask=True, truncation=False) if is_rnaernie else {}
    )
    encoded = tokenizer(inputs, return_tensors="pt", padding=True, **token_kwargs)
    lengths = [len(sequence) for sequence in sequences]
    if encoded["attention_mask"].sum(dim=1).tolist() != [n + 2 for n in lengths]:
        raise ValueError("Tokenizer must preserve exactly one token per nucleotide")
    if is_rnaernie:
        masks = encoded.pop("special_tokens_mask").tolist()
        ids = encoded["input_ids"].tolist()
        active = encoded["attention_mask"].tolist()
        for n, mask, row, present in zip(lengths, masks, ids, active):
            if (
                present != [1] * (n + 2) + [0] * (len(present) - n - 2)
                or mask[: n + 2] != [1] + [0] * n + [1]
                or row[0] != tokenizer.cls_token_id
                or row[n + 1] != tokenizer.eos_token_id
            ):
                raise ValueError(
                    "RNAErnie nucleotide/boundary token alignment mismatch"
                )
        if max(lengths) + 2 > min(
            model.config.max_position_embeddings, tokenizer.model_max_length
        ):
            raise ValueError(
                "RNAErnie token capacity exceeded; sequences are never truncated"
            )
    encoded = {k: v.to(device) for k, v in encoded.items()}
    with (
        torch.inference_mode(),
        torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=device.startswith("cuda") and precision == "bfloat16",
        ),
    ):
        output = model(
            **encoded, output_attentions=True, return_dict=True, **model_kwargs
        )
        if (
            output.attentions is None
            or len(output.attentions) != model.config.num_hidden_layers
        ):
            raise RuntimeError("All layers must return attention maps")
        if is_rnaernie:
            width = len(ids[0])
            expected = (len(sequences), model.config.num_attention_heads, width, width)
            if any(
                attention is None or tuple(attention.shape) != expected
                for attention in output.attentions
            ):
                raise RuntimeError(
                    f"RNAErnie attention must have [batch, heads, tokens, tokens] shape {expected}"
                )
        # Accumulate head means in float32 without a full float32 heads tensor.
        # Transfer all layers together, rather than synchronizing once per layer.
        means = torch.stack(
            [
                attention.mean(dim=1, dtype=torch.float32)
                for attention in output.attentions
            ]
        )
        raw = means.cpu().numpy()
    return [raw[:, i, 1 : n + 1, 1 : n + 1].copy() for i, n in enumerate(lengths)]


def infer_with_oom_retry(model, tokenizer, batch, device, precision, batch_cap):
    """Yield successful subbatches; retain a smaller cap after CUDA OOM."""
    import torch

    if len(batch) > batch_cap[0]:
        cut = batch_cap[0]
        yield from infer_with_oom_retry(
            model, tokenizer, batch[:cut], device, precision, batch_cap
        )
        yield from infer_with_oom_retry(
            model, tokenizer, batch[cut:], device, precision, batch_cap
        )
        return
    failed = False
    try:
        arrays = infer_scores(
            model, tokenizer, [item[2] for item in batch], device, precision
        )
    except torch.cuda.OutOfMemoryError:
        if len(batch) == 1:
            raise
        failed = True
    if failed:
        # Outside except: release the traceback and failed forward's tensors first.
        gc.collect()
        torch.cuda.empty_cache()
        batch_cap[0] = max(1, len(batch) // 2)
        print(f"CUDA OOM: reducing max batch size to {batch_cap[0]}", flush=True)
        yield from infer_with_oom_retry(
            model, tokenizer, batch, device, precision, batch_cap
        )
    else:
        if len(arrays) != len(batch):
            raise RuntimeError("Batch output count mismatch")
        yield batch, arrays


def validate_structure(structure):
    # The shared historical parser silently ignores unmatched brackets; reject them here.
    opens = {a: b for a, b in BRACKET_PAIRS}
    closes = {b: a for a, b in BRACKET_PAIRS}
    stacks = {a: 0 for a in opens}
    for c in structure:
        if c in opens:
            stacks[c] += 1
        elif c in closes:
            a = closes[c]
            stacks[a] -= 1
            if stacks[a] < 0:
                raise ValueError("Unmatched closing GT bracket")
        elif c not in ".-_:,~":
            raise ValueError(f"Unknown GT symbol: {c}")
    if any(stacks.values()):
        raise ValueError("Unmatched opening GT bracket")


def summarize(rows, bootstrap, seed):
    frame = pd.DataFrame(rows)
    metrics = ("partner_rank",) + tuple(
        sorted(
            (name for name in frame if name.startswith("stem_recovery_")),
            key=lambda name: float(name.removeprefix("stem_recovery_")),
        )
    )
    if "stem_mean_coverage" in frame:
        metrics += ("stem_mean_coverage",)
    summaries = []
    for (version, split, layer), group in frame.groupby(
        ["version", "split", "layer"], sort=False
    ):
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce").to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            lower, upper = None, None
            if len(values) and bootstrap:
                rng = np.random.default_rng(seed)
                means = []
                for start in range(0, bootstrap, 32):
                    idx = rng.integers(
                        len(values), size=(min(32, bootstrap - start), len(values))
                    )
                    means.extend(values[idx].mean(axis=1).tolist())
                lower, upper = map(float, np.quantile(means, [0.025, 0.975]))
            summaries.append(
                dict(
                    version=version,
                    split=split,
                    layer=int(layer),
                    metric=metric,
                    mean=float(values.mean()) if len(values) else None,
                    std=float(values.std(ddof=1)) if len(values) > 1 else None,
                    n_valid=len(values),
                    n_total=len(group),
                    ci95_low=lower,
                    ci95_high=upper,
                )
            )
    return summaries


def analyze_raw_attention(
    raw,
    sequence,
    structure,
    seed,
    min_stem_length=3,
    stem_min_separation=DEFAULT_STEM_MIN_SEPARATION,
    stem_coverage_levels=(1.0,),
):
    """CPU replay with independent partner/stem candidate definitions."""
    raw = np.asarray(raw)
    if raw.ndim != 3 or raw.shape[1:] != (len(sequence), len(sequence)):
        raise ValueError("Raw layer attention shape does not match RNA length")
    if len(structure) != len(sequence) or not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("Invalid structure length or attention values")
    validate_structure(structure)
    st = prepare_structure(
        dotbracket_to_contact_map(structure), min_stem_length, stem_min_separation
    )
    tie_order = np.random.default_rng(seed).permutation(len(st["i"]))
    return [
        layer_metrics(
            (0.5 * (matrix + matrix.T))[st["i"], st["j"]],
            st,
            tie_order,
            stem_coverage_levels,
        )
        for matrix in raw
    ]


def prepare_dataset(args, identity, version):
    """Prepare data/protocol before loading an encoder or allocating GPU memory."""
    frames, data_audit, excluded = {}, {}, []
    input_policy = getattr(args, "input_policy", None)
    for split, filename in [
        ("train", "train.parquet"),
        ("val", "validation.parquet"),
        ("test", "test.parquet"),
    ]:
        path = args.data_dir / filename
        frame = pd.read_parquet(path)[["id", "sequence", "secondary_structure"]]
        if frame.id.astype(str).duplicated().any():
            raise ValueError(f"Duplicate RNA IDs: {split}")
        data_audit[split] = dict(
            path=str(path.resolve()), sha256=digest_file(path), n_full=len(frame)
        )
        frames[split] = frame.iloc[: args.limit] if args.limit else frame
        if input_policy:
            selected = frames[split]
            too_long = (
                selected.sequence.astype(str).str.len() > input_policy["max_rna_length"]
            )
            data_audit[split]["n_selected_before_capacity"] = len(selected)
            data_audit[split]["n_excluded_overlength"] = int(too_long.sum())
            excluded.extend(
                dict(
                    split=split,
                    id=str(row.id),
                    length=len(str(row.sequence)),
                    reason="encoder_token_capacity",
                    max_rna_length=input_policy["max_rna_length"],
                )
                for row in selected[too_long].itertuples(index=False)
            )
            frames[split] = selected[~too_long]
        data_audit[split]["n_requested"] = len(frames[split])
    if input_policy:
        atomic_json(args.out / "excluded_overlength.json", excluded)
        if excluded and input_policy["overlength"] == "error":
            raise ValueError(
                f"{len(excluded)} RNAs exceed RNAErnie capacity "
                f"L<={input_policy['max_rna_length']}; see {args.out}/excluded_overlength.json. "
                "Use --overlength skip explicitly to analyze eligible full-length RNAs."
            )
        if not any(len(frame) for frame in frames.values()):
            raise ValueError("No RNA sequences remain within encoder capacity")
        print(
            f"[Capacity] max RNA length={input_policy['max_rna_length']}; "
            f"excluded={len(excluded)}; no truncation",
            flush=True,
        )
    levels = normalize_stem_coverage_levels(
        getattr(args, "stem_coverage_levels", (1.0,))
    )
    metrics = (
        ("partner_rank",)
        + tuple(stem_metric_name(level) for level in levels)
        + ("stem_mean_coverage",)
    )
    protocol = dict(
        schema=7,
        data=data_audit,
        min_separation=1,
        partner_min_separation=1,
        stem_min_separation=args.stem_min_separation,
        min_stem_length=args.min_stem_length,
        candidate_pairs=f"partner: all j!=i; stem: i<j and j-i>={args.stem_min_separation}",
        stem_eligibility="maximal GT stems; exclude whole stem if any edge fails stem distance",
        stem_mean_coverage_definition="per RNA: equal mean over eligible stems of the fraction of their edges in Top-K; then equal mean over RNAs with eligible stems",
        weight_identity=identity,
        inference_versions=[version],
        encoder_family=args.encoder_family,
        batching=dict(
            max_batch_size=args.max_batch_size,
            max_pair_tokens=args.max_pair_tokens,
            sort="length_ascending",
            cuda_oom="halve_and_retain_smaller_batch_cap",
        ),
        aggregation="head mean then symmetrization; equal RNA macro mean",
        seed=args.seed,
        precision=args.precision,
        layer_index_base=0,
        topk="distance-eligible GT unordered edge count; rank only distance-eligible candidates; seeded tie permutation fixed across layers",
        no_runtime_length_filter=True,
        model_format=f"local_hf_{args.encoder_family}_directories",
        raw_cache=not args.no_raw_cache,
        raw_cache_dtype="float32",
        raw_cache_definition="mean of all heads; full directional nucleotide LxL before symmetrization; excludes special tokens and padding",
        metrics=list(metrics),
        bootstrap_metrics=sorted(metrics),
        metric_code_hashes={
            name: digest_file(ROOT / name)
            for name in (
                "bgmfold/attention_structure_metrics.py",
                "bgmfold/attention_batching.py",
                "bgmfold/gbrna_weight_directory.py",
                "bgmfold/attention/analyze.py",
            )
        },
    )
    if levels != (1.0,):
        protocol["stem_coverage_levels"] = list(levels)
        protocol["partial_stem_definition"] = (
            "per RNA: fraction of eligible maximal stems whose Top-K recovered-edge fraction is >= level; then equal RNA macro mean"
        )
    if input_policy:
        protocol["input_policy"] = input_policy
        protocol["no_runtime_length_filter"] = not bool(excluded)
    args.out.mkdir(parents=True, exist_ok=True)
    protocol_path = args.out / "protocol.json"
    if protocol_path.exists():
        if not args.resume or json.loads(protocol_path.read_text()) != protocol:
            raise ValueError(
                "Existing output: use --resume with identical data and protocol, or a new --out"
            )
    atomic_json(protocol_path, protocol)
    data_folder = args.out / "data"
    data_folder.mkdir(exist_ok=True)
    for split, frame in frames.items():
        frame.to_parquet(data_folder / f"{split}.parquet", index=False)
    return frames, protocol


def analyze_dataset(args, version, versions, model, tokenizer, audit, frames, protocol):
    """Analyze one dataset with an already loaded encoder; keep split caches isolated."""
    try:
        atomic_json(
            args.out / "status.json", dict(status="running", versions=[version])
        )
        folder = args.out / version
        audit_path = folder / "encoder_audit.json"
        if audit_path.exists() and json.loads(audit_path.read_text()) != audit:
            raise ValueError(f"Encoder identity changed while resuming: {version}")
        atomic_json(audit_path, audit)
        atomic_json(
            folder / "encoder_config.json",
            json.loads(Path(audit["config"]).read_text()),
        )
        all_rows = []
        from bgmfold.attention_batching import attention_batches

        batch_cap = [args.max_batch_size]
        for split, frame in frames.items():
            pending = []
            completed = 0
            for index, row in enumerate(frame.itertuples(index=False)):
                sequence = str(row.sequence).upper().replace("T", "U")
                structure = str(row.secondary_structure)
                if not sequence or len(sequence) != len(structure):
                    raise ValueError(f"GT/sequence mismatch: {split}/{row.id}")
                validate_structure(structure)
                sample_hash = hashlib.sha256(
                    (str(row.id) + "\0" + sequence + "\0" + structure).encode()
                ).hexdigest()
                record_path = folder / "per_rna" / split / f"{index:06d}.json"
                cache = folder / "raw_attention_cache" / split / f"{index:06d}.npz"
                if args.resume and record_path.exists():
                    record = json.loads(record_path.read_text())
                    if (
                        record["sample_sha256"] != sample_hash
                        or len(record["layers"]) != audit["n_layers"]
                    ):
                        raise ValueError(f"Resume record mismatch: {record_path}")
                    if args.no_raw_cache or cache.is_file():
                        all_rows.extend(record["layers"])
                        completed += 1
                        continue
                pending.append((index, row, sequence, structure, sample_hash))
            for batch in attention_batches(
                pending,
                lambda item: len(item[2]),
                args.max_batch_size,
                args.max_pair_tokens,
            ):
                for successful, arrays in infer_with_oom_retry(
                    model, tokenizer, batch, args.device, args.precision, batch_cap
                ):
                    print(
                        f"[{version}] {split} batch={len(successful)} max_length={max(len(item[2]) for item in successful)}",
                        flush=True,
                    )
                    for (index, row, sequence, structure, sample_hash), raw in zip(
                        successful, arrays
                    ):
                        record_path = folder / "per_rna" / split / f"{index:06d}.json"
                        cache = (
                            folder / "raw_attention_cache" / split / f"{index:06d}.npz"
                        )
                        rng_seed = int(
                            hashlib.sha256(
                                f"{args.seed}:{split}:{sample_hash}".encode()
                            ).hexdigest()[:16],
                            16,
                        )
                        values = analyze_raw_attention(
                            raw,
                            sequence,
                            structure,
                            rng_seed,
                            args.min_stem_length,
                            args.stem_min_separation,
                            getattr(args, "stem_coverage_levels", (1.0,)),
                        )
                        records = []
                        for layer, result in enumerate(values):
                            result = {
                                k: None
                                if isinstance(v, float) and not np.isfinite(v)
                                else v
                                for k, v in result.items()
                            }
                            records.append(
                                dict(
                                    version=version,
                                    split=split,
                                    row=index,
                                    id=str(row.id),
                                    length=len(sequence),
                                    layer=layer,
                                    **result,
                                )
                            )
                        if not args.no_raw_cache:
                            cache.parent.mkdir(parents=True, exist_ok=True)
                            temporary = cache.with_suffix(".partial")
                            with temporary.open("wb") as stream:
                                metadata = dict(
                                    version=version,
                                    split=split,
                                    row=index,
                                    id=str(row.id),
                                    sequence=sequence,
                                    secondary_structure=structure,
                                    min_separation=1,
                                    partner_min_separation=1,
                                    stem_min_separation=args.stem_min_separation,
                                    min_stem_length=args.min_stem_length,
                                    tie_seed=rng_seed,
                                    sample_sha256=sample_hash,
                                    definition=protocol["raw_cache_definition"],
                                )
                                np.savez_compressed(
                                    stream,
                                    attention=raw.astype(np.float32, copy=False),
                                    metadata=json.dumps(metadata, ensure_ascii=False),
                                )
                            temporary.replace(cache)
                        atomic_json(
                            record_path, dict(sample_sha256=sample_hash, layers=records)
                        )
                        all_rows.extend(records)
                        completed += 1
            print(f"[{version}] {split} completed {completed}/{len(frame)}", flush=True)
            all_rows.sort(key=lambda r: (r["split"], r["row"], r["layer"]))
            # Write complete split tables promptly; preserve them if a later stage fails.
            write_csv(
                folder / f"{split}_per_rna_layers.csv",
                [r for r in all_rows if r["split"] == split],
            )
        summary = summarize(all_rows, args.bootstrap, args.seed)
        write_csv(folder / "layer_summary.csv", summary)
        atomic_json(
            folder / "status.json",
            dict(
                status="completed",
                n_records=len(all_rows),
                full_dataset=args.limit is None
                and protocol["no_runtime_length_filter"],
                bootstrap=args.bootstrap,
            ),
        )
        atomic_json(
            args.out / "status.json",
            dict(
                status="completed",
                versions=[version],
                audited_versions=list(versions),
                full_dataset=args.limit is None
                and protocol["no_runtime_length_filter"],
            ),
        )
    except Exception:
        atomic_json(
            args.out / "status.json",
            dict(status="failed", traceback=traceback.format_exc()),
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--encoder-family",
        choices=("gbrna", "rnafm", "rinalmo", "rnaernie"),
        default="gbrna",
    )
    parser.add_argument(
        "--encoder-path", type=Path, required=True, help="Local pretrained directory"
    )
    parser.add_argument(
        "--encoder-config", type=Path, default=ROOT / "configs/encoder_gbrna"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        nargs="+",
        default=[ROOT / "data/bprna-spot0", ROOT / "data/rnastralign.600"],
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--precision", choices=("float32", "bfloat16"), default="bfloat16"
    )
    parser.add_argument("--max-batch-size", type=int, default=16)
    parser.add_argument("--max-pair-tokens", type=int, default=4194304)
    parser.add_argument("--min-stem-length", type=int, default=3)
    parser.add_argument(
        "--stem-min-separation", type=int, default=DEFAULT_STEM_MIN_SEPARATION
    )
    parser.add_argument(
        "--stem-coverage-levels", type=float, nargs="+", default=(0.5, 0.75, 1.0)
    )
    parser.add_argument("--bootstrap", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2528)
    parser.add_argument(
        "--overlength",
        choices=("error", "skip"),
        default="error",
        help="RNAErnie input policy. Skip records excluded IDs without truncating.",
    )
    parser.add_argument("--save-attention", action="store_true")
    parser.add_argument(
        "--archive", type=Path, help="ZIP the summary, audit and per-split CSVs"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--limit", type=int, help="Limit each split for a small diagnostic run."
    )
    args = parser.parse_args()
    try:
        args.stem_coverage_levels = normalize_stem_coverage_levels(
            args.stem_coverage_levels
        )
    except ValueError as exc:
        parser.error(str(exc))
    if (
        min(
            args.max_batch_size,
            args.max_pair_tokens,
            args.min_stem_length,
            args.stem_min_separation,
        )
        < 1
        or args.bootstrap < 0
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error("Invalid batch or metric settings")
    if len({path.name for path in args.data_dir}) != len(args.data_dir):
        parser.error("Dataset directories must have distinct names")
    if args.overlength == "skip" and args.encoder_family != "rnaernie":
        parser.error("--overlength skip applies to RNAErnie")
    args.no_raw_cache = not args.save_attention
    args.out = args.out.expanduser().resolve()
    args.encoder_path = args.encoder_path.expanduser().resolve()
    if args.out.exists() and not args.resume:
        raise FileExistsError("Use a fresh output directory or --resume")
    if args.encoder_family == "rnaernie":
        args.input_policy = dict(
            rnaernie_input_policy(args.encoder_path), overlength=args.overlength
        )
    version = args.encoder_family
    versions = (version,)
    identity = dict(inference_model=version, source=str(args.encoder_path))
    atomic_json(args.out / "weight_identity.json", identity)
    multiple = len(args.data_dir) > 1
    datasets = [
        dict(
            name=path.name,
            source=str(path.expanduser().resolve()),
            output=f"datasets/{path.name}" if multiple else ".",
            status="pending",
        )
        for path in args.data_dir
    ]
    index = dict(
        encoder_family=args.encoder_family,
        inference_version=version,
        encoder_loads=1,
        datasets=datasets,
    )
    atomic_json(args.out / "dataset_runs.json", index)
    plans = []
    for data_dir, record in zip(args.data_dir, datasets):
        current = argparse.Namespace(**vars(args))
        current.data_dir = data_dir
        current.out = args.out / record["output"]
        frames, protocol = prepare_dataset(current, identity, version)
        plans.append((current, frames, protocol, record))
    import torch

    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.set_device(args.device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        if args.encoder_family == "gbrna":
            model, tokenizer, audit = load_encoder(
                version,
                args.encoder_path,
                args.encoder_config,
                args.device,
                args.precision,
            )
        else:
            model, tokenizer, audit = load_multimolecule_encoder(
                args.encoder_path, args.device, args.precision, version
            )
        for current, frames, protocol, record in plans:
            record["status"] = "running"
            atomic_json(args.out / "dataset_runs.json", index)
            print(f"[Dataset] {record['name']}: {current.data_dir}", flush=True)
            try:
                analyze_dataset(
                    current,
                    version,
                    versions,
                    model,
                    tokenizer,
                    audit,
                    frames,
                    protocol,
                )
            except Exception:
                record["status"] = "failed"
                atomic_json(args.out / "dataset_runs.json", index)
                raise
            record["status"] = "completed"
            atomic_json(args.out / "dataset_runs.json", index)
        del model, tokenizer
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        atomic_json(
            args.out / "status.json",
            dict(
                status="completed",
                versions=[version],
                audited_versions=list(versions),
                full_dataset=args.limit is None
                and all(
                    protocol["no_runtime_length_filter"] for _, _, protocol, _ in plans
                ),
                datasets=[record["name"] for record in datasets],
            ),
        )
        if args.archive:
            reports = {
                "dataset_runs.json": args.out / "dataset_runs.json",
                "status.json": args.out / "status.json",
            }
            for current, _, _, record in plans:
                folder = current.out / version
                items = [
                    current.out / "protocol.json",
                    *folder.glob("*.csv"),
                    *folder.glob("*.json"),
                ]
                reports.update(
                    {f"{record['name']}/{path.name}": path for path in items}
                )
            print(f"Results: {archive_run_records(args.archive, reports)}", flush=True)
    except Exception:
        atomic_json(
            args.out / "status.json",
            dict(status="failed", traceback=traceback.format_exc()),
        )
        raise


if __name__ == "__main__":
    main()
