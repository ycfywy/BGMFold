"""Launch BGMFold training runs on RNAStrAlign, bpRNA, or ArchiveII family folds."""

from __future__ import annotations

import argparse
import copy
import json
import os
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Queue

import yaml

from bgmfold.io import archive_run_records, write_csv, write_json
from bgmfold.threshold_grid import default_threshold_candidates

ROOT = Path(__file__).resolve().parents[2]
FUSION_VARIANTS = ("1d_only", "2d_only", "concat_mlp", "full")
CONCAT_NO_CONV = "concat_mlp_no_conv"
P2_TR1_EPOCHS = 40
ONE_WAY = ("attn_to_seq", "seq_to_attn")
P2_ROLES = (*FUSION_VARIANTS, CONCAT_NO_CONV, *ONE_WAY, "bprna_new_tr1")
ROLES = {
    "full": ("cross_gated", True, True),
    "contact_only": ("cross_gated", False, False),
    "contact_pairedness": ("cross_gated", True, False),
    "contact_pairtype": ("cross_gated", False, True),
    "1d_only": ("1d_only", True, True),
    "2d_only": ("2d_only", True, True),
    "concat_mlp": ("simple_fusion", True, True),
    "bprna_new_tr1": ("cross_gated", True, True),
}


def configure(
    base,
    role,
    encoder,
    output,
    data_root,
    resume=False,
    summary_root=None,
    checkpoint_root=None,
):
    cfg = copy.deepcopy(base)
    cfg["experiment"].update(
        name="bgmfold_" + role, output_dir=str(output.parent), device="cuda:0"
    )
    cfg["model"].update(
        rna_encoder_path=str(Path(encoder).expanduser().resolve()),
        rna_encoder_initialize_from_config_only=False,
    )
    base_role = "concat_mlp" if role == CONCAT_NO_CONV else role
    fusion, pairedness, pair_type = ROLES.get(base_role, ROLES["full"])
    cfg["model"]["fusion_mode"] = fusion
    if role in ONE_WAY:
        cfg["model"]["gate_direction"] = role
    if role == CONCAT_NO_CONV:
        # Keep the 1x1 attention projection. Skip the entire post-fusion residual block.
        cfg["model"]["use_local_smoothing"] = False
    tasks = cfg["model"]["multitask"]
    tasks["enabled"] = pairedness or pair_type
    tasks["pairedness"]["enabled"] = pairedness
    tasks["pair_type"]["enabled"] = pair_type
    for head in ("pairedness", "pair_type"):
        if not tasks[head]["enabled"]:
            cfg["loss"]["multitask"][head + "_weight"] = 0.0
    if role == "bprna_new_tr1":
        cfg["train"]["num_epochs"] = cfg["train"]["checkpoint_every_n_epochs"] = P2_TR1_EPOCHS
        cfg["data"]["train_datasets"] = [
            {
                "name": "depfold-bprna-tr1",
                "path": "data/bprna-tr1-depfold/train.parquet",
            }
        ]
        cfg["data"]["test_datasets"] = [
            {"name": "bprna-new-test", "path": "data/bprna-new/test.parquet"}
        ]
    cfg["logging"]["tensorboard_dir"] = str(
        (summary_root / role if summary_root else output) / "tensorboard"
    )
    if checkpoint_root:
        cfg["train"]["checkpoint_publish_root"] = str(checkpoint_root)
    for split in ("train", "val", "test"):
        for ds in cfg["data"][split + "_datasets"]:
            relative = Path(ds["path"]).relative_to("data")
            ds["path"] = str((Path(data_root) / relative).resolve())
    # Keep all supervised launches on the same decoder, including custom recipes.
    cfg["eval"].update(
        greedy_projection=True,
        greedy_logit_ranking=True,
        threshold_tie_prefer_higher=True,
        threshold_candidates=default_threshold_candidates(),
    )
    early = cfg["train"]["early_stopping"]
    if early.get("enabled"):
        interval = int(cfg["train"]["eval_every_n_epochs"])
        patience = int(early["patience_epochs"])
        if patience <= 0 or patience % interval:
            raise ValueError(
                "patience_epochs must be a positive multiple of validation interval"
            )
        early["patience"] = patience // interval
    if resume:
        cfg["train"]["resume_from"] = str(output / "checkpoints/last.pt")
    return cfg


def plan(args):
    cfg = yaml.safe_load(args.config.read_text())
    archiveii = args.experiment == "archiveii"
    if args.experiment == "bprna":
        roles = args.groups or P2_ROLES
    elif args.experiment == "rnastralign":
        roles = ("rnastralign",)
    elif archiveii:
        from bgmfold.data.archiveii import FOLD_TEST_COUNTS

        family = getattr(args, "family", None)
        if family is not None and family not in FOLD_TEST_COUNTS:
            raise ValueError(f"Unknown ArchiveII family {family!r}. Choose from {', '.join(FOLD_TEST_COUNTS)}")
        roles = (family,) if family is not None else tuple(FOLD_TEST_COUNTS)
    else:
        raise ValueError(f"Unknown experiment: {args.experiment}")
    visible = [
        s.strip()
        for s in os.environ.get(
            "CUDA_VISIBLE_DEVICES", "6" if archiveii else ",".join(map(str, range(len(roles))))
        ).split(",")
    ]
    if (
        len(visible) < (1 if archiveii else len(roles))
        or len(set(visible)) != len(visible)
        or any(not d for d in visible)
    ):
        raise ValueError(f"Invalid visible GPU list for {args.experiment}: {visible}")
    jobs = []
    for i, role in enumerate(roles):
        directory = args.output / role
        resolved = configure(
            cfg,
            role,
            args.encoder_path,
            directory,
            args.data_root,
            args.resume and (
                not archiveii or (directory / "checkpoints/last.pt").is_file()
            ),
            args.summary_root,
            args.checkpoint_root,
        )
        if args.experiment == "bprna":
            cards = os.getenv("BGMFOLD_PACKED_GPU_INFO")
            if cards:
                card = json.loads(cards)[visible[i]]
                resolved["logging"]["profile_uuid"] = card["uuid"]
                if card["source"] == "nvidia-smi":
                    resolved["logging"]["smi_uuid"] = card["uuid"]
        if archiveii:
            resolved["train"].update(
                encoder_freeze_epochs=3, num_epochs=10, checkpoint_every_n_epochs=10,
                eval_every_n_epochs=1, test_every_n_epochs=1, test_best_at_end=True,
            )
            resolved["eval"].update(archiveii_metrics=True, periodic_test_threshold_scan=False)
            for split in ("train", "val", "test"):
                resolved["data"][f"{split}_datasets"] = [{
                    "name": f"archiveii-{role}-{split}",
                    "path": str((args.data_root / role / f"{split}.parquet").resolve()),
                }]
        file = directory / "configs/training.yaml"
        cmd = [
            sys.executable,
            "-m",
            "bgmfold.training.engine",
            "--config",
            str(file),
            "--resume-run-dir",
            str(directory),
        ]
        jobs.append(
            dict(
                role=role,
                gpus=visible if archiveii else [visible[i]],
                directory=directory,
                config=file,
                settings=resolved,
                command=cmd,
            )
        )
    return jobs


def completed_role(job):
    """Keep completed/early-stopped roles stopped when resuming a suite."""
    sidecar = job["directory"] / "checkpoints/training_state.json"
    if not sidecar.is_file():
        return None
    if job["settings"].get("eval", {}).get("archiveii_metrics") and not (
        job["directory"] / "logs/archiveii_result.json"
    ).is_file():
        return None
    state = json.loads(sidecar.read_text())
    settings = job["settings"]["train"]
    if int(state.get("checkpoint_epoch", -1)) + 1 >= int(settings["num_epochs"]):
        return "max_epochs"
    early = settings.get("early_stopping", {})
    if early.get("enabled") and int(state.get("bad_eval_count", 0)) >= int(
        early["patience"]
    ):
        return "validation_patience"
    return None


def run(args):
    args.output = args.output.expanduser().resolve()
    for key in ("summary_root", "checkpoint_root", "archive_root"):
        path = getattr(args, key)
        if path is not None:
            setattr(args, key, path.expanduser().resolve())
    jobs = plan(args)
    bprna = args.experiment == "bprna"
    archiveii = args.experiment == "archiveii"
    free_gpus = Queue()
    if archiveii:
        for gpu in jobs[0]["gpus"]:
            free_gpus.put(gpu)
    if not args.dry_run:
        if not (args.encoder_path / "config.json").is_file():
            raise FileNotFoundError(
                "Pass a complete local pretrained encoder directory"
            )
        for job in jobs:
            for split in ("train", "val", "test"):
                for dataset in job["settings"]["data"][split + "_datasets"]:
                    if not Path(dataset["path"]).is_file():
                        raise FileNotFoundError(dataset["path"])
        if args.output.exists() and not args.resume:
            raise FileExistsError("Use a fresh output directory, or --resume")
        if not args.resume:
            for path in (args.summary_root, args.checkpoint_root, args.archive_root):
                if path and path.exists() and any(path.iterdir()):
                    raise FileExistsError(f"Use a fresh persistent directory: {path}")
        if args.resume:
            for job in jobs:
                checkpoint = job["directory"] / "checkpoints/last.pt"
                if not checkpoint.is_file() and args.experiment != "archiveii":
                    raise FileNotFoundError(
                        f"Missing resume checkpoint for {job['role']}"
                    )
                if archiveii and (checkpoint.is_file() or (job["directory"] / "resolved_config.yaml").is_file()):
                    previous = yaml.safe_load(
                        (job["directory"] / "resolved_config.yaml").read_text()
                    )
                    current = job["settings"]
                    schedule = ("num_epochs", "eval_every_n_epochs", "test_every_n_epochs")
                    keys = ("archiveii_metrics", "greedy_logit_ranking",
                            "threshold_tie_prefer_higher")
                    if (any(previous["train"].get(k) != current["train"].get(k) for k in schedule)
                            or any(previous["eval"].get(k) != current["eval"].get(k) for k in keys)):
                        raise ValueError(
                            f"{job['role']}: ArchiveII evaluation protocol changed. "
                            "Start a new run to select checkpoints under the new protocol."
                        )
    for job in jobs:
        job["config"].parent.mkdir(parents=True, exist_ok=True)
        job["config"].write_text(
            yaml.safe_dump(job["settings"], sort_keys=False), encoding="utf-8"
        )
    if args.dry_run:
        for job in jobs:
            print(
                json.dumps(
                    dict(role=job["role"], gpus=job["gpus"], command=job["command"],
                         end_epoch=job["settings"]["train"]["num_epochs"]),
                    ensure_ascii=False,
                )
            )
        return 0
    manifest = dict(experiment=args.experiment, status="running", models={
        job["role"]: dict(status="queued", gpu=None if archiveii else job["gpus"][0])
        for job in jobs
    })
    if args.resume:
        pending = []
        for job in jobs:
            reason = completed_role(job)
            if reason:
                manifest["models"][job["role"]] = dict(
                    status="completed",
                    exit_code=0,
                    resumed_without_restart=True,
                    stop_reason=reason,
                )
            else:
                pending.append(job)
        jobs = pending
    write_json(args.output / "training_status.json", manifest)
    processes = []
    lock = threading.RLock()
    stop = threading.Event()

    def terminate(*_):
        stop.set()
        with lock:
            for proc in processes:
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, terminate)
    signal.signal(signal.SIGTERM, terminate)

    def train_on_gpu(job, gpu):
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=job["settings"]["logging"].get("profile_uuid", gpu),
            PYTHONUNBUFFERED="1",
            BGMFOLD_RNABERT_INIT_GUARD="1",
        )
        for key in (
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "GROUP_RANK",
            "ROLE_RANK",
            "TORCHELASTIC_RUN_ID",
        ):
            env.pop(key, None)
        env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        env.setdefault("OMP_NUM_THREADS", "2")
        folder = job["directory"] / "logs"
        folder.mkdir(exist_ok=True)
        print(f"[{job['role']}] Starting on GPU {gpu}", flush=True)
        with (folder / "launcher.log").open("a", encoding="utf-8") as log:
            with lock:
                if stop.is_set():
                    return 130
                if archiveii or bprna:
                    manifest["models"][job["role"]].update(status="running", gpu=gpu)
                    write_json(args.output / "training_status.json", manifest)
                proc = subprocess.Popen(
                    job["command"],
                    env=env,
                    cwd=ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
                processes.append(proc)
            for line in proc.stdout:
                print(f"[{job['role']}] {line}", end="", flush=True)
                log.write(line)
                log.flush()
            return proc.wait()

    def worker(job):
        gpu = free_gpus.get() if archiveii else job["gpus"][0]
        try:
            result = train_on_gpu(job, gpu)
        finally:
            if archiveii:
                free_gpus.put(gpu)
        folder = job["directory"] / "logs"
        if result == 0:
            if bprna and not (folder / "best_test.json").is_file():
                raise FileNotFoundError(folder / "best_test.json")
            if args.experiment == "archiveii" and not (folder / "archiveii_result.json").is_file():
                raise FileNotFoundError(folder / "archiveii_result.json")
            weights = (
                args.checkpoint_root / job["role"]
                if args.checkpoint_root
                else job["directory"] / "checkpoints"
            )
            for name in ("best.pt", "last.pt", "training_state.json"):
                if not (weights / name).is_file():
                    raise FileNotFoundError(weights / name)
            if bprna:
                local = job["directory"] / "checkpoints"
                for name in ("best.pt", "last.pt", "training_state.json"):
                    if (weights / name).stat().st_size != (local / name).stat().st_size:
                        raise IOError(f"Incomplete checkpoint transfer: {weights / name}")
                recipe = job["settings"]["train"]
                expected = recipe["num_epochs"]
                if json.loads((weights / "training_state.json").read_text())["checkpoint_epoch"] + 1 != expected:
                    raise ValueError(f"{weights}: expected completed epoch {expected}")
        if args.archive_root and result == 0:
            directory = job["directory"]
            summary = Path(job["settings"]["logging"]["tensorboard_dir"])
            archive_run_records(
                args.archive_root / f"{job['role']}.zip",
                {
                    "tensorboard": summary,
                    "logs": directory / "logs",
                    "config.yaml": job["config"],
                },
            )
        return result

    code = 0
    try:
        workers = 1 if archiveii and free_gpus.qsize() == 1 else max(1, len(jobs))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(worker, job): job for job in jobs}
            for future in as_completed(futures):
                job = futures[future]
                role = job["role"]
                try:
                    result = future.result()
                    info = {
                        "exit_code": result,
                        "status": "completed" if result == 0 else "failed",
                    }
                except Exception as exc:
                    result = 1
                    info = {"status": "failed", "error": str(exc)}
                with lock:
                    manifest["models"][role].update(info)
                    if result:
                        code = 1
                    write_json(args.output / "training_status.json", manifest)
    except KeyboardInterrupt:
        code = 130
    if args.experiment == "archiveii":
        from bgmfold.data.archiveii import FOLD_TEST_COUNTS
        from bgmfold.evaluation.archiveii import METRIC_FIELDS

        rows = []
        for family in manifest["models"]:
            expected_count = FOLD_TEST_COUNTS[family]
            result_file = args.output / family / "logs/archiveii_result.json"
            if not result_file.is_file():
                continue
            result = json.loads(result_file.read_text())
            if result["n_test"] != expected_count:
                raise ValueError(f"{family}: unexpected ArchiveII test count {result['n_test']}")
            rows.append(dict(
                family=family,
                n_test=result["n_test"],
                best_epoch=result["best_epoch"],
                threshold=result["validation_selected_threshold"],
                **{key: result["metrics"][key] for key in METRIC_FIELDS},
            ))
        if rows:
            if len(rows) == len(FOLD_TEST_COUNTS):
                rows.append(dict(
                    family="Average",
                    n_test=sum(row["n_test"] for row in rows),
                    **{key: sum(row[key] for row in rows) / len(rows) for key in METRIC_FIELDS},
                ))
            write_csv(args.output / "archiveii_summary.csv", rows)
            if args.archive_root:
                write_csv(args.archive_root / "archiveii_summary.csv", rows)
    manifest.update(
        status="completed" if code == 0 else "partial_or_failed", exit_code=code
    )
    write_json(args.output / "training_status.json", manifest)
    if args.archive_root:
        write_json(args.archive_root / "training_status.json", manifest)
        if bprna:
            prefix = "bprna_p2"
            rows = []
            history = []
            files = {"training_status.json": args.output / "training_status.json"}
            for role, state in manifest["models"].items():
                if state["status"] != "completed":
                    continue
                best = json.loads((args.output / role / "logs" / "best_test.json").read_text())
                rows.append(dict(
                    run=role, epoch=best["best_epoch"], vl0_f1=best["vl0_f1"],
                    n=len(best["per_rna"]),
                    **{k: best["metrics"][k] for k in ("precision", "recall", "f1")},
                ))
                rows[-1]["dataset"] = best["dataset"]
                records = json.loads((args.output / role / "logs/evaluations.json").read_text())
                history.extend(dict(run=role, **entry) for entry in records)
                files[role + ".zip"] = args.archive_root / (role + ".zip")
            if rows:
                files[f"{prefix}.csv"] = args.archive_root / f"{prefix}.csv"
                write_csv(files[f"{prefix}.csv"], rows)
            if history:
                files["evaluations.csv"] = args.archive_root / "evaluations.csv"
                write_csv(files["evaluations.csv"], history)
            archive_run_records(args.archive_root / f"{prefix}_results.zip", files)
        if args.experiment == "archiveii":
            archive_run_records(
                args.archive_root / "archiveii_all_results.zip",
                {name: args.archive_root / name for name in (
                    "training_status.json", "archiveii_summary.csv",
                    *(f"{fold}.zip" for fold in manifest["models"]),
                )},
            )
    print(f"Training finished: {manifest['status']}; output={args.output}", flush=True)
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("rnastralign", "bprna", "archiveii"), required=True)
    # Older launch commands may still pass this flag. ArchiveII always runs 10 epochs.
    parser.add_argument("--archiveii-10e", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--family", help="Train only this ArchiveII held-out family, e.g. 5s")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--encoder-path", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=(*ROLES, CONCAT_NO_CONV, *ONE_WAY),
        help="Run selected bpRNA groups, one GPU per group",
    )
    parser.add_argument(
        "--summary-root", type=Path, help="Optional persistent TensorBoard parent"
    )
    parser.add_argument(
        "--checkpoint-root", type=Path, help="Optional persistent checkpoint parent"
    )
    parser.add_argument(
        "--archive-root", type=Path, help="Optional destination for per-run result ZIPs"
    )
    # Compatibility with the P2 wrapper. All bpRNA jobs use this recipe.
    parser.add_argument("--p2", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write resolved configs and commands without importing torch or loading weights",
    )
    args = parser.parse_args()
    if args.p2 and args.experiment != "bprna":
        parser.error("--p2 requires --experiment bprna")
    if args.experiment == "bprna" and (args.resume or args.config):
        parser.error("bpRNA uses the fixed packed recipe with complete 100- and 40-epoch runs")
    if args.family is not None and args.experiment != "archiveii":
        parser.error("--family requires --experiment archiveii")
    if args.archiveii_10e and args.experiment != "archiveii":
        parser.error("--archiveii-10e requires --experiment archiveii")
    if args.groups and (
        args.experiment != "bprna" or len(set(args.groups)) != len(args.groups)
    ):
        parser.error("--groups requires bpRNA and distinct group names")
    if args.config is None:
        args.config = (
            ROOT
            / "configs"
            / (
                "train_rnastralign_multitask.yaml"
                if args.experiment in ("rnastralign", "archiveii")
                else "train_bprna_cptm.yaml"
            )
        )
    if args.output is None:
        args.output = (
            ROOT
            / "outputs"
            / ("bprna_cptm" if args.experiment == "bprna" else args.experiment)
        )
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
