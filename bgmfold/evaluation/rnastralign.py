"""Score a validation-best RNAStrAlign checkpoint on three test cohorts."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from bgmfold.evaluation.decoding import has_pseudoknot
from bgmfold.io import bundle_reports, write_json

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/train_rnastralign_multitask.yaml"
    )
    parser.add_argument(
        "--encoder-config", type=Path, default=ROOT / "configs/encoder_gbrna"
    )
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Subset
    from bgmfold.data.datasets import RNADataset, collate_fn
    from bgmfold.data.dotbracket import dotbracket_to_pairs
    from bgmfold.training.engine import build_direct_model, evaluate_supervised
    from bgmfold.utils import load_checkpoint

    cfg = yaml.safe_load(args.config.read_text())
    archive = RNADataset(
        [str(args.data_root / "archiveii.600/test.parquet")], max_length=600
    )
    test = RNADataset(
        [str(args.data_root / "rnastralign.600/test.parquet")], max_length=600
    )
    crossing = [
        i
        for i, structure in enumerate(test.df["secondary_structure"])
        if has_pseudoknot(
            np.asarray(list(dotbracket_to_pairs(structure))).reshape(-1, 2)
        )
    ]
    if not crossing:
        raise ValueError("Reference test set contains no pseudoknotted RNA")
    datasets = {
        "archiveii.600": archive,
        "rnastralign.600_test": test,
        "rnastralign.600_test_pseudoknot": Subset(test, crossing),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "logs").mkdir()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.output / "logs/evaluation.log"),
        ],
    )
    logger = logging.getLogger(__name__)
    model_cfg = dict(
        cfg["model"],
        rna_encoder_initialize_from_config_only=True,
        rna_encoder_path=str(args.encoder_config.resolve()),
    )
    model, _ = build_direct_model(model_cfg)
    state = load_checkpoint(str(args.checkpoint), model, map_location="cpu")
    threshold = float(state["selected_threshold"])
    epoch = int(state["epoch"]) + 1
    del state
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model.to(device).eval()
    eval_cfg = cfg["eval"]
    logger.info(
        "Checkpoint epoch %d, saved validation threshold %.6g, cohort sizes %s",
        epoch,
        threshold,
        {name: len(ds) for name, ds in datasets.items()},
    )
    loaders = {
        name: DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=device.type == "cuda",
            collate_fn=collate_fn,
        )
        for name, ds in datasets.items()
    }
    scores = evaluate_supervised(
        model,
        loaders,
        device,
        threshold,
        min_sequence_separation=int(eval_cfg.get("min_sequence_separation", 1)),
        greedy_projection=bool(eval_cfg["greedy_projection"]),
        greedy_logit_ranking=bool(eval_cfg.get("greedy_logit_ranking", False)),
        multitask_enabled=bool(model_cfg["multitask"]["enabled"]),
        amp_enabled=bool(cfg["train"].get("amp", True)) and device.type == "cuda",
        amp_dtype=torch.bfloat16,
        split="test",
        logger=logger,
        progress_every_samples=100,
    )
    write_json(
        args.output / "reports/result.json",
        {
            "checkpoint": str(args.checkpoint.resolve()),
            "epoch": epoch,
            "threshold": threshold,
            "aggregation": "per_sequence_macro",
            "match": "exact",
            "results": {
                name: dict(n=len(datasets[name]), **values)
                for name, values in scores.items()
            },
        },
    )
    logger.info("Results: %s", bundle_reports(args.output))


if __name__ == "__main__":
    main()
