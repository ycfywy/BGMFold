"""CPU parity tests with nonzero smoothing bias and ragged lengths."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from bgmfold.batch_accumulation import backward_original_batch, dynamic_groups
from bgmfold.losses import compute_multitask_losses
from bgmfold.models import discriminative_contact_map_model as models
from bgmfold.training.packed_pairs import multitask_forward
from bgmfold.training.profile_padding import MODES, check_batches, compare
from bgmfold.training.utilization import Window, estimate


class TinyEncoder(nn.Module):
    hidden_size = 4
    attn_channels = 2

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(32, self.hidden_size)
        self.direction = nn.Linear(self.hidden_size, self.attn_channels)

    def forward(self, sequences, pad_to_length=None):
        sizes = torch.tensor(list(map(len, sequences)))
        index = torch.arange(pad_to_length or sizes.max())
        mask = index[None, :] < sizes[:, None]
        seq = self.emb(index)[None] * mask[..., None]
        score = self.direction(seq).transpose(1, 2)
        return seq, score[:, :, :, None] - score[:, :, None, :], mask


class PaddingTest(unittest.TestCase):
    def test_p2_complete_schedules(self):
        from types import SimpleNamespace
        from bgmfold.training.run import ROOT, plan

        args = SimpleNamespace(
            experiment="bprna", config=ROOT / "configs/train_bprna_cptm.yaml",
            groups=None, output=Path("trial"), data_root=ROOT / "data",
            encoder_path=Path("encoder"), summary_root=None, checkpoint_root=None,
            resume=False,
        )
        with patch.dict("os.environ", {"CUDA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"}):
            jobs = plan(args)
        self.assertEqual([job["role"] for job in jobs], [
            "1d_only", "2d_only", "concat_mlp", "full", "concat_mlp_no_conv",
            "attn_to_seq", "seq_to_attn", "bprna_new_tr1",
        ])
        for i, job in enumerate(jobs):
            self.assertEqual(job["gpus"], [str(i)])
            c = job["settings"]
            self.assertEqual(c["model"]["use_local_smoothing"], i != 4)
            self.assertEqual(c["model"].get("gate_direction"), job["role"] if i in (5, 6) else None)
            self.assertTrue(c["model"]["multitask"]["pairedness"]["enabled"])
            self.assertTrue(c["model"]["multitask"]["pair_type"]["enabled"])
            self.assertEqual(c["data"]["batch_size"], 8)
            self.assertEqual(c["data"]["eval_batch_size"], 4)
            self.assertTrue(c["data"]["covariation_augmentation"]["enabled"])
            self.assertEqual(c["data"]["train_datasets"][0]["name"],
                             "depfold-bprna-tr1" if i == 7 else "bprna-spot0-train")
            self.assertEqual(c["data"]["val_datasets"][0]["name"], "bprna-spot0-val")
            self.assertEqual(c["data"]["test_datasets"][0]["name"],
                             "bprna-new-test" if i == 7 else "bprna-spot0-test")
            t = c["train"]
            epochs = 40 if i == 7 else 100
            self.assertEqual(t["num_epochs"], epochs)
            self.assertEqual(t["checkpoint_every_n_epochs"], epochs)
            self.assertIsNone(t.get("stop_after_epoch"))
            self.assertFalse(t.get("staged_training", False))
            self.assertFalse(t.get("resume_from"))
            self.assertFalse(t["early_stopping"]["enabled"])
            self.assertTrue(t["pack_valid_pairs"])
            self.assertEqual(t["encoder_freeze_epochs"], 3)
            self.assertEqual(t["eval_every_n_epochs"], 5)
            self.assertEqual(t["test_every_n_epochs"], 5)
            self.assertFalse(t["test_best_at_end"])
            self.assertTrue(c["eval"]["save_periodic_results"])
            self.assertFalse(c["eval"]["periodic_test_threshold_scan"])
            self.assertTrue(c["eval"]["greedy_logit_ranking"])
            self.assertTrue(c["eval"]["threshold_tie_prefer_higher"])

    def test_p2_single_direction_gates(self):
        from bgmfold.models.fusion_ablation import build_discriminative_contact_map_model
        from bgmfold.training.run import ONE_WAY

        for direction in ONE_WAY:
            with self.subTest(direction=direction), patch.object(
                models, "RNAEncoderFeatureExtractor", return_value=TinyEncoder()
            ):
                model = build_discriminative_contact_map_model({
                    "pair_dim": 8, "fusion_mode": "cross_gated", "gate_direction": direction,
                    "multitask": {"enabled": True, "pairedness": {"source": "pair_pool"}},
                }).eval()
                f = model.fusion
                self.assertEqual(f.attn_to_seq is not None, direction == "attn_to_seq")
                self.assertEqual(f.seq_to_attn_gate is not None, direction == "seq_to_attn")
                a, b = torch.randn(10, 8), torch.randn(10, 8)
                x, y = f.seq_norm(a), f.attn_norm(b)
                if direction == "attn_to_seq":
                    scale, bias, gate = f.attn_to_seq(y).chunk(3, -1)
                    x = ((1 + scale.tanh()) * x + bias) * gate.sigmoid()
                else:
                    y = y * f.seq_to_attn_gate(x).sigmoid()
                torch.testing.assert_close(f(a, b, a.new_ones(())), f.fuse(torch.cat((x, y, x*y), -1)))
                def predict(packed):
                    model.zero_grad(set_to_none=True)
                    out, mask = multitask_forward(model, ["GCUAU", "GCGCAUAA"], packed=packed)
                    sum(v.square().mean() for v in out.values()).backward()
                    return out, mask, {k: p.grad for k, p in model.named_parameters() if p.grad is not None}

                torch.testing.assert_close(predict(False), predict(True), atol=1e-5, rtol=1e-4)

    def test_packed_variants(self):
        from bgmfold.training.run import CONCAT_NO_CONV, ROLES

        for role, (fusion, paired, types) in {**ROLES, CONCAT_NO_CONV: ROLES["concat_mlp"]}.items():
            with self.subTest(role=role), patch.object(
                models, "RNAEncoderFeatureExtractor", return_value=TinyEncoder()
            ):
                model = models.DiscriminativeContactMapPredictor(
                    pair_dim=8, fusion_mode=fusion, use_local_smoothing=role != CONCAT_NO_CONV,
                    multitask={
                        "enabled": paired or types,
                        "pairedness": {"enabled": paired, "source": "pair_pool"},
                        "pair_type": {"enabled": types},
                    },
                ).eval()
                def predict(packed):
                    model.zero_grad(set_to_none=True)
                    out, mask = multitask_forward(model, ["A"*9, "U"*4, "A"*5], packed=packed)
                    sum(x.square().mean() for x in out.values()).backward()
                    grads = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
                    return out, mask, grads

                dense, packed = predict(False), predict(True)
                self.assertEqual("pairedness_logits" in packed[0], paired)
                self.assertEqual("pair_type_logits" in packed[0], types)
                torch.testing.assert_close(dense, packed, atol=1e-5, rtol=1e-4)

    def test_concat_no_conv_keeps_projection_and_symmetric_head_input(self):
        import yaml
        from bgmfold.training.run import ROOT, configure

        base = yaml.safe_load((ROOT / "configs/train_bprna_cptm.yaml").read_text())
        for role in ("concat_mlp_no_conv", "concat_mlp"):
            cfg = configure(base, role, ROOT, ROOT / role, ROOT / "data")["model"]
            with patch.object(models, "RNAEncoderFeatureExtractor", return_value=TinyEncoder()):
                model = models.build_discriminative_contact_map_model(dict(cfg, pair_dim=8)).eval()
            self.assertIsInstance(model.fusion, models.SimplePairFusion)
            self.assertEqual(model.attn_proj.kernel_size, (1, 1))
            self.assertEqual(model.local_smoother is None, role == "concat_mlp_no_conv")
            if model.local_smoother is not None:
                continue
            features = []
            model.head.register_forward_pre_hook(lambda _, inputs: features.append(inputs[0]))
            sequences = ["ACGUA", "CCG"]
            x, a, mask = model.rnafm(sequences)
            x = model.seq_proj(x)
            fused = model.fusion(
                (x[:, :, None] + x[:, None, :]) * 0.5, model.attn_proj(a).permute(0, 2, 3, 1),
                (mask[:, :, None] & mask[:, None, :]).unsqueeze(-1),
            )
            expected = (fused + fused.transpose(1, 2)) * 0.5
            for packed in (False, True):
                out, _ = multitask_forward(model, sequences, packed=packed)
                self.assertEqual(set(out), {"contact_logits", "pairedness_logits", "pair_type_logits"})
                torch.testing.assert_close(features.pop(), expected)

    def test_split_and_fusion_cost(self):
        lengths = [80, 410, 120, 95, 350, 110, 75, 130]
        groups = dynamic_groups(lengths)
        self.assertEqual([width for _, width in groups], [131, 410])
        self.assertEqual(sorted(i for ids, _ in groups for i in ids), list(range(8)))
        self.assertEqual(dynamic_groups([6]), [([0], 6)])
        self.assertEqual(dynamic_groups([7, 7]), [([0, 1], 7)])
        macs = {"encoder_token": 3, "encoder_pair": 2, "nucleotide": 4, "pair": 10, "fusion": 9}
        results = [
            estimate([lengths], 1, macs, 100, dynamic=d, packed=p)
            for d, p in ((False, False), (True, False), (False, True), (True, True))
        ]
        self.assertEqual(len({r["useful_tflops"] for r in results}), 1)
        self.assertEqual(results[1]["fusion_cells"], 6 * 131**2 + 2 * 410**2)
        self.assertEqual(results[2]["fusion_padding_pct"], 0)
        self.assertGreater(results[2]["pair_padding_pct"], 0)
        self.assertLess(results[-1]["padded_tflops"], min(r["padded_tflops"] for r in results[:-1]))

    def test_original_batch_losses_and_gradients(self):
        torch.manual_seed(17)
        with patch.object(models, "RNAEncoderFeatureExtractor", return_value=TinyEncoder()):
            model = models.DiscriminativeContactMapPredictor(
                pair_dim=8, multitask={"enabled": True, "pairedness": {"source": "pair_pool"}}
            ).eval()
        model.local_smoother.norm.bias.data.uniform_(-0.3, 0.3)
        sizes = torch.tensor([6, 15, 5, 18, 6, 8, 7, 5])
        mask = torch.arange(18)[None, :] < sizes[:, None]
        kind = torch.full((8, 18, 18), -1, dtype=torch.long)
        for i in (1, 3):
            kind[i, 0, sizes[i] - 1] = kind[i, sizes[i] - 1, 0] = i
        contact = (kind >= 0).float()
        batch = {
            "ids": list(range(8)),
            "sequences": ["A" * n for n in sizes.tolist()],
            "mask": mask,
            "contact_map": contact,
            "paired_tokens": contact.amax(-1),
            "pair_type_map": kind,
        }
        cfg = {
            "focal_gamma": 1.0,
            "pos_weight": 200.0,
            "multitask": {"pairedness_weight": 0.1, "pair_type_weight": 0.1},
        }

        def loss(out, b, m):
            return compute_multitask_losses(out, b, m, cfg, 1)

        for split, packed in ((False, False), (True, False), (False, True), (True, True)):
            model.zero_grad(set_to_none=True)
            if split:
                losses, actual_mask = backward_original_batch(
                    model, batch, loss, cfg, 1, torch.device("cpu"), dynamic=True, packed=packed
                )
            else:
                out, actual_mask = multitask_forward(model, batch["sequences"], packed=packed)
                losses = loss(out, batch, actual_mask)
                losses["total"].backward()
            self.assertTrue(torch.equal(mask, actual_mask))
            grads = {k: v.grad.clone() for k, v in model.named_parameters()}
            if not split and not packed:
                expected_grads = grads
                expected_losses = {k: v.detach() for k, v in losses.items()}
            torch.testing.assert_close(losses, expected_losses, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(grads, expected_grads, atol=2e-6, rtol=1e-4)

    def test_repeats_required(self):
        rows = [
            {"mode": mode, "status": "ok", "seconds_per_step": t}
            for mode, t in zip(MODES, (1, 0.5, 0.8, 0.4), strict=True)
        ] * 2
        self.assertEqual(compare(rows)[1]["speedup"], 2.0)
        with self.assertRaises(ValueError):
            compare(rows[:-1])

    def test_gb16_paired_profiles(self):
        import yaml
        from bgmfold.training.profile_padding import GB16_MODES, parse_args, profile, settings

        options = ["--gb16", "--run", "bs16_pad_check"]
        args = parse_args(options)
        self.assertEqual(args.indices, [0, 1])
        self.assertEqual(args.encoder, Path.home() / "code/model/genbio/0")
        self.assertTrue(args.full_epochs)
        self.assertEqual(parse_args(options + ["--gpus", "5,3"]).indices, [5, 3])
        with patch("sys.stderr"):
            for ids in ("1", "2,2", "0,2,3"):
                with self.assertRaises(SystemExit):
                    parse_args(options + ["--gpus", ids])
        base = yaml.safe_load(profile.BASE.read_text())
        configs = []
        for mode in GB16_MODES:
            cfg = settings(base, args.encoder, Path("profile"),
                           {"index": "0", "source": "dry-run", "peak": None},
                           mode, full_epochs=True, gb16=True)
            self.assertEqual(cfg["data"]["batch_size"], 8)
            self.assertEqual(cfg["train"]["num_epochs"], 2)
            self.assertEqual(cfg["train"]["encoder_freeze_epochs"], 0)
            self.assertFalse(cfg["train"]["dynamic_pair_split"])
            self.assertFalse(cfg["train"]["save_last_checkpoint"])
            self.assertEqual(cfg["train"].pop("pack_valid_pairs"), mode == "packed")
            self.assertEqual(cfg["logging"]["encoder_param_range"], [1_400_000_000, 1_800_000_000])
            self.assertTrue(cfg["logging"]["utilization"]["full_epochs"])
            configs.append(cfg)
        self.assertEqual(*configs)

    def test_gb16_measured_time_and_oom(self):
        from bgmfold.training.profile_padding import GB16_MODES

        rows = [
            dict(mode=mode, status="ok", epoch1_seconds=first, train_seconds=second)
            for mode, first, second in (("baseline", 700, 600), ("packed", 600, 450))
        ]
        packed = compare(rows, full_epochs=True, modes=GB16_MODES, repeats=1)[1]
        self.assertEqual(packed["epoch2_saved_seconds"], 150)
        self.assertEqual(packed["epoch2_reduction_pct"], 25)
        self.assertEqual(packed["two_epochs_seconds"], 1050)
        self.assertEqual(packed["two_epochs_saved_seconds"], 250)
        self.assertAlmostEqual(packed["two_epochs_speedup"], 1300 / 1050)
        rows[0]["status"] = "oom"
        with self.assertRaises(ValueError):
            compare(rows, full_epochs=True, modes=GB16_MODES, repeats=1)

    def test_two_complete_epochs_and_tail(self):
        ids = [str(i) for i in range(10814)]
        batches = [ids[i : i + 8] for i in range(0, len(ids), 8)]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "tensorboard").mkdir()
            records = []
            for epoch in (1, 2):
                window = Window(folder, {"full_epochs": True}, epoch, None)
                loader, steps = window.training_batches(batches)
                self.assertIs(loader, batches)
                self.assertEqual((steps, len(loader[-1])), (1352, 6))
                short, n = Window(folder, {}, epoch, None).training_batches(batches)
                self.assertEqual(len(list(short)), n)
                self.assertEqual(n, (20, 100)[epoch - 1])
                records.append(
                    json.dumps(
                        {
                            "global_step": epoch * steps,
                            "samples": len(ids),
                            "loss": 0.4,
                            "useful_tflops": 10,
                            "train_seconds": 500 + epoch,
                        }
                    )
                )
                path = folder / f"utilization_{epoch}.json"
                data = {
                    "ids": batches,
                    "lengths": [[10] * len(b) for b in batches],
                    "packed_fusion": False,
                    "dynamic_split": False,
                }
                path.write_text(json.dumps(data))
            (folder / "tensorboard/epoch_metrics.jsonl").write_text("\n".join(records))
            jobs = [(folder, None, "baseline")]
            rows = [{"status": "ok"}]
            check_batches(jobs, rows, set(ids))
            self.assertEqual(rows[0], {"status": "ok", "epoch1_seconds": 501})
            batches[-1][-1] = ids[0]
            path.write_text(json.dumps(data))
            check_batches(jobs, rows, set(ids))
            self.assertEqual(rows[0]["status"], "invalid_measurement")

    def test_full_comparison_uses_measured_second_epoch(self):
        rows = [
            {
                "mode": mode,
                "status": "ok",
                "epoch1_seconds": 900,
                "train_seconds": seconds,
                "seconds_per_step": 0.5,
            }
            for mode, seconds in zip(MODES, (600, 800, 480, 790), strict=True)
        ] * 2
        result = compare(rows, full_epochs=True)[2]
        self.assertEqual(result["epoch2_minutes"], 8)
        self.assertEqual(result["speedup"], 1.25)
        self.assertNotIn("train_seconds_1352_est", result)
