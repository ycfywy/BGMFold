import json
import tempfile
import unittest
from pathlib import Path

import yaml

from bgmfold.training.profile_bprna import BASE, BATCHES, parse_args, recipe, summarize


class TestProfile(unittest.TestCase):
    def test_single_batch_and_sweep(self):
        run = ["--run", "bs650_test"]
        self.assertEqual(parse_args(run + ["--batch", "8"]).batches, [8])
        self.assertEqual(parse_args(run + ["--start-batch", "8"]).batches, [8, 7, 6, 5, 4])
        self.assertEqual(parse_args(run).batches, list(BATCHES))

    def test_fixed_full_configs(self):
        base = yaml.safe_load(BASE.read_text())
        self.assertEqual(list(BATCHES), list(range(16, 3, -1)))
        for size in BATCHES:
            cfg = recipe(base, ".", Path("profile"), size, {"source": "dry-run"})
            self.assertEqual(cfg["data"]["batch_size"], size)
            self.assertEqual(cfg["data"]["batch_mode"], "random_fixed")
            self.assertEqual(
                cfg["data"]["covariation_augmentation"],
                {"seed": 42, "enabled": True, "select": 0.1, "replace": 0.3},
            )
            self.assertEqual(cfg["model"]["fusion_mode"], "cross_gated")
            self.assertTrue(cfg["model"]["multitask"]["pairedness"]["enabled"])
            self.assertTrue(cfg["model"]["multitask"]["pair_type"]["enabled"])
            self.assertEqual(cfg["train"]["num_epochs"], 2)
            self.assertEqual(cfg["train"]["encoder_freeze_epochs"], 0)
            self.assertFalse(cfg["train"]["disable_cudnn_sdp"])
            self.assertFalse(cfg["train"]["pack_valid_pairs"])
            self.assertFalse(cfg["eval"]["save_periodic_results"])
            self.assertFalse(cfg["train"]["save_last_checkpoint"])
            self.assertFalse(cfg["data"]["test_datasets"])
        self.assertEqual(base["train"]["encoder_freeze_epochs"], 3)
        self.assertEqual(base["data"]["batch_size"], 8)

    def test_cudnn_workaround_is_opt_in(self):
        base = yaml.safe_load(BASE.read_text())
        cfg = recipe(base, ".", Path("bs11"), 11, {"source": "dry-run"}, no_cudnn_sdp=True)
        self.assertTrue(cfg["train"]["disable_cudnn_sdp"])
        self.assertEqual(cfg["data"]["batch_size"], 11)
        self.assertTrue(base["train"]["disable_cudnn_sdp"])

    def test_oom_and_partial_are_not_scored(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            log = folder / "launcher.log"
            log.write_text("torch.OutOfMemoryError: CUDA out of memory.")
            self.assertEqual(summarize(folder, 4, 1, 10)["status"], "oom")
            log.write_text(
                "RuntimeError: Expected mha_graph.execute(handle, variant_pack, workspace_ptr.get()).is_good() to be true, but got false."
            )
            self.assertEqual(summarize(folder, 4, 1, 10)["status"], "cudnn_mha_error")
            log.write_text("Other exception")
            self.assertEqual(summarize(folder, 4, 1, 10)["status"], "failed")
            log.write_text("[GB.RNA shard check] PASS")
            metrics = folder / "tensorboard/epoch_metrics.jsonl"
            metrics.parent.mkdir()
            row = {
                "epoch": 1,
                "samples": 10,
                "steps": 3,
                "train_seconds": 20,
                "busy_pct": 87,
                "memory_used_peak_gib": 51,
            }
            metrics.write_text(json.dumps(row) + "\n")
            self.assertEqual(summarize(folder, 4, 0, 10)["status"], "incomplete")
            row.update(epoch=2, train_seconds=15)
            with metrics.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            result = summarize(folder, 4, 0, 10)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["train_seconds"], 15)
            self.assertIsNone(result["sm_active_pct"])
            self.assertEqual(summarize(folder, 4, 0, 11)["status"], "incomplete")


class TestUtilization(unittest.TestCase):
    def test_padding_and_peak(self):
        from bgmfold.training.utilization import estimate, peak_bf16

        macs = {"encoder_token": 1, "encoder_pair": 2, "nucleotide": 3, "pair": 4}
        result = estimate([[2, 4], [2]], 2, macs, 100)
        self.assertAlmostEqual(result["nt_padding_pct"], 20)
        self.assertAlmostEqual(result["pair_padding_pct"], 100 / 3)
        # At length 2, T=4, MACs=4+32+6+16. At length 4, T=6, MACs=6+72+12+64.
        self.assertAlmostEqual(result["useful_tflops"] * 1e12, 3 * (2 * 58 + 154))
        self.assertAlmostEqual(result["padded_tflops"] * 1e12, 3 * (58 + 2 * 154))
        self.assertEqual(result["estimated_mfu_pct"], result["useful_tflops"])
        self.assertIsNone(estimate([[2]], 1, macs, None)["estimated_mfu_pct"])
        self.assertIsNone(peak_bf16("unknown, 143156, 580"))
        self.assertEqual(peak_bf16("NVIDIA H200 NVL, 143156, 580"), 835.5)
        self.assertEqual(peak_bf16("NVIDIA H200", 123), 123)

    def test_gpm_missing(self):
        from bgmfold.training.utilization import dmon_samples

        self.assertFalse(dmon_samples("# gpu sm mem enc dec\n0 99 45 0 0"))
        samples = dmon_samples("# gpu pwr smutil tensorutil drambw\n0 415 96 - 31\n0 400 98 - 25")
        self.assertEqual(samples, {"sm_active_pct": [96, 98], "dram_bw_pct": [31, 25]})

    def test_short_measurement(self):
        args = parse_args(["--run", "bs650_test", "--batch", "8", "--utilization"])
        self.assertTrue(args.no_cudnn_sdp)
        self.assertEqual(args.batches, [8])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "launcher.log").write_text("[GB.RNA shard check] PASS")
            path = folder / "tensorboard/epoch_metrics.jsonl"
            path.parent.mkdir()
            rows = [
                {
                    "epoch": i,
                    "samples": 8 * n,
                    "steps": n,
                    "busy_pct": 99,
                    "memory_used_peak_gib": 104,
                    "useful_tflops": i * 10,
                }
                for i, n in enumerate((20, 100), 1)
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            result = summarize(folder, 8, 0, 10814, short=True)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["useful_tflops"], 20)
            self.assertIsNone(result["tensor_active_pct"])
            self.assertEqual(summarize(folder, 8, 0, 10814)["status"], "incomplete")
