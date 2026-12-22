"""CPU-only trainer adapter replay. No torch, models or training environments."""
import json
import os
import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_krea_perf import CUDA, Event


ROOT = Path(__file__).resolve().parents[2]


class TrainingPerfTest(unittest.TestCase):
    def test_resume_accumulation_and_swap(self):
        for prefix, scale in [("", 8), ("vendor/sd-scripts", 16)]:
            with self.subTest(scale=scale), tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                "K2_PERF_DIR": directory, "K2_PERF_MODE": "detail", "K2_PERF_STEP": "452", "RANK": "0"
            }):
                perf = runpy.run_path(str(ROOT / prefix / "library/training_perf.py"))["perf"]
                Event.ready = True
                perf.start(CUDA, scale)
                perf.offset = 450
                seen = []
                for i, batch in perf.batches(enumerate(range(5)), 2, 5, 1):
                    seen.append(batch)
                    if i == 0:
                        continue
                    perf.forward(SimpleNamespace(shape=(1, 16, 768//scale, 1024//scale)), SimpleNamespace(shape=(1, 77, 4)))
                    perf.stage("loss")
                    perf.stage("backward")
                    perf.wait_end(perf.wait_start(), 7)
                    perf.end(perf.transfer(perf.capture(), 7, flat=SimpleNamespace(numel=lambda: 1024)))
                    perf.stage("optimizer")
                    if i % 2 == 0:
                        perf.finish(SimpleNamespace(optimizer_step_was_skipped=i == 4))
                perf.stage("save")
                perf.recorder.close()
                self.assertEqual(seen, list(range(5)))
                rows = [json.loads(s) for s in (Path(directory)/"trainer.jsonl").read_text().splitlines()]
                steps = [e for e in rows if e["type"] == "step"]
                self.assertEqual([(s["step"],s["micro"],s["skipped"]) for s in steps], [(451,2,False),(452,2,True)])
                self.assertEqual((steps[1]["bucket"], steps[1]["textTokens"]), ("1024x768",77))
                self.assertEqual(len(steps[1]["hostBlocks"]), 2)
                self.assertNotIn("save", steps[1]["hostMs"])
                gpu, = [e for e in rows if e["type"] == "gpu"]
                self.assertEqual((gpu["measuredStep"],gpu["transferBytes"]), (452,2048))
                self.assertEqual(gpu["gpuMs"]["forward"], 5)
                self.assertFalse(any(e["dropped"] for e in rows))

    def test_light_across_epochs_and_preview(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
            "K2_PERF_DIR":directory, "K2_PERF_MODE":"light", "RANK":"0"
        }):
            perf = runpy.run_path(str(ROOT / "library/training_perf.py"))["perf"]
            Event.ready = True
            perf.start(CUDA, 8)
            perf.offset = 8
            for epoch in (0, 1):
                for _ in perf.batches(iter([1]), epoch, 1):
                    perf.forward(SimpleNamespace(shape=(1, 16, 1, 64, 80)), None)
                    perf.finish(SimpleNamespace())
                perf.stage("denoise", total=1)
                perf.progress(1)
                perf.stage("vae")
            perf.recorder.close()
            rows = [json.loads(s) for s in (Path(directory)/"trainer.jsonl").read_text().splitlines()]
            self.assertEqual([(r["step"],r["epoch"]) for r in rows if r["type"]=="step"], [(9,1),(10,2)])
            self.assertEqual([r["measuredStep"] for r in rows if r["type"]=="gpu"], [10])
            self.assertEqual([r["image"] for r in rows if r["type"]=="progress"], [1,2])
            self.assertFalse(any("denoise" in r.get("hostMs",{}) for r in rows))

    def test_disabled_or_secondary_rank(self):
        for directory, rank in [("", "0"), ("unused", "1")]:
            with patch.dict(os.environ, {"K2_PERF_DIR":directory,"RANK":rank}):
                perf = runpy.run_path(str(ROOT / "library/training_perf.py"))["perf"]
                perf.start(None, 8)
                self.assertIsNone(perf.recorder)
                original = iter([1, 2])
                self.assertIs(perf.batches(original, 0, 2), original)
