"""CPU-only exercise of the training recorder, including delayed CUDA event doubles."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'vendor/musubi-tuner/src'))
from musubi_tuner.training.perf_recorder import Recorder


class Event:
    ready = False

    def __init__(self, enable_timing):
        assert enable_timing

    def record(self, stream):
        pass

    def query(self):
        return self.ready

    def elapsed_time(self, other):
        assert other.ready
        return 2.5


class CUDA:
    Event = Event
    is_initialized = staticmethod(lambda: True)
    memory_stats = staticmethod(lambda: {"num_ooms": 0, "num_alloc_retries": 1})
    get_device_properties = staticmethod(lambda device: object())
    current_device = staticmethod(lambda: 0)


class TestRecorder(unittest.TestCase):
    def test_replay(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {
            "K2_PERF_DIR": d, "K2_PERF_MODE": "detail", "K2_PERF_STEP": "451", "RANK": "0"
        }):
            r = Recorder()
            Event.ready = False
            r.start(CUDA, "init")
            for i, batch in enumerate(r.batches([1, 2, 3, 4], 16, 451)):
                r.stage("forward")
                r.stage("backward")
                r.end(r.begin("wait_bwd", block=12))
                r.stage("optimizer")
                if i % 2:
                    r.finish(i == 3)
            self.assertEqual(len(r.groups), 2)
            Event.ready = True
            r.stage("vae")
            r.close()
            events = [json.loads(s) for s in (Path(d)/"trainer.jsonl").read_text().splitlines()]
            steps = [e for e in events if e["type"] == "step"]
            self.assertEqual([(e["step"], e["micro"], e["skipped"]) for e in steps], [(451,2,False),(452,2,True)])
            self.assertNotIn("vae", steps[-1]["hostMs"])
            self.assertEqual([e["gpuMs"]["wait_bwd"] for e in events if e["type"] == "gpu"], [5,5])
            self.assertTrue(all(e["dropped"] == 0 for e in events))

    def test_detail_unlimited(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {
            "K2_PERF_DIR": d, "K2_PERF_MODE": "detail", "K2_PERF_STEP": "10", "RANK": "0"
        }):
            r = Recorder()
            Event.ready = True
            now = [1000.0]
            with patch("musubi_tuner.training.perf_recorder.time.perf_counter", side_effect=lambda: now[0]):
                r.start(CUDA, "init")
                # Simulate 45 steps spanning 450 seconds (> 30 steps and > 120 seconds)
                for step in range(10, 55):
                    r.start_micro(step, 1)
                    r.stage("forward")
                    r.end(r.begin("h2d", block=step % 28, size=1024))
                    now[0] += 10.0
                    r.finish(False)
                r.close()
            events = [json.loads(s) for s in (Path(d) / "trainer.jsonl").read_text().splitlines()]
            gpu_events = [e for e in events if e["type"] == "gpu"]
            self.assertEqual(len(gpu_events), 45)
            self.assertTrue(all(len(e["blocks"]) == 1 for e in gpu_events))

    def test_off(self):
        r = Recorder()
        with patch.dict(os.environ, {"K2_PERF_DIR": ""}):
            r.start(None, "init")
            r.stage("forward")
            self.assertFalse(r.enabled)
            self.assertEqual(r.seq, 0)


if __name__ == "__main__":
    unittest.main()
