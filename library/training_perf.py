"""Optional telemetry shared by the two sd-scripts training loops and Anima FT.

Load only the stdlib recorder file, never the other backend's Python packages.
The singleton belongs to the trainer process, not to a model or a DataLoader.
"""
import logging
import os
import runpy
import time
from pathlib import Path


class TrainingPerf:
    recorder = None
    offset = 0

    def start(self, cuda, scale):
        if not os.getenv("K2_PERF_DIR") or os.getenv("RANK", "0") != "0":
            return
        try:
            root = Path(__file__).resolve().parents[1]
            source = root / "vendor/musubi-tuner/src/musubi_tuner/training/perf_recorder.py"
            recorder = runpy.run_path(str(source))["perf"]
            recorder.start(cuda, "init")
            if recorder.enabled:
                self.recorder = recorder
                self.scale = scale
        except Exception:
            # A missing optional vendor file must not break a training job.
            logging.getLogger(__name__).warning("Unable to start performance recorder", exc_info=True)

    def stage(self, name, **fields):
        if self.recorder:
            self.recorder.stage(name, **fields)

    def progress(self, index):
        if self.recorder:
            self.recorder.emit("progress", index=index, image=self.recorder.image)

    def batches(self, source, epoch, count, skip=0):
        if not self.recorder:
            return source
        return self._observe(iter(source), epoch, count, skip)

    def _observe(self, iterator, epoch, count, skip):
        # Preserve the original iterator's indices, cardinality and early exits.
        r = self.recorder
        index = 0
        while True:
            active = skip <= index < count
            if active:
                r.start_micro(self.offset + r.completed + 1, epoch + 1)
            try:
                item = next(iterator)
            except StopIteration:
                return
            if active:
                r.stage("prepare")
            yield item
            index += 1

    def forward(self, latents, embeddings):
        r = self.recorder
        if not r or r.clock is None:
            return
        try:
            h, w = latents.shape[-2:]
            r.bucket = f"{int(w) * self.scale}x{int(h) * self.scale}"
            r.tokens = int(embeddings.shape[-2]) if embeddings is not None else None
            r.emit("shape", bucket=r.bucket, textTokens=r.tokens, micro=r.micro)
        except Exception:
            r.bucket, r.tokens = "", None
            r.dropped += 1
        r.stage("forward")

    def finish(self, accelerator):
        if self.recorder:
            try:
                skipped = bool(accelerator.optimizer_step_was_skipped)
            except Exception:
                skipped = None
            self.recorder.finish(skipped)

    def capture(self):
        # Bind worker-thread copies to the step that submitted them.
        r = self.recorder
        return r.events if r and r.sampled else None

    def transfer(self, owner, block, jobs=None, flat=None):
        if owner is None or owner is not self.capture():
            return
        try:
            size = flat.numel() if flat is not None else sum(t.numel() * t.element_size() for _, _, t, _ in jobs)
            return self.recorder.begin("h2d", block=block, size=size)
        except Exception:
            self.recorder.dropped += 1

    def end(self, token):
        if token and token[0] is self.capture():
            self.recorder.end(token)

    def wait_start(self):
        if self.recorder and self.recorder.sampled:
            return time.perf_counter()

    def wait_end(self, started, block):
        if started is not None:
            r = self.recorder
            elapsed = (time.perf_counter() - started) * 1000
            r.host["submit_wait"] += elapsed
            if r.detail and len(r.host_blocks) < 384:
                r.host_blocks.append([r.stage_name, block, round(elapsed, 4)])


perf = TrainingPerf()
