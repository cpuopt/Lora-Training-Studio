"""Shared trainer telemetry. No torch import, device sync or tensors on the I/O thread."""
import atexit
import json
import os
import queue
import threading
import time
from collections import defaultdict
from functools import wraps
from pathlib import Path


def safe(fn):
    @wraps(fn)
    def guarded(self, *args, **kwargs):
        if self.enabled:
            try:
                return fn(self, *args, **kwargs)
            except Exception:
                self.dropped += 1
        return None
    return guarded


class Recorder:
    def __init__(self):
        self.enabled = self.sampled = False
        self.cuda = None
        self.events = []
        self.current = None
        self.groups = []
        self.step = self.micro = self.dropped = self.seq = self.image = 0
        self.completed = 0
        self.clock = self.last_end = None
        self.stage_name = None
        self.shapes = set()
        self.counts = {}
        self.queue = queue.Queue(2048)
        self.stop = threading.Event()

    def start(self, cuda, phase):
        directory = os.environ.get("K2_PERF_DIR")
        if not directory or self.enabled or os.environ.get("RANK", "0") != "0":
            return
        try:
            self.path = Path(directory) / "trainer.jsonl"
            self.mode = os.environ.get("K2_PERF_MODE", "light")
            self.detail_start = int(os.environ.get("K2_PERF_STEP", "0"))
            self.cuda = cuda
            self.worker = threading.Thread(target=self._write, daemon=True, name="perf-writer")
            self.enabled = True
            self.worker.start()
            atexit.register(self.close)
            self.stage(phase)
        except Exception:
            self.enabled = False

    def _write(self):
        try:
            with self.path.open("a", encoding="utf8", newline="\n") as out:
                while not self.stop.is_set() or not self.queue.empty():
                    try:
                        item = self.queue.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if out.tell() >= 64 * 1024**2:
                        break
                    out.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
                    out.flush()
        except Exception:
            pass
        finally:
            self.enabled = self.sampled = False

    def close(self):
        self.stop.set()
        self.worker.join(timeout=0.8)
        self.enabled = self.sampled = False

    @safe
    def emit(self, kind, **data):
        self.seq += 1
        self.queue.put_nowait(dict(type=kind, pid=os.getpid(), sourceSeq=self.seq,
                                   tsMs=time.time_ns() // 1000000, step=self.step,
                                   dropped=self.dropped, **data))

    @safe
    def memory(self):
        if not self.cuda.is_initialized():
            return
        stats = self.cuda.memory_stats()
        values = {key: stats.get(name) for key, name in (
            ("allocatedBytes", "allocated_bytes.all.current"), ("reservedBytes", "reserved_bytes.all.current"),
            ("peakAllocatedBytes", "allocated_bytes.all.peak"), ("inactiveSplitBytes", "inactive_split_bytes.all.current"))}
        for key, name in (("retryDelta", "num_alloc_retries"), ("oomDelta", "num_ooms")):
            n = stats.get(name)
            old = self.counts.get(key)
            values[key] = n - old if old is not None and n is not None and n >= old else None
            self.counts[key] = n
        props = self.cuda.get_device_properties(self.cuda.current_device())
        self.emit("allocator", gpuUuid=str(getattr(props, "uuid", "")), device=self.cuda.current_device(), **values)

    @safe
    def stage(self, name, **fields):
        now = time.perf_counter()
        if self.clock is not None and self.stage_name:
            self.host[self.stage_name] += (now - self.since) * 1000
        if self.current:
            self.end(self.current)
            self.current = None
        self.since, self.stage_name = now, name
        if name == "denoise":
            self.image += 1
        self.emit("stage", phase=name, image=self.image, **fields)
        if self.sampled and name in ("forward", "backward", "optimizer", "loss"):
            self.current = self.begin(name)
        if self.clock is None and name not in ("idle", "prepare"):
            self.memory()
            self.poll()

    @safe
    def begin(self, name, stream=None, block=None, size=0):
        if self.sampled and len(self.events) < 384 and self.cuda.is_initialized():
            start = self.cuda.Event(enable_timing=True)
            start.record(stream)
            return (self.events, name, start, stream, block, size)

    @safe
    def end(self, token):
        if token:
            events, name, start, stream, block, size = token
            end = self.cuda.Event(enable_timing=True)
            end.record(stream)
            events.append((name, start, end, block, size))

    @safe
    def poll(self):
        for group in self.groups[:]:
            step, events, detail = group
            if not all(b.query() and a.query() for _, a, b, _, _ in events):
                continue
            self.groups.remove(group)
            times = defaultdict(float)
            blocks = []
            total = waits = 0
            for name, a, b, block, size in events:
                ms = a.elapsed_time(b)
                times[name] += ms
                total += size
                waits += int(name.startswith("wait"))
                if detail and block is not None:
                    blocks.append([name, block, round(ms, 4), size])
            self.emit("gpu", measuredStep=step, gpuMs=dict(times), transferBytes=total, waits=waits, blocks=blocks)

    @safe
    def start_micro(self, step, epoch):
        if self.clock is None:
            self.poll()
            self.step, self.epoch = step, epoch
            self.clock = time.perf_counter()
            self.host = defaultdict(float)
            self.host_blocks = []
            self.stage_name = None
            self.events = []
            self.detail = self.mode == "detail" and step >= self.detail_start
            self.sampled = (self.detail or step % 10 == 0) and len(self.groups) < 4
        self.micro += 1
        self.stage("data_wait", epoch=epoch, micro=self.micro)

    def batches(self, loader, epoch, first):
        count = len(loader)
        iterator = iter(loader)
        index = 0
        while True:
            if index < count:
                self.start_micro(first + self.completed, epoch)
            try:
                batch = next(iterator)
            except StopIteration:
                return
            self.stage("prepare")
            yield batch
            index += 1

    @safe
    def reset_for_retry(self):
        """Discard partial timing/events for the current step before replaying an OOM-recovered window."""
        self.current = None
        self.events = []
        self.host = defaultdict(float)
        self.host_blocks = []
        self.stage_name = None
        self.micro = 0

    @safe
    def finish(self, skipped):
        if self.clock is None:
            return
        self.stage("idle")
        now = time.perf_counter()
        elapsed = (now - self.clock) * 1000
        self.clock = None
        self.sampled = False
        shape = getattr(self, "bucket", "")
        if self.events:
            self.groups.append((self.step, self.events, self.detail))
        self.completed += 1
        self.emit("step", epoch=self.epoch, micro=self.micro, skipped=skipped, bucket=shape,
                  textTokens=getattr(self, "tokens", None), cold=self.completed <= 5 or shape not in self.shapes,
                  wallMs=elapsed, cadenceMs=(now - self.last_end)*1000 if self.last_end else None,
                  hostMs=dict(self.host), pending=bool(self.events),
                  **({"hostBlocks": self.host_blocks} if self.host_blocks else {}))
        self.shapes.add(shape)
        self.micro = 0
        self.last_end = now
        self.memory()
        self.poll()

perf = Recorder()
