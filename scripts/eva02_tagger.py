"""Isolated EVA02 ONNX worker. stdout is JSONL; diagnostics use stderr."""
import argparse
import contextlib
import csv
import json
import os
from pathlib import Path
import sys

REPO = 'SmilingWolf/wd-eva02-large-tagger-v3'
# Pin the model and label table together, rather than following mutable main.
REVISION = 'b25b82a03f7282e41aa2f257a52c7583b710bd1c'


def cuda_dll_directories():
    """Keep bundled CUDA sublibraries discoverable for cuDNN's lazy loads."""
    handles = []
    if sys.platform != 'win32':
        return handles
    directories = []
    # Search only this interpreter's package roots, never the training environment.
    for root in sys.path:
        if not root:
            continue
        nvidia = Path(root) / 'nvidia'
        if nvidia.is_dir():
            directories.extend(str(p.resolve()) for p in sorted(nvidia.glob('*/bin')) if p.is_dir())
    directories = list(dict.fromkeys(directories))
    for directory in directories:
        handles.append(os.add_dll_directory(directory))
    # cuDNN also uses LoadLibrary internally; retain PATH for those lazy loads.
    if directories:
        os.environ['PATH'] = os.pathsep.join([*directories, os.environ.get('PATH', '')])
    return handles


def emit(value):
    print(json.dumps(value, ensure_ascii=False), flush=True)


class Runtime:
    """Prefer the requested GPU provider, with visible CPU fallback like sorter."""
    def __init__(self, ort, model, device='cpu', gpu_id=0):
        self.ort, self.model, self.requested, self.gpu_id = ort, str(model), device, gpu_id
        self.warning = ''
        self.dll_handles = []
        desired = {'cuda': 'CUDAExecutionProvider', 'directml': 'DmlExecutionProvider', 'cpu': 'CPUExecutionProvider'}[device]
        if device == 'cuda' and callable(getattr(ort, 'preload_dlls', None)):
            try:
                self.dll_handles = cuda_dll_directories()
                with contextlib.redirect_stdout(sys.stderr):
                    ort.preload_dlls(directory='')
            except Exception as exc:
                self.warning = f'CUDA/cuDNN preload: {exc}'
        available = ort.get_available_providers()
        if desired not in available:
            self.warning = f'{desired} unavailable; using CPU. {self.warning}'.strip()
            desired = 'CPUExecutionProvider'
        providers = ['CPUExecutionProvider'] if desired == 'CPUExecutionProvider' else [(desired, {'device_id': gpu_id}), 'CPUExecutionProvider']
        try:
            self.session = self.create(providers, desired)
        except Exception as exc:
            if desired == 'CPUExecutionProvider':
                raise
            self.warning = f'GPU initialization failed; using CPU: {exc}'
            self.session = self.create(['CPUExecutionProvider'], 'CPUExecutionProvider')
        if device != 'cpu' and self.provider == 'CPUExecutionProvider' and not self.warning:
            self.warning = 'GPU provider did not activate; using CPU.'

    def create(self, providers, desired):
        options = self.ort.SessionOptions()
        if desired == 'DmlExecutionProvider':
            options.enable_mem_pattern = False
            options.execution_mode = self.ort.ExecutionMode.ORT_SEQUENTIAL
        session = self.ort.InferenceSession(self.model, sess_options=options, providers=providers)
        # Handle failures ourselves so a runtime GPU -> CPU change reaches the UI.
        if callable(getattr(session, 'disable_fallback', None)):
            session.disable_fallback()
        return session

    @property
    def provider(self):
        return self.session.get_providers()[0] if self.session is not None else 'unavailable'

    def report(self):
        return {'provider': self.provider, 'requested': self.requested, 'gpu_id': self.gpu_id, 'warning': self.warning}

    def run(self, pixels):
        name = self.session.get_inputs()[0].name
        try:
            return self.session.run(None, {name: pixels})
        except Exception as exc:
            if self.provider == 'CPUExecutionProvider':
                raise
            self.warning = f'GPU inference failed; using CPU: {exc}'
            # Drop the GPU session before allocating a replacement.
            self.session = None
            self.session = self.create(['CPUExecutionProvider'], 'CPUExecutionProvider')
            return self.session.run(None, {self.session.get_inputs()[0].name: pixels})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'directml'], default='cpu')
    parser.add_argument('--gpu-id', type=int, default=0)
    args = parser.parse_args()
    directory = Path(args.model_dir)
    if args.download:
        from huggingface_hub import hf_hub_download
        for name in ('model.onnx', 'selected_tags.csv'):
            hf_hub_download(REPO, name, revision=REVISION, local_dir=directory)
        emit({'downloaded': True, 'revision': REVISION})
        return

    import numpy as np
    import onnxruntime as ort
    from PIL import Image, ImageOps
    if args.probe:
        import huggingface_hub  # Verify download dependencies as well as inference.
        providers = ort.get_available_providers()
        expected = {'cpu': 'CPUExecutionProvider', 'cuda': 'CUDAExecutionProvider', 'directml': 'DmlExecutionProvider'}[args.device]
        if expected not in providers:
            raise RuntimeError(f'Installed runtime does not provide {expected}: {providers}')
        emit({'ready': True, 'providers': providers, 'version': ort.__version__})
        return
    with (directory / 'selected_tags.csv').open(encoding='utf-8-sig', newline='') as handle:
        labels = list(csv.DictReader(handle))
    runtime = Runtime(ort, directory / 'model.onnx', args.device, args.gpu_id)
    model_input = runtime.session.get_inputs()[0]
    size = model_input.shape[1]
    if not isinstance(size, int) or size <= 0:
        raise ValueError('Unsupported EVA02 input shape')
    if runtime.session.get_outputs()[0].shape[-1] != len(labels):
        raise ValueError('Model and selected_tags.csv do not match')
    if args.check:
        # Creating a session is not sufficient proof of usable CUDA/DML kernels.
        runtime.run(np.zeros((1, size, size, 3), dtype=np.float32))
        emit({'ready': True, 'labels': len(labels), **runtime.report()})
        return
    emit({'ready': True, 'labels': len(labels), **runtime.report()})
    for line in sys.stdin:
        request = json.loads(line)
        try:
            with Image.open(request['path']) as original:
                rgba = ImageOps.exif_transpose(original).convert('RGBA')
                image = Image.new('RGBA', rgba.size, 'white')
                image.alpha_composite(rgba)
                rgb = image.convert('RGB')
                edge = max(rgb.size)
                square = Image.new('RGB', (edge, edge), 'white')
                square.paste(rgb, ((edge - rgb.width) // 2, (edge - rgb.height) // 2))
                square = square.resize((size, size), Image.Resampling.BICUBIC)
                pixels = np.asarray(square, dtype=np.float32)[None, :, :, ::-1].copy()
            scores = runtime.run(pixels)[0][0]
            rows = []
            for label, score in zip(labels, scores):
                category = int(label['category'])
                if category not in (0, 4):
                    continue
                threshold = request['character_threshold'] if category == 4 else request['general_threshold']
                if float(score) >= threshold:
                    rows.append({'tag': label['name'], 'confidence': float(score), 'category': category})
            rows.sort(key=lambda row: row['confidence'], reverse=True)
            if request.get('max_tags', 0):
                rows = rows[:request['max_tags']]
            emit({'tags': rows, **runtime.report()})
        except Exception as exc:
            emit({'error': str(exc), **runtime.report()})


if __name__ == '__main__':
    main()
