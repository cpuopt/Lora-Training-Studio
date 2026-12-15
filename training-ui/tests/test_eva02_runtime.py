"""Provider/fallback tests require neither ONNX packages nor model weights."""
import importlib.util
from pathlib import Path
import types
import unittest
import tempfile
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('eva02_tagger', Path(__file__).resolve().parents[2] / 'scripts/eva02_tagger.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class FakeOrt:
    ExecutionMode = types.SimpleNamespace(ORT_SEQUENTIAL='sequential')
    SessionOptions = types.SimpleNamespace

    def __init__(self, providers, fail_init=False, fail_run=False, silent_cpu=False):
        self.available, self.fail_init, self.fail_run, self.silent_cpu = providers, fail_init, fail_run, silent_cpu
        self.created, self.preloaded = [], False

    def get_available_providers(self):
        return self.available

    def preload_dlls(self, **kwargs):
        self.preloaded = kwargs

    def InferenceSession(self, model, sess_options, providers):
        selected = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
        self.created.append((selected, sess_options, providers))
        if self.fail_init and selected != 'CPUExecutionProvider':
            raise RuntimeError('missing CUDA DLL')
        if self.silent_cpu:
            selected = 'CPUExecutionProvider'
        owner = self

        class Session:
            def get_providers(self):
                return [selected]

            def get_inputs(self):
                return [types.SimpleNamespace(name='input')]

            def disable_fallback(self):
                pass

            def run(self, outputs, inputs):
                if owner.fail_run and selected != 'CPUExecutionProvider':
                    raise RuntimeError('GPU out of memory')
                return ['prediction']
        return Session()


class RuntimeTests(unittest.TestCase):
    def test_windows_registers_bundled_cuda_bins_for_lazy_cudnn_loads(self):
        with tempfile.TemporaryDirectory() as root:
            cudnn = Path(root) / 'nvidia' / 'cudnn' / 'bin'
            cublas = Path(root) / 'nvidia' / 'cublas' / 'bin'
            cudnn.mkdir(parents=True)
            cublas.mkdir(parents=True)
            handles = [object(), object()]
            with patch.object(module.sys, 'platform', 'win32'), \
                 patch.object(module.sys, 'path', [root, root]), \
                 patch.object(module.os, 'add_dll_directory', create=True, side_effect=handles) as register, \
                 patch.dict(module.os.environ, {'PATH': 'original-path'}):
                runtime = module.Runtime(FakeOrt(['CUDAExecutionProvider']), 'model.onnx', 'cuda')
                self.assertEqual(runtime.dll_handles, handles)
                self.assertEqual([call.args[0] for call in register.call_args_list], [str(cublas.resolve()), str(cudnn.resolve())])
                self.assertEqual(module.os.environ['PATH'].split(module.os.pathsep),
                                 [str(cublas.resolve()), str(cudnn.resolve()), 'original-path'])

    def test_non_windows_does_not_change_library_paths(self):
        with patch.object(module.sys, 'platform', 'linux'), \
             patch.object(module.os, 'add_dll_directory', create=True) as register:
            self.assertEqual(module.cuda_dll_directories(), [])
            register.assert_not_called()

    def test_cuda_selects_gpu_id_and_preloads_bundled_libraries(self):
        ort = FakeOrt(['CUDAExecutionProvider', 'CPUExecutionProvider'])
        runtime = module.Runtime(ort, 'model.onnx', 'cuda', 2)
        self.assertEqual(runtime.provider, 'CUDAExecutionProvider')
        self.assertEqual(ort.created[0][2][0], ('CUDAExecutionProvider', {'device_id': 2}))
        self.assertEqual(ort.preloaded, {'directory': ''})
        self.assertEqual(runtime.run('pixels'), ['prediction'])

    def test_explicit_cpu_never_requests_a_gpu(self):
        ort = FakeOrt(['CUDAExecutionProvider', 'CPUExecutionProvider'])
        runtime = module.Runtime(ort, 'model.onnx', 'cpu')
        self.assertEqual(runtime.provider, 'CPUExecutionProvider')
        self.assertFalse(ort.preloaded)

    def test_directml_disables_parallel_execution_and_memory_patterns(self):
        ort = FakeOrt(['DmlExecutionProvider', 'CPUExecutionProvider'])
        runtime = module.Runtime(ort, 'model.onnx', 'directml')
        self.assertEqual(runtime.provider, 'DmlExecutionProvider')
        self.assertFalse(ort.created[0][1].enable_mem_pattern)
        self.assertEqual(ort.created[0][1].execution_mode, 'sequential')

    def test_missing_provider_falls_back_with_visible_reason(self):
        runtime = module.Runtime(FakeOrt(['CPUExecutionProvider']), 'model.onnx', 'cuda')
        self.assertEqual(runtime.provider, 'CPUExecutionProvider')
        self.assertIn('unavailable', runtime.warning)

    def test_gpu_initialization_failure_falls_back(self):
        runtime = module.Runtime(FakeOrt(['CUDAExecutionProvider', 'CPUExecutionProvider'], fail_init=True), 'model.onnx', 'cuda')
        self.assertEqual(runtime.provider, 'CPUExecutionProvider')
        self.assertIn('missing CUDA DLL', runtime.warning)

    def test_gpu_inference_failure_retries_on_cpu_and_updates_report(self):
        runtime = module.Runtime(FakeOrt(['CUDAExecutionProvider', 'CPUExecutionProvider'], fail_run=True), 'model.onnx', 'cuda')
        self.assertEqual(runtime.run('pixels'), ['prediction'])
        self.assertEqual(runtime.report()['provider'], 'CPUExecutionProvider')
        self.assertIn('GPU out of memory', runtime.report()['warning'])

    def test_ort_silent_cpu_fallback_is_reported(self):
        runtime = module.Runtime(FakeOrt(['CUDAExecutionProvider', 'CPUExecutionProvider'], silent_cpu=True), 'model.onnx', 'cuda')
        self.assertEqual(runtime.provider, 'CPUExecutionProvider')
        self.assertIn('did not activate', runtime.warning)


if __name__ == '__main__':
    unittest.main()
