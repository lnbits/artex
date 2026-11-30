"""Acceptance failures must not take down otherwise healthy services."""
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch
import urllib.error

ROOT = Path(__file__).resolve().parents[1]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

service = load('lifecycle_service', ROOT / 'container/service.py')
with patch.dict(sys.modules, {'service': service}):
    acceptance = load('gpu_acceptance', ROOT / 'tests/gpu-integration.py')

class StopWatchdog(Exception):
    pass

class LifecycleTests(unittest.TestCase):
    def run_bootstrap(self, health_error=None):
        def response(url, *args, **kwargs):
            if url.endswith('/api/auth/status'):
                return {'initialized': True}
            if url.endswith('/api/auth/login'):
                return {'token': 'test-token'}
            if url.endswith('/v1/models'):
                return {'data': [{'id': 'test-model'}]}
            return {}

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(service, 'RUN', Path(directory)), \
             patch.dict(os.environ, {'MAX_MODEL_LEN': '65536', 'SERVED_MODEL_NAME': 'test-model',
                                     'GPU_INTEGRATION_TEST': '1'}, clear=True), \
             patch.object(service, 'private_config', return_value={'password': 'test', 'vllm_key': 'test'}), \
             patch.object(service, 'request', side_effect=response), \
             patch.object(service, 'wait_for'), \
             patch.object(service.subprocess, 'run', return_value=subprocess.CompletedProcess([], 1)), \
             patch.object(service, 'health', side_effect=health_error) as health, \
             patch.object(service.time, 'sleep', side_effect=None if health_error else [None, StopWatchdog()]), \
             redirect_stderr(io.StringIO()) as errors:
            if health_error:
                with self.assertRaisesRegex(RuntimeError, 'Three consecutive readiness checks failed'):
                    service.bootstrap()
                self.assertEqual(health.call_count, 3)
            else:
                with self.assertRaises(StopWatchdog):
                    service.bootstrap()
                health.assert_called_once()
            self.assertIn('Audit capability is not validated', errors.getvalue())

    def test_failed_acceptance_keeps_health_watchdog_running(self):
        self.run_bootstrap()

    def test_service_failure_still_fails_after_acceptance_failure(self):
        self.run_bootstrap(RuntimeError('model unavailable'))

    def test_paused_audit_is_not_paused_twice(self):
        with patch.object(acceptance, 'request') as request:
            acceptance.cleanup_audit({'id': '1', 'status': 'paused'}, 'test-token')
            request.assert_not_called()

    def test_cleanup_conflict_does_not_replace_original_failure(self):
        conflict = urllib.error.HTTPError('http://localhost/control', 409, 'Conflict', {}, None)
        with patch.object(acceptance, 'request', side_effect=conflict), redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(AssertionError, 'original failure'):
                try:
                    raise AssertionError('original failure')
                finally:
                    acceptance.cleanup_audit({'id': '1', 'status': 'running'}, 'test-token')

if __name__ == '__main__':
    unittest.main()
