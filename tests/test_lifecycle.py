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
    def run_bootstrap(self, health_error=None, current_llm=None, actual_context=262144):
        def response(url, *args, **kwargs):
            if url.endswith('/api/auth/status'):
                return {'initialized': True}
            if url.endswith('/api/auth/login'):
                return {'token': 'test-token'}
            if url.endswith('/api/llm'):
                return current_llm or {}
            if url.endswith('/v1/models'):
                return {'data': [{'id': 'test-model', 'max_model_len': actual_context}]}
            return {}

        with tempfile.TemporaryDirectory() as directory, \
             patch.object(service, 'RUN', Path(directory)), \
             patch.dict(os.environ, {'MAX_MODEL_LEN': 'auto', 'SERVED_MODEL_NAME': 'test-model',
                                     'GPU_INTEGRATION_TEST': '1',
                                     'ARTEX_REASONING_EFFORT': 'low'}, clear=True), \
             patch.object(service, 'private_config', return_value={'password': 'test', 'vllm_key': 'test'}), \
             patch.object(service, 'request', side_effect=response) as request, \
             patch.object(service, 'restore_artex_defaults'), \
             patch.object(service, 'apply_worker_override'), \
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
            self.assertFalse(any(call.args[0].endswith('/api/settings') for call in request.call_args_list))
            return [call.args[1] for call in request.call_args_list
                    if call.args[0].endswith('/api/llm') and len(call.args) > 1]


    def test_failed_acceptance_keeps_health_watchdog_running(self):
        self.run_bootstrap()

    def test_service_failure_still_fails_after_acceptance_failure(self):
        self.run_bootstrap(RuntimeError('model unavailable'))

    def test_legacy_environment_does_not_force_reasoning(self):
        writes = self.run_bootstrap()
        self.assertEqual(len(writes), 1)
        self.assertNotIn('reasoning_effort', writes[0])

    def test_restart_preserves_configured_model_preferences(self):
        current = {'configured': True, 'provider': 'openai', 'model': 'test-model',
                   'base_url': service.VLLM + '/v1', 'context_window_k': 262,
                   'reasoning_effort': 'high', 'rate_per_minute': 12}
        self.assertEqual(self.run_bootstrap(current_llm=current), [])

    def test_context_alignment_preserves_model_preferences(self):
        current = {'configured': True, 'provider': 'openai', 'model': 'test-model',
                   'base_url': service.VLLM + '/v1', 'context_window_k': 200,
                   'reasoning_effort': 'high', 'rate_per_minute': 12}
        writes = self.run_bootstrap(current_llm=current)
        self.assertEqual(len(writes), 1)
        self.assertEqual(writes[0]['context_window_k'], 262)
        self.assertEqual(writes[0]['reasoning_effort'], 'high')
        self.assertEqual(writes[0]['rate_per_minute'], 12)

    def test_automatic_context_uses_engine_reported_capacity(self):
        writes = self.run_bootstrap(actual_context=98304)
        self.assertEqual(writes[0]['context_window_k'], 98)

    def test_context_is_capped_at_legacy_artex_limit(self):
        writes = self.run_bootstrap(actual_context=2097152)
        self.assertEqual(writes[0]['context_window_k'], 1000)

    def test_model_switch_does_not_copy_old_reasoning_preferences(self):
        current = {'configured': True, 'provider': 'openai', 'model': 'old-model',
                   'base_url': service.VLLM + '/v1', 'context_window_k': 262,
                   'reasoning_effort': 'high'}
        writes = self.run_bootstrap(current_llm=current)
        self.assertNotIn('reasoning_effort', writes[0])

    def test_hosted_bootstrap_never_contacts_local_inference_or_rewrites_provider(self):
        def response(url, *args, **kwargs):
            if url.endswith('/api/auth/status'):
                return {'initialized': True}
            if url.endswith('/api/auth/login'):
                return {'token': 'test-token'}
            self.assertFalse(url.startswith(service.VLLM), url)
            self.assertFalse(url.endswith('/api/llm'), url)
            return {}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(service, 'RUN', Path(directory)), \
             patch.dict(os.environ, {'MODEL_ID': 'None', 'GPU_INTEGRATION_TEST': '1'}, clear=True), \
             patch.object(service, 'private_config', return_value={'password': 'test'}), \
             patch.object(service, 'request', side_effect=response), \
             patch.object(service, 'restore_artex_defaults'), \
             patch.object(service, 'apply_worker_override'), \
             patch.object(service, 'wait_for'), \
             patch.object(service.subprocess, 'run') as run, \
             patch.object(service.time, 'sleep', side_effect=StopWatchdog):
            with self.assertRaises(StopWatchdog):
                service.bootstrap()
            run.assert_not_called()
            self.assertTrue((service.RUN / 'ready').exists())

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
