"""Failure-path checks for local caching; no model weights or network required."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location('service', Path(__file__).resolve().parents[1] / 'container/service.py')
service = importlib.util.module_from_spec(spec)
spec.loader.exec_module(service)

class DownloadTests(unittest.TestCase):
    def run_download(self, free, files):
        download = Mock(side_effect=[files, '/opt/models/hub/models--test/snapshots/pinned'])
        with patch.dict(sys.modules, {'huggingface_hub': SimpleNamespace(snapshot_download=download)}), \
             patch.dict(os.environ, {'MODEL_ID': 'owner/model', 'MODEL_REVISION': 'pinned', 'HF_HOME': '/opt/models',
                                     'HF_HUB_CACHE': '/opt/models/hub', 'DISK_RESERVE_GIB': '25'}, clear=True), \
             patch.object(service, 'private_config', return_value={'hf_token': 'test-secret'}), \
             patch.object(service.shutil, 'disk_usage', return_value=SimpleNamespace(free=free)):
            return service.model_path(), download

    def test_cached_weights_do_not_require_duplicate_free_space(self):
        files = [SimpleNamespace(file_size=184*2**30, will_download=False),
                 SimpleNamespace(file_size=2**20, will_download=True)]
        path, download = self.run_download(26*2**30, files)
        self.assertEqual(path, '/opt/models/hub/models--test/snapshots/pinned')
        self.assertEqual(download.call_count, 2)
        self.assertNotIn('local_dir', download.call_args.kwargs)
        self.assertEqual(download.call_args.kwargs['cache_dir'], '/opt/models/hub')

    def test_insufficient_space_fails_before_large_download(self):
        with self.assertRaisesRegex(RuntimeError, 'Insufficient local disk'):
            self.run_download(200*2**30, [SimpleNamespace(file_size=184*2**30, will_download=True)])

    def test_local_snapshot_avoids_hub_import_and_network(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'config.json').write_text('{}')
            with patch.dict(os.environ, {'MODEL_PATH': directory}, clear=True):
                self.assertEqual(service.model_path(), directory)

    def test_missing_local_snapshot_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {'MODEL_PATH': directory}, clear=True):
                with self.assertRaisesRegex(ValueError, 'complete Hugging Face snapshot'):
                    service.model_path()

if __name__ == '__main__':
    unittest.main()
