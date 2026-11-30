"""Keep the supplied, working RunPod launch recipe from silently drifting."""
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('profile_service', ROOT / 'container/service.py')
service = importlib.util.module_from_spec(spec)
spec.loader.exec_module(service)


class HandoverProfileTests(unittest.TestCase):
    def test_working_launch_recipe(self):
        # Values transcribed from the user's working handover, not discovered
        # from the implementation: changing the serving profile must be deliberate.
        args = service.vllm_args('/snapshot', {'MODEL_PROFILE': 'glm-5.3-flash-rtx6000', 'MAX_MODEL_LEN': '262144'})
        expected = {
            '--host': '127.0.0.1', '--port': '8000',
            '--served-model-name': '12fn/GLM-5.3-Flash-NVFP4-W4A16-2x-RTX-PRO-6000',
            '--tensor-parallel-size': '2', '--dtype': 'bfloat16',
            '--quantization': 'modelopt_mixed', '--moe-backend': 'humming',
            '--attention-backend': 'FLASHINFER_MLA_SPARSE_SM120',
            '--kv-cache-dtype': 'fp8_ds_mla', '--kv-cache-memory-bytes': '2415919104',
            '--gpu-memory-utilization': '0.98', '--max-model-len': '262144',
            '--max-num-seqs': '8', '--reasoning-parser': 'glm47', '--tool-call-parser': 'glm47',
        }
        for flag, value in expected.items():
            self.assertEqual(args[args.index(flag) + 1], value, flag)
        for flag in ('--disable-custom-all-reduce', '--no-enforce-eager', '--enable-auto-tool-choice'):
            self.assertIn(flag, args)
        for flag in ('--cpu-offload-gb', '--max-num-batched-tokens', '--generation-config', '--enforce-eager'):
            self.assertNotIn(flag, args)
        structured = {
            '--additional-config': {'kda_prefill_backend': 'triton'},
            '--kernel-config': {'enable_flashinfer_autotune': False},
            '--compilation-config': {'mode': 0, 'cudagraph_mode': 'FULL_DECODE_ONLY',
                                     'cudagraph_capture_sizes': [1, 2, 4, 8]},
            '--limit-mm-per-prompt': {'image': 0, 'video': 0},
        }
        for flag, value in structured.items():
            self.assertEqual(json.loads(args[args.index(flag) + 1]), value, flag)

    def test_default_qwen_does_not_inherit_glm_tuning(self):
        config = service.model_config({})
        self.assertEqual(config['MODEL_ID'], 'Qwen/Qwen3-Coder-Next-FP8')
        args = service.vllm_args('/snapshot', {})
        self.assertEqual(args[args.index('--max-model-len') + 1], 'auto')
        self.assertEqual(args[args.index('--tool-call-parser') + 1], 'qwen3_coder')
        for flag in ('--reasoning-parser', '--max-num-seqs', '--quantization', '--moe-backend',
                     '--kv-cache-memory-bytes', '--gpu-memory-utilization', '--compilation-config',
                     '--enforce-eager', '--cpu-offload-gb', '--max-num-batched-tokens'):
            self.assertNotIn(flag, args)

    def test_model_id_alone_selects_known_profile(self):
        glm = service.model_config({'MODEL_ID': service.GLM_MODEL})
        self.assertEqual(glm['TOOL_CALL_PARSER'], 'glm47')
        self.assertEqual(glm['TENSOR_PARALLEL_SIZE'], '1')
        bf16 = service.model_config({'MODEL_ID': 'Qwen/Qwen3-Coder-Next'})
        self.assertEqual(bf16['MODEL_REVISION'], 'main')
        self.assertEqual(bf16['TOOL_CALL_PARSER'], 'qwen3_coder')

    def test_glm_does_not_implicitly_select_rtx_backends(self):
        for model in (service.GLM_MODEL, 'example/GLM-5.3-Flash-FP8'):
            args = service.vllm_args('/snapshot', {'MODEL_ID': model})
            for flag in ('--attention-backend', '--kv-cache-memory-bytes', '--kv-cache-dtype',
                         '--compilation-config', '--max-num-seqs', '--gpu-memory-utilization'):
                self.assertNotIn(flag, args)
            self.assertEqual(args[args.index('--tool-call-parser') + 1], 'glm47')
        config = service.model_config({'MODEL_ID': 'example/GLM-5.3-Flash-FP8'})
        self.assertEqual(config['MODEL_REVISION'], 'main')
        self.assertNotIn('MOE_BACKEND', config)
        self.assertNotIn('QUANTIZATION', config)

    def test_custom_model_does_not_inherit_checkpoint_or_backends(self):
        env = {'MODEL_ID': 'example/model', 'TOOL_CALL_PARSER': 'hermes',
               'TENSOR_PARALLEL_SIZE': '4', 'MAX_MODEL_LEN': '65536', 'ARTEX_WORKERS': '6'}
        config = service.model_config(env)
        self.assertEqual(config['MODEL_REVISION'], 'main')
        self.assertEqual(config['SERVED_MODEL_NAME'], 'example/model')
        self.assertEqual(config['MODEL_PROFILE'], 'custom')
        args = service.vllm_args('/snapshot', env)
        self.assertIn('65536', args)
        self.assertIn('4', args)
        self.assertNotIn('--reasoning-parser', args)
        self.assertNotIn('--quantization', args)
        self.assertNotIn('--max-num-seqs', args)  # Workers do not cap vLLM batching.

    def test_alternate_preset_checkpoint_gets_own_revision(self):
        config = service.model_config({'MODEL_PROFILE': 'qwen3-coder-next', 'MODEL_ID': 'example/quant'})
        self.assertEqual(config['MODEL_REVISION'], 'main')
        self.assertEqual(config['TOOL_CALL_PARSER'], 'qwen3_coder')

    def test_invalid_config_fails_before_starting_services(self):
        for env in ({'MODEL_PROFILE': 'typo'}, {'MODEL_ID': 'example/unknown'},
                    {'MAX_MODEL_LEN': '4096'}, {'ARTEX_WORKERS': '0'}, {'ARTEX_WORKERS': '1;DROP'}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                service.model_config(env)

    def test_workers_only_change_when_explicit(self):
        self.assertIsNone(service.worker_count({}))
        self.assertIsNone(service.worker_count({'ARTEX_WORKERS': ''}))
        self.assertEqual(service.worker_count({'ARTEX_WORKERS': '6'}), 6)
        self.assertEqual(service.worker_count({'ARTEX_WORKERS': '1'}), 1)

    def test_none_disables_local_model_configuration(self):
        for value in ('None', 'none', ' NONE '):
            config = service.model_config({'MODEL_ID': value, 'ARTEX_WORKERS': '6'})
            self.assertFalse(service.local_inference_enabled(config))
            self.assertNotIn('MODEL_REVISION', config)
            self.assertNotIn('SERVED_MODEL_NAME', config)
        self.assertTrue(service.local_inference_enabled({}))
        self.assertTrue(service.local_inference_enabled({'MODEL_ID': ''}))

    def test_template_keeps_model_cache_on_workspace_volume(self):
        template = json.loads((ROOT / 'runpod/template.json').read_text())
        self.assertEqual(template['disk'], 100)
        self.assertEqual(template['mounts']['persistent'], {'size': 300, 'path': '/workspace'})
        self.assertEqual(set(template['env']), {'ARTEX_PASSWORD'})


if __name__ == '__main__':
    unittest.main()
