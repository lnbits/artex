"""Parse all serving profiles in the pinned image, without loading weights."""
import sys
sys.path.insert(0, '/opt/runpod')
import service
import vllm.platforms
from vllm.platforms.cpu import CpuPlatform

# This affects only the GPU-free build check, never the serving process.
vllm.platforms._current_platform = CpuPlatform()
from vllm.entrypoints.launchers.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser

parser = make_arg_parser(FlexibleArgumentParser())
for profile, tool_parser, tp in [('qwen3-coder-next', 'qwen3_coder', 1), ('glm-5.3-flash-rtx6000', 'glm47', 2)]:
    args = parser.parse_args(service.vllm_args('/test-model', {'MODEL_PROFILE': profile})[3:])
    assert args.tensor_parallel_size == tp
    assert args.max_model_len == -1, args.max_model_len
    assert args.cpu_offload_gb == 0
    assert args.tool_call_parser == tool_parser
    if profile == 'glm-5.3-flash-rtx6000':
        assert args.max_num_seqs == 8
        assert args.quantization == 'modelopt_mixed'
        assert args.moe_backend == 'humming'
        assert args.kv_cache_dtype == 'fp8_ds_mla'
        assert args.reasoning_parser == 'glm47'
    else:
        assert args.quantization is None
        assert not args.reasoning_parser
custom = parser.parse_args(service.vllm_args('/test-model', {
    'MODEL_ID': 'example/custom', 'TOOL_CALL_PARSER': 'qwen3_coder',
    'MAX_MODEL_LEN': '65536', 'TENSOR_PARALLEL_SIZE': '2', 'MAX_NUM_SEQS': '6',
})[3:])
assert custom.max_model_len == 65536 and custom.max_num_seqs == 6
assert custom.tensor_parallel_size == 2
print('PASS: Qwen, GLM, custom model and automatic context arguments (parser only, no GPU inference)')

generic_glm = parser.parse_args(service.vllm_args('/test-model', {
    'MODEL_ID': 'example/GLM-5.3-Flash-FP8', 'TENSOR_PARALLEL_SIZE': '1',
})[3:])
assert generic_glm.tool_call_parser == generic_glm.reasoning_parser == 'glm47'
assert generic_glm.quantization is None
assert generic_glm.kv_cache_memory_bytes is None
