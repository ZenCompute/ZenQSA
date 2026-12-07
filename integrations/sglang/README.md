# Integrating ZenQSA into SGLang (RTX 5090 / SM120)

SGLang's default Qwen4-35B-A3B configuration on NVIDIA Blackwell GPUs stores the QSA KV cache in the compressed `fp4_e4m3_block16` format, but during prefill (`QwenSparseAttnBackend._forward_extend`) currently dequantizes the entire context back into a temporary BF16 buffer (`pack_qsa_prefill_kv`) before running Triton sparse GQA.

ZenQSA replaces that path with a self-contained SM120 CUDA kernel that reads the `fp4_e4m3_block16` KV pool directly in place.

## Option 1: Install Directly Into an SGLang Source Tree (Recommended)

Works on `sgl-project/sglang` (`qwen4` branch):

```bash
python integrations/sglang/apply_to_sglang.py /path/to/sglang
```

This installs:
- `python/sglang/kernels/jit/csrc/attention/qsa_sm120_fp4_prefill.cuh`
- `python/sglang/kernels/ops/attention/qsa_fp4_prefill_sm120.py`
- `test/registered/kernels/ops/attention/qsa/test_qsa_fp4_prefill_sm120.py`

and registers `attention.qsa_fp4_prefill_sm120` plus two environment toggles in `python/sglang/srt/environ.py`:

| Environment Variable | Default | Meaning |
| --- | --- | --- |
| `SGLANG_QSA_FP4_KV_SM120_PREFILL` | `1` | Enable in-place SM120 FP4 prefill (bypassing `pack_qsa_prefill_kv`) |
| `SGLANG_QSA_FP4_KV_SM120_PREFILL_FP8_PV` | `0` | Use SM120 FP8-f16acc PV + ZenAttention rounded-P denominator for max speed (`0` = Exact-V FP16 PV, ~0.3% lossless) |

Launch Qwen4-35B-A3B-NVFP4 on RTX 5090:

```bash
# Exact-V mode (default, ~0.3% rel L2 error)
SGLANG_QSA_FP4_KV_SM120_PREFILL=1 \
python -m sglang.launch_server \
  --model-path RadixArk/Qwen4-35B-A3B-NVFP4 \
  --ple-offload-embedding \
  --chunked-prefill-size 8192

# FP8-PV mode (max throughput, ZenAttention rounded-P denominator)
SGLANG_QSA_FP4_KV_SM120_PREFILL=1 \
SGLANG_QSA_FP4_KV_SM120_PREFILL_FP8_PV=1 \
python -m sglang.launch_server \
  --model-path RadixArk/Qwen4-35B-A3B-NVFP4 \
  --ple-offload-embedding \
  --chunked-prefill-size 8192
```

## Option 2: Zero-Edit Runtime Patch

If you installed `zen-qsa` into an existing SGLang Python environment without editing SGLang's files:

```python
import zen_qsa
zen_qsa.patch_sglang(use_fp8_pv=False)  # or True
```
