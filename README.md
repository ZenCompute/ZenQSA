# ZenQSA

**In-place NVFP4 QSA sparse prefill CUDA kernels for Qwen4-35B-A3B on NVIDIA Blackwell RTX GPUs (SM120 / SM121)** — with drop-in integration for [SGLang](https://github.com/sgl-project/sglang) (upstream PR: [sgl-project/sglang#55960](https://github.com/sgl-project/sglang/pull/55960)).

ZenQSA combines ideas from [**ZenMargin**](https://github.com/ZenCompute/ZenMargin), [**ZenAttention**](https://github.com/ZenCompute/ZenAttention), and SGLang's tile-union sparse attention framework to read SGLang's default compressed `fp4_e4m3_block16` KV cache pool **directly in place** on RTX 5090 / RTX PRO 6000 Blackwell GPUs — eliminating BF16 KV unpacking (`pack_qsa_prefill_kv`) and accelerating QSA sparse prefill attention by **3.44×–3.90×** inside SGLang (**−11% to −12.4% end-to-end TTFT**, up to **−807 ms at 128K context**) with **100% Needle-in-a-Haystack (32K–128K)** and **zero GSM8K degradation**.

---

## Key Ideas & Architecture

Qwen4-35B-A3B's sparse full-attention (QSA) layers use 16 query heads, 2 KV heads (`GQA=8`), `head_dim=256`, and select 512 4-token blocks (+ up to 3 causal tail tokens = 2,051 keys/row). On Blackwell GPUs, SGLang stores the KV pool in `fp4_e4m3_block16` (128 B E2M1 codes + 16 B UE4M3 scales per token/head), yet prefill previously dequantized the entire prefix into a temporary BF16 buffer and ran Triton sparse GQA.

ZenQSA replaces that path with a self-contained SM120 CUDA pipeline:

1. **Two-Limb Shared-Scale NVFP4 Query Decomposition ([ZenMargin](https://github.com/ZenCompute/ZenMargin))**:
   - Quantizes BF16 `Q` on-the-fly inside the CTA prologue (reusing SMEM, zero extra kernel launch or workspace) into two residual NVFP4 E2M1 limbs sharing one per-row FP32 scale.
   - Executes `Q K^T` directly against the compressed FP4 KV pool on native SM120 block-scaled FP4 Tensor Cores (`mma.sync.aligned.m16n8k64.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3`, ~2000 TFLOPS on RTX 5090).
   - Cuts QK quantization error to ~0.3% relative L2 (vs ~3–5% for single-limb FP4).

2. **Two Value-Path Modes — Exact-V (Default) & FP8-PV ([ZenAttention](https://github.com/ZenCompute/ZenAttention))**:
   - **Exact-V (`use_fp8_pv=False`, default)**: Dequantizes FP4 V directly to FP16 in SMEM (0-conflict layout) and accumulates with `m16n8k16` FP16 Tensor Cores (`BN=32`, `NBUF=3`, 45.9 KB SMEM, 2 CTAs/SM, 0 register spills). Achieves **0.26–0.33% relative L2 error** vs FP32 reference.
   - **FP8-PV (`use_fp8_pv=True`, opt-in)**: Exploits SM120's **full-rate 1003 TFLOPS** `mma.sync.aligned.m16n8k32.f16.e4m3.e4m3.f16` (2× faster than FP32-accumulate FP8 MMA on GeForce Blackwell), using a 0-conflict in-warp 4×4 shuffle-transpose into swizzled FP8 SMEM (`BN=64`, 36.4 KB SMEM, 2 CTAs/SM, only 2 `__syncthreads()` per 64 keys). Applies **ZenAttention's rounded-P softmax denominator** (summing the exact FP8-rounded weights rather than raw `exp2` weights) with `P_SCALE=16.0`, `V_SCALE=0.5` (FP16 accumulator overflow-safe up to `|V| = 128`). Achieves **0.70–1.27% relative L2 error** and **3.90× QSA speedup**.

3. **Zero-Conflict 144 B/Key Split SMEM + 4-Warp 2-CTA/SM Co-Design**:
   - Separates K and V staging into tight `144 B/key` (`128 B codes + 16 B scales`) arrays. Since `144 / 16 = 9` is coprime to 8 banks, `ldmatrix.m8n8.x4` loads K codes with **0 bank conflicts** and 4× fewer LDS instructions.
   - Uses 4 warps (`G=8` query rows × 8 heads/KV-head = 64 rows, 16 rows/warp) so softmax stays entirely warp-local (no shared-memory `P` staging, no cross-warp reductions) and fits **2 CTAs/SM** within SM120's 99 KB shared memory budget.

4. **Self-Contained CUDA Tile-Union + Split-K + In-Place FP4 Fallback**:
   - Full CUDA tile-union builder (`wide` → `scatter` → `compact` with warp `__ballot_sync` compaction, ~93 µs/call vs ~135 µs in Triton, zero host syncs).
   - Automatic split-K (`NSPLIT > 1`) + CUDA merge for short/multi-turn extends (`extend_512@32k`: 1.45–1.52× faster than `NSPLIT=1`).
   - Automatic zero-sync in-place FP4 per-row fallback for tiny prefills or adversarial uncorrelated/wide tiles (zero BF16 unpack buffer ever allocated).

---

## Benchmarks on NVIDIA GeForce RTX 5090 (Qwen4-35B-A3B-NVFP4)

### 1. End-to-End SGLang Prefill TTFT (`RadixArk/Qwen4-35B-A3B-NVFP4`, `chunk=8192`, default `fp4_e4m3_block16` KV cache)

| Prompt Type & Length | Baseline SGLang (`pack` + Triton) | **ZenQSA Exact-V** (default) | **ZenQSA FP8-PV** (opt-in) | End-to-End Speedup |
| --- | ---: | ---: | ---: | ---: |
| Natural text, **8K** | `0.4226 s` | **`0.3729 s`** (`-11.8%`) | **`0.3722 s`** (`-11.9%`) | **1.14×** (−50 ms) |
| Natural text, **32K** | `1.6946 s` | **`1.5072 s`** (`-11.1%`) | **`1.5032 s`** (`-11.3%`) | **1.13×** (−191 ms) |
| Natural text, **64K** | `3.4894 s` | **`3.1032 s`** (`-11.1%`) | **`3.0574 s`** (`-12.4%`) | **1.14×** (−432 ms) |
| Natural text, **128K** | `7.1569 s` | **`6.5047 s`** (`-9.1%`) | **`6.3501 s`** (`-11.3%`) | **1.13×** (−807 ms) |
| Random IDs, **8K** | `0.4294 s` | **`0.3810 s`** (`-11.3%`) | **`0.3764 s`** (`-12.3%`) | **1.14×** (−53 ms) |
| Random IDs, **32K** | `1.7256 s` | **`1.5662 s`** (`-9.2%`) | **`1.5365 s`** (`-11.0%`) | **1.12×** (−189 ms) |
| Random IDs, **128K** | `7.0551 s` | **`6.7772 s`** (`-3.9%`) | **`6.6103 s`** (`-6.3%`) | **1.07×** (−445 ms) |

### 2. SGLang 32K Natural-Text GPU Profiler Breakdown (40 QSA Calls = 10 Layers × 4 Chunks)

| Mode | Total GPU Kernel Time | QSA Prefill Time | QSA % of GPU Time | **QSA Kernel Speedup** |
| --- | ---: | ---: | ---: | ---: |
| Baseline SGLang (`pack_qsa_prefill_kv` + Triton) | `1,660.2 ms` | `252.2 ms` | `15.19%` | `1.00×` |
| **ZenQSA Exact-V** (`union_attn_exact_kernel`) | **`1,482.8 ms`** | **`73.4 ms`** | **`4.95%`** | **`3.44×`** |
| **ZenQSA FP8-PV** (`union_attn_fp8_kernel`) | **`1,471.8 ms`** | **`64.7 ms`** | **`4.39%`** | **`3.90×`** |

### 3. Model Quality Parity (`RadixArk/Qwen4-35B-A3B-NVFP4`, Greedy `temperature=0`)

| Evaluation | Baseline SGLang | **ZenQSA Exact-V** | **ZenQSA FP8-PV** |
| --- | ---: | ---: | ---: |
| **Full GSM8K** (all **1,319** official test problems, 4-shot CoT) | **1237 / 1319 (93.78%)** | **1242 / 1319 (94.16%)** | **1245 / 1319 (94.39%)** |
| **Needle-in-a-Haystack** (32K × 5, 64K × 5, 128K × 3 depths) | **13 / 13 (100.0%)** | **13 / 13 (100.0%)** | **13 / 13 (100.0%)** |
| Real 32K Layer Rel L2 Error vs FP32 (`novel` & `code` L3/L19/L39) | — | `0.26–0.33%` | `0.70–1.27%` |

### 4. Standalone Real-Qwen4 Layer Microbenchmarks (8K Chunk @ 32K Context, Full Pipeline)

| Layer (`dump_full`) | SGLang Baseline | **ZenQSA Exact-V** | **ZenQSA FP8-PV** |
| --- | ---: | ---: | ---: |
| `novel` L03 | `6,495 µs` | `2,610 µs` (`2.49×`, `e=3.16e-3`) | `2,280 µs` (`2.85×`, `e=9.10e-3`) |
| `novel` L19 | `6,495 µs` | `1,917 µs` (`3.39×`, `e=2.70e-3`) | `1,688 µs` (`3.85×`, `e=7.89e-3`) |
| `novel` L39 | `6,495 µs` | `2,764 µs` (`2.35×`, `e=3.11e-3`) | `2,458 µs` (`2.64×`, `e=1.20e-2`) |
| `code` L03 | `6,495 µs` | `2,474 µs` (`2.62×`, `e=3.31e-3`) | `2,184 µs` (`2.97×`, `e=1.15e-2`) |
| `code` L19 | `6,495 µs` | `2,300 µs` (`2.82×`, `e=2.61e-3`) | `2,036 µs` (`3.19×`, `e=7.02e-3`) |
| `code` L39 | `6,495 µs` | `2,291 µs` (`2.83×`, `e=3.20e-3`) | `2,016 µs` (`3.22×`, `e=1.27e-2`) |
| `extend_512@32k` (`nsplit=4`) | — | `224 µs` (`1.52×` vs `nsplit=1`) | `199 µs` (`1.45×` vs `nsplit=1`) |

---

## Quick Start

### Requirements
- NVIDIA Blackwell RTX / Workstation GPU (SM120 / SM121, e.g. RTX 5090, RTX PRO 6000 Blackwell)
- CUDA Toolkit >= 12.8 (tested on CUDA 13.2) & PyTorch >= 2.4

### Install

```bash
git clone https://github.com/ZenCompute/ZenQSA.git
cd ZenQSA

# Option A: JIT build on first call (fastest install)
pip install -e .

# Option B: AOT CUDA extension build
ZEN_QSA_BUILD_EXT=1 pip install -e . --no-build-isolation
```

### Standalone Usage

```python
import torch
from zen_qsa import QsaFp4PrefillScratch, qsa_fp4_prefill_sm120, quantize_fp4_block16

# Q: [T, 16, 256] bf16; K/V pool quantized as fp4_e4m3_block16
kc, ks = quantize_fp4_block16(k_bf16)  # [S, 2, 128] uint8, [S, 2, 16] uint8
vc, vs = quantize_fp4_block16(v_bf16)

scratch = QsaFp4PrefillScratch(torch.device("cuda"))
out = qsa_fp4_prefill_sm120(
    q=q,
    k_codes=kc, k_scales=ks,
    v_codes=vc, v_scales=vs,
    topk_indices=topk_indices,     # [T, 2051] int32
    cu_seqlens_q=cu_seqlens_q,     # [B + 1] int32
    kv_lens=kv_lens,               # [B] int32
    req_to_token=req_to_token,     # [max_reqs, max_ctx] int32
    req_indices=req_indices,       # [B] int32
    q_lens=q_lens,
    kv_lens_cpu=kv_lens_cpu,
    scale=256**-0.5,
    scratch=scratch,
    use_fp8_pv=False,              # True for max-speed FP8-PV mode
)
```

### Run Tests & Benchmarks

```bash
pytest -v tests/test_qsa_sm120.py
python benchmarks/bench_synthetic.py
```

---

## Using ZenQSA with SGLang

See [`integrations/sglang/README.md`](integrations/sglang/README.md) for full details. Two ways to integrate:

1. **Install native SGLang JIT kernel directly into your SGLang checkout**:
   ```bash
   python integrations/sglang/apply_to_sglang.py /path/to/sglang
   ```
   Then launch SGLang normally (enabled by default on SM120; set `SGLANG_QSA_FP4_KV_SM120_PREFILL_FP8_PV=1` for FP8-PV mode).

2. **Zero-edit runtime monkey-patch**:
   ```python
   import zen_qsa
   zen_qsa.patch_sglang(use_fp8_pv=False)
   ```

---

## Related Work & Acknowledgments

Part of [**ZenCompute**](https://github.com/ZenCompute) — *hardware × model co-design*:
- [**ZenQwen-4**](https://github.com/ZenCompute/ZenQwen-4) — one-command RTX 5090 SGLang accelerator combining ZenQSA + ZenMoE (`1.34×–1.44×` TTFT, `194.6 tok/s` `bs=1` decode).
- [**ZenMoE**](https://github.com/ZenCompute/ZenMoE) ([sgl-project/sglang#56196](https://github.com/sgl-project/sglang/pull/56196)) — companion unified SM120 NVFP4 SwiGLU MoE kernel (`4.60×` vs Marlin, `+10–11%` decode vs CUTLASS).
- [**ZenMargin**](https://github.com/ZenCompute/ZenMargin) — shared-scale two-limb NVFP4 query quantization and SM120 block-scaled `m16n8k64` FP4 attention design.
- [**ZenAttention**](https://github.com/ZenCompute/ZenAttention) — rounded-P softmax denominator normalization and SM120 FP8-f16acc PV co-design.
- [**SGLang**](https://github.com/sgl-project/sglang) — Qwen4 QSA `fp4_e4m3_block16` KV cache format and tile-union block-deduplication strategy (PR #55526).

## License

Apache License 2.0. See [LICENSE](LICENSE).
