"""Python interface, JIT/AOT loader, and NVFP4 KV helpers for ZenQSA."""

from __future__ import annotations

import functools
import os
from pathlib import Path
from typing import List, Optional, Tuple

import torch

HQ = 16
HKV = 2
HD = 256
G = 8
BLK = 4
LOG2E = 1.4426950408889634
WIDE_BLOCKS = 1 << 30
MAX_CONTEXT_TOKENS = 262144
MAX_UCAP = 4096
MAX_SPLIT = 32
DIRECT_MAX_ROWS = 64
DIRECT_MAX_KEYS = 256


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def is_sm120_available(device: Optional[torch.device] = None) -> bool:
    if not torch.cuda.is_available():
        return False
    if device is not None and torch.device(device).type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return major == 12 and minor in (0, 1)


@functools.lru_cache(maxsize=1)
def _load_ext():
    try:
        import zen_qsa._C as ext

        return ext
    except ImportError:
        pass

    from torch.utils.cpp_extension import load

    csrc_dir = Path(__file__).resolve().parent.parent / "csrc"
    if not csrc_dir.exists():
        raise RuntimeError(f"ZenQSA CUDA sources not found at {csrc_dir}")
    major, minor = torch.cuda.get_device_capability()
    arch_flag = (
        "-gencode=arch=compute_120a,code=sm_120a"
        if (major, minor) == (12, 0)
        else "-gencode=arch=compute_120f,code=sm_120f"
    )
    return load(
        name="zen_qsa_sm120_ext",
        sources=[str(csrc_dir / "torch_bindings.cu")],
        extra_include_paths=[str(csrc_dir)],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "--use_fast_math",
            "--maxrregcount=255",
            arch_flag,
        ],
    )


class QsaFp4PrefillScratch:
    """Lazy high-water-mark scratch buffers for SM120 FP4 tile-union prefill."""

    def __init__(self, device: torch.device) -> None:
        self.device = torch.device(device)
        self.num_sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.bitmap = torch.zeros(0, dtype=torch.int32, device=self.device)
        self.uid = torch.empty(0, dtype=torch.int32, device=self.device)
        self.umask = torch.empty(0, dtype=torch.int32, device=self.device)
        self.ucnt = torch.empty(0, dtype=torch.int32, device=self.device)
        self.tinfo = torch.empty(0, dtype=torch.int32, device=self.device)
        self.counter = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.part_acc = torch.empty(0, dtype=torch.float32, device=self.device)
        self.part_ml = torch.empty(0, dtype=torch.float32, device=self.device)
        self.empty_f32 = torch.empty(0, dtype=torch.float32, device=self.device)

    def ensure(self, n_tiles: int, nb: int, ucap: int, nsplit: int) -> None:
        bm_need = n_tiles * nb
        if bm_need > self.bitmap.numel():
            self.bitmap = torch.zeros(bm_need, dtype=torch.int32, device=self.device)
        u_need = n_tiles * ucap
        if u_need > self.uid.numel():
            self.uid = torch.empty(u_need, dtype=torch.int32, device=self.device)
            self.umask = torch.empty(u_need, dtype=torch.int32, device=self.device)
        if n_tiles > self.ucnt.numel():
            self.ucnt = torch.empty(n_tiles, dtype=torch.int32, device=self.device)
            self.tinfo = torch.empty(2 * n_tiles, dtype=torch.int32, device=self.device)
        if nsplit > 1:
            part_slots = n_tiles * HKV * nsplit
            acc_need = part_slots * (64 * HD)
            ml_need = part_slots * (64 * 2)
            if acc_need > self.part_acc.numel():
                self.part_acc = torch.empty(acc_need, dtype=torch.float32, device=self.device)
                self.part_ml = torch.empty(ml_need, dtype=torch.float32, device=self.device)


def _choose_nsplit(n_tiles: int, num_sms: int) -> int:
    target = 2 * num_sms
    nsplit = 1
    while n_tiles * HKV * nsplit * 2 <= target and nsplit < MAX_SPLIT:
        nsplit *= 2
    return nsplit


def can_use_qsa_fp4_prefill_sm120(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_codes: torch.Tensor,
    v_scales: torch.Tensor,
    topk_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    q_lens: List[int],
    kv_lens_cpu: List[int],
) -> bool:
    if not is_sm120_available(q.device):
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    T = q.shape[0]
    if T == 0 or not q_lens or sum(q_lens) != T or len(q_lens) != len(kv_lens_cpu):
        return False
    max_k = max(kv_lens_cpu, default=0)
    if max_k <= 0 or max_k > MAX_CONTEXT_TOKENS:
        return False
    if any(ql <= 0 or ql > kl for ql, kl in zip(q_lens, kv_lens_cpu)):
        return False
    if (
        q.dtype != torch.bfloat16
        or q.ndim != 3
        or tuple(q.shape[1:]) != (HQ, HD)
        or not q.is_contiguous()
    ):
        return False
    if (
        k_codes.dtype != torch.uint8
        or v_codes.dtype != torch.uint8
        or k_codes.ndim != 3
        or tuple(k_codes.shape[1:]) != (HKV, HD // 2)
        or v_codes.shape != k_codes.shape
        or not k_codes.is_contiguous()
        or not v_codes.is_contiguous()
    ):
        return False
    expected_scale_shape = (k_codes.shape[0], HKV, HD // 16)
    if (
        k_scales.dtype != torch.uint8
        or v_scales.dtype != torch.uint8
        or tuple(k_scales.shape) != expected_scale_shape
        or tuple(v_scales.shape) != expected_scale_shape
        or not k_scales.is_contiguous()
        or not v_scales.is_contiguous()
    ):
        return False
    if (
        topk_indices.dtype != torch.int32
        or topk_indices.ndim != 2
        or topk_indices.shape[0] != T
        or topk_indices.shape[1] <= 0
        or not topk_indices.is_contiguous()
    ):
        return False
    if (
        req_to_token.dtype != torch.int32
        or req_to_token.ndim != 2
        or req_to_token.shape[1] < max_k
        or not req_to_token.is_contiguous()
    ):
        return False
    return all(t.data_ptr() % 16 == 0 for t in (q, k_codes, k_scales, v_codes, v_scales))


def qsa_fp4_prefill_sm120(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_codes: torch.Tensor,
    v_scales: torch.Tensor,
    topk_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    q_lens: List[int],
    kv_lens_cpu: List[int],
    scale: float = HD**-0.5,
    scratch: Optional[QsaFp4PrefillScratch] = None,
    use_fp8_pv: bool = False,
    nsplit: Optional[int] = None,
) -> torch.Tensor:
    """In-place NVFP4-pool QSA sparse prefill attention on SM120/SM121."""
    if scratch is None:
        scratch = QsaFp4PrefillScratch(q.device)
    T = q.shape[0]
    max_k = max(kv_lens_cpu)
    topk = topk_indices.shape[1]
    direct = T <= DIRECT_MAX_ROWS and min(topk, max_k) <= DIRECT_MAX_KEYS
    n_tiles = sum(_cdiv(ql, G) for ql in q_lens)
    nb = _cdiv(max_k, BLK)
    ucap = ((min(nb, MAX_UCAP) + 3) // 4) * 4
    if nsplit is None:
        nsplit = 1 if direct else _choose_nsplit(n_tiles, scratch.num_sms)
    if not direct:
        scratch.ensure(n_tiles, nb, ucap, nsplit)

    out = torch.empty_like(q)
    ext = _load_ext()
    ext.qsa_fp4_prefill_sm120(
        q.contiguous(),
        k_codes,
        k_scales,
        v_codes,
        v_scales,
        topk_indices.to(torch.int32).contiguous(),
        cu_seqlens_q.to(torch.int32).contiguous(),
        kv_lens.to(torch.int32).contiguous(),
        req_to_token,
        req_indices.to(torch.int32).contiguous(),
        out,
        scratch.bitmap,
        scratch.uid,
        scratch.umask,
        scratch.ucnt,
        scratch.tinfo,
        scratch.counter,
        scratch.part_acc if nsplit > 1 else scratch.empty_f32,
        scratch.part_ml if nsplit > 1 else scratch.empty_f32,
        n_tiles,
        nb,
        ucap,
        WIDE_BLOCKS,
        nsplit,
        float(scale * LOG2E),
        direct,
        bool(use_fp8_pv),
    )
    return out


# Pure-PyTorch reference NVFP4 (fp4_e4m3_block16) helpers matching SGLang's KV pool format
_E2M1_TABLE = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def quantize_fp4_block16(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., D] tensor into SGLang's fp4_e4m3_block16 (codes uint8 [..., D//2], scales uint8 [..., D//16])."""
    orig_shape = x.shape
    D = orig_shape[-1]
    assert D % 16 == 0
    xf = x.float().reshape(-1, D // 16, 16)
    amax = xf.abs().amax(dim=-1)
    scale_f = (amax / 6.0).clamp(min=2.0**-9, max=448.0).to(torch.float8_e4m3fn)
    scale_u8 = scale_f.view(torch.uint8).reshape(*orig_shape[:-1], D // 16).contiguous()
    s = (xf / scale_f.float().unsqueeze(-1)).clamp(-6.0, 6.0)
    a = s.abs()
    step = torch.where(a < 2.0, 0.5, torch.where(a < 4.0, 1.0, 2.0))
    q = torch.round(a / step) * step * torch.sign(s)
    qa = q.abs()
    mag = torch.where(qa < 2.0, qa * 2.0, torch.where(qa < 4.0, qa + 2.0, qa * 0.5 + 4.0))
    nib = (mag.to(torch.uint8) | ((q < 0).to(torch.uint8) << 3)).reshape(-1, D // 2, 2)
    codes = (nib[..., 0] | (nib[..., 1] << 4)).reshape(*orig_shape[:-1], D // 2).contiguous()
    return codes, scale_u8


def dequantize_fp4_block16(
    codes: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """Dequantize SGLang's fp4_e4m3_block16 (codes, scales) back to floating point."""
    lut = _E2M1_TABLE.to(codes.device)
    lo = lut[(codes & 0x0F).long()]
    hi = lut[((codes >> 4) & 0x0F).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(*codes.shape[:-1], -1, 16)
    sc = scales.view(torch.float8_e4m3fn).float().unsqueeze(-1)
    return (vals * sc).reshape(*codes.shape[:-1], codes.shape[-1] * 2).to(out_dtype)
