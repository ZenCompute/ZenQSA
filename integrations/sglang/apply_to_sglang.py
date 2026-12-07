#!/usr/bin/env python3
"""Install ZenQSA's native SGLang JIT SM120 FP4 prefill kernel into an SGLang checkout."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} /path/to/sglang")
        sys.exit(1)

    sglang_root = Path(sys.argv[1]).resolve()
    src_dir = Path(__file__).resolve().parent

    # 1. Copy CUDA JIT header, Python op, and unit test
    targets = [
        (
            src_dir / "qsa_sm120_fp4_prefill.cuh",
            sglang_root / "python/sglang/kernels/jit/csrc/attention/qsa_sm120_fp4_prefill.cuh",
        ),
        (
            src_dir / "qsa_fp4_prefill_sm120.py",
            sglang_root / "python/sglang/kernels/ops/attention/qsa_fp4_prefill_sm120.py",
        ),
        (
            src_dir / "test_qsa_fp4_prefill_sm120.py",
            sglang_root / "test/registered/kernels/ops/attention/qsa/test_qsa_fp4_prefill_sm120.py",
        ),
    ]
    for src, dst in targets:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"Copied {dst.relative_to(sglang_root)}")

    # 2. Patch environ.py
    p_env = sglang_root / "python/sglang/srt/environ.py"
    txt = p_env.read_text()
    needle = "    SGLANG_QSA_FP4_KV_NATIVE_DECODE = EnvBool(True)\n"
    if "SGLANG_QSA_FP4_KV_SM120_PREFILL" not in txt:
        assert needle in txt, f"Could not find {needle!r} in {p_env}"
        add = (
            needle
            + "    SGLANG_QSA_FP4_KV_SM120_PREFILL = EnvBool(True)\n"
            + "    SGLANG_QSA_FP4_KV_SM120_PREFILL_FP8_PV = EnvBool(False)\n"
        )
        p_env.write_text(txt.replace(needle, add, 1))
        print("Patched python/sglang/srt/environ.py")

    # 3. Register kernel in kernels/ops/attention/__init__.py
    p_init = sglang_root / "python/sglang/kernels/ops/attention/__init__.py"
    txt = p_init.read_text()
    if "attention.qsa_fp4_prefill_sm120" not in txt:
        reg = """
register_kernel(
    KernelSpec(
        op="attention.qsa_fp4_prefill_sm120",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.attention.qsa_fp4_prefill_sm120:qsa_fp4_prefill_sm120",
        capabilities=frozenset({CapabilityRequirement.cuda(min_sm=(12, 0))}),
    )
)
"""
        p_init.write_text(txt + reg)
        print("Patched python/sglang/kernels/ops/attention/__init__.py")

    # 4. Wire into QwenSparseAttnBackend._forward_extend
    p_bk = sglang_root / "python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
    txt = p_bk.read_text()
    if "SGLANG_QSA_FP4_KV_SM120_PREFILL" not in txt:
        imp_old = "from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul\n"
        imp_new = (
            "from sglang.kernels.ops.attention.qsa_fp4_prefill_sm120 import (\n"
            "    QsaFp4PrefillSM120Scratch,\n"
            "    can_use_qsa_fp4_prefill_sm120,\n"
            "    qsa_fp4_prefill_sm120,\n"
            ")\n"
            + imp_old
            + "from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled\n"
        )
        assert imp_old in txt
        txt = txt.replace(imp_old, imp_new, 1)

        init_old = "        self._graph_cu_seqlens_q = None\n"
        init_new = init_old + "        self._sm120_fp4_prefill_scratch: Optional[QsaFp4PrefillSM120Scratch] = None\n"
        assert init_old in txt
        txt = txt.replace(init_old, init_new, 1)

        disp_old = """        if fp4_kv is None:
            k_cache = pool.layer_router.read(layer.layer_id).key()
            v_cache = pool.layer_router.read(layer.layer_id).value()
            kv_scales = (None, None)
        else:
            k_cache, v_cache, kv_scales = fp4_kv
        packed_k, packed_v = pack_qsa_prefill_kv("""

        disp_new = """        if fp4_kv is None:
            k_cache = pool.layer_router.read(layer.layer_id).key()
            v_cache = pool.layer_router.read(layer.layer_id).value()
            kv_scales = (None, None)
        else:
            k_cache, v_cache, kv_scales = fp4_kv
            if (
                envs.SGLANG_QSA_FP4_KV_SM120_PREFILL.get()
                and not is_batch_invariant_mode_enabled()
            ):
                q_contig = q.contiguous()
                if can_use_qsa_fp4_prefill_sm120(
                    q_contig,
                    k_cache,
                    kv_scales[0],
                    v_cache,
                    kv_scales[1],
                    topk_indices,
                    req_to_token,
                    extend_lens,
                    sequence_lens,
                ):
                    if (
                        self._sm120_fp4_prefill_scratch is None
                        or self._sm120_fp4_prefill_scratch.device != q.device
                    ):
                        self._sm120_fp4_prefill_scratch = QsaFp4PrefillSM120Scratch(
                            q.device
                        )
                    output = qsa_fp4_prefill_sm120(
                        q=q_contig,
                        k_codes=k_cache,
                        k_scales=kv_scales[0],
                        v_codes=v_cache,
                        v_scales=kv_scales[1],
                        topk_indices=topk_indices,
                        cu_seqlens_q=cu_seqlens_q,
                        kv_lens=sequence_lens_tensor,
                        req_to_token=req_to_token,
                        req_indices=req_indices,
                        q_lens=extend_lens,
                        kv_lens_cpu=sequence_lens,
                        scale=layer.scaling,
                        scratch=self._sm120_fp4_prefill_scratch,
                        use_fp8_pv=envs.SGLANG_QSA_FP4_KV_SM120_PREFILL_FP8_PV.get(),
                    )
                    return self._pad_extend_output(output, num_output_rows)
        packed_k, packed_v = pack_qsa_prefill_kv("""
        assert disp_old in txt
        txt = txt.replace(disp_old, disp_new, 1)
        p_bk.write_text(txt)
        print("Patched python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py")

    print("\nDone! Launch SGLang with SGLANG_QSA_FP4_KV_SM120_PREFILL=1 (and optional SGLANG_QSA_FP4_KV_SM120_PREFILL_FP8_PV=1).")


if __name__ == "__main__":
    main()
