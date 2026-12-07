"""Zero-edit runtime monkey-patch to accelerate SGLang's QwenSparseAttnBackend on SM120."""

from __future__ import annotations

import logging
import os
import torch
import torch.nn.functional as F

from zen_qsa.ops import (
    QsaFp4PrefillScratch,
    can_use_qsa_fp4_prefill_sm120,
    qsa_fp4_prefill_sm120,
)

logger = logging.getLogger(__name__)
_PATCHED = False


def patch_sglang(use_fp8_pv: bool | None = None) -> bool:
    """Monkey-patch ``QwenSparseAttnBackend._forward_extend`` to bypass ``pack_qsa_prefill_kv``
    and execute ZenQSA's SM120 in-place FP4 prefill kernel directly on the compressed KV pool.

    Call once before launching SGLang workers (or import via ``sitecustomize.py``).
    """
    global _PATCHED
    if _PATCHED:
        return True

    from sglang.srt.layers.attention import qwen_sparse_attn_backend as mod

    orig = mod.QwenSparseAttnBackend._forward_extend
    fp8_flag = (
        use_fp8_pv
        if use_fp8_pv is not None
        else os.environ.get("ZEN_QSA_FP8_PV", "0") in ("1", "true", "True")
    )

    def _patched_forward_extend(
        self,
        q,
        k,
        v,
        layer,
        forward_batch,
        save_kv_cache: bool = True,
        topk_indices=None,
        **kwargs,
    ):
        fp4_kv = self._fp4_kv(layer.layer_id)
        if (
            fp4_kv is not None
            and save_kv_cache
            and topk_indices is not None
            and q.is_cuda
            and not self._is_speculative_paged_mode(forward_batch.forward_mode)
            and getattr(forward_batch, "attn_cp_metadata", None) is None
        ):
            # Commit current-chunk K/V into the FP4 pool, then run in-place SM120 FP4 prefill.
            fused_output = self._try_fused_kv_attention(
                q, k, v, layer, forward_batch, topk_indices
            )
            if fused_output is not None:
                return fused_output
            self.kv_layers.layer(layer.layer_id).store(
                layer, forward_batch.out_cache_loc, k, v
            )
            q_3d = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
            num_output_rows = q_3d.shape[0]
            num_valid_rows = topk_indices.shape[0]
            q_valid = q_3d[:num_valid_rows].contiguous()
            idx_i32 = topk_indices.to(torch.int32).contiguous()
            extend_lens = [int(x) for x in forward_batch.extend_seq_lens_cpu]
            sequence_lens = [int(x) for x in forward_batch.seq_lens_cpu]
            req_to_token = self.req_to_token_pool.req_to_token
            req_indices = forward_batch.req_pool_indices
            if self._kv_shard_pool is not None:
                req_to_token = self._resolve_metadata(forward_batch).kv_shard_slot_table
                req_indices = torch.arange(
                    req_to_token.shape[0], dtype=req_indices.dtype, device=q.device
                )
            k_cache, v_cache, kv_scales = fp4_kv
            if can_use_qsa_fp4_prefill_sm120(
                q_valid,
                k_cache,
                kv_scales[0],
                v_cache,
                kv_scales[1],
                idx_i32,
                req_to_token,
                extend_lens,
                sequence_lens,
            ):
                cu_seqlens_q = F.pad(
                    forward_batch.extend_seq_lens.to(q.device, dtype=torch.int32).cumsum(0),
                    (1, 0),
                ).contiguous()
                kv_lens_t = torch.tensor(sequence_lens, dtype=torch.int32, device=q.device)
                scratch = getattr(self, "_zen_qsa_scratch", None)
                if scratch is None or scratch.device != q.device:
                    scratch = QsaFp4PrefillScratch(q.device)
                    self._zen_qsa_scratch = scratch
                out = qsa_fp4_prefill_sm120(
                    q=q_valid,
                    k_codes=k_cache,
                    k_scales=kv_scales[0],
                    v_codes=v_cache,
                    v_scales=kv_scales[1],
                    topk_indices=idx_i32,
                    cu_seqlens_q=cu_seqlens_q,
                    kv_lens=kv_lens_t,
                    req_to_token=req_to_token,
                    req_indices=req_indices,
                    q_lens=extend_lens,
                    kv_lens_cpu=sequence_lens,
                    scale=layer.scaling,
                    scratch=scratch,
                    use_fp8_pv=fp8_flag,
                )
                return self._pad_extend_output(out, num_output_rows)
            # Fall back cleanly (KV already stored, so pass save_kv_cache=False? No, FP4 check requires save_kv_cache=True)
            # Only reachable if contract failed (e.g. non-16x256 model).
        return orig(
            self,
            q,
            k,
            v,
            layer,
            forward_batch,
            save_kv_cache=save_kv_cache,
            topk_indices=topk_indices,
            **kwargs,
        )

    mod.QwenSparseAttnBackend._forward_extend = _patched_forward_extend
    _PATCHED = True
    logger.info("ZenQSA: patched SGLang QwenSparseAttnBackend (use_fp8_pv=%s)", fp8_flag)
    return True
