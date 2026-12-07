"""Synthetic microbenchmarks for ZenQSA SM120 FP4 QSA sparse prefill."""

from __future__ import annotations

import torch

from zen_qsa import QsaFp4PrefillScratch, qsa_fp4_prefill_sm120, quantize_fp4_block16


def bench_us(fn, warmup: int = 8, rep: int = 25) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    st = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    ed = [torch.cuda.Event(enable_timing=True) for _ in range(rep)]
    for i in range(rep):
        st[i].record()
        fn()
        ed[i].record()
    torch.cuda.synchronize()
    ts = sorted(s.elapsed_time(e) * 1e3 for s, e in zip(st, ed))
    return ts[len(ts) // 2]


def make_correlated_indices(q_lens, kv_lens, topk=2051, swap_per_row=16):
    """Realistic tile-local 4-token block selections (each row retains ~80-95% of previous row's blocks)."""
    rows = []
    for ql, kl in zip(q_lens, kv_lens):
        nb = max(1, kl // 4)
        idx = torch.full((ql, topk), -1, dtype=torch.int32, device="cuda")
        take = min(512, nb)
        # Anchor 400 shared blocks + sliding 112-block window (matches real Qwen4 union density)
        anchors = torch.linspace(0, max(0, nb - 1), steps=min(400, take), device="cuda").long()
        rem = take - anchors.numel()
        for j in range(ql):
            if rem > 0:
                start = (j * swap_per_row) % max(1, nb)
                local = (start + torch.arange(rem, device="cuda")) % nb
                blks = torch.cat([anchors, local])
            else:
                blks = anchors
            blks = torch.unique(blks)[:take]
            toks = (blks[:, None] * 4 + torch.arange(4, device="cuda")[None, :]).reshape(-1)
            idx[j, : toks.numel()] = toks.int()
        rows.append(idx)
    return torch.cat(rows, dim=0)


def main():
    assert torch.cuda.is_available()
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    scratch = QsaFp4PrefillScratch(torch.device("cuda"))
    shapes = [
        ("8k@16k", [8192], [16384], 8),
        ("8k@32k", [8192], [32768], 16),
        ("8k@128k", [8192], [131072], 48),
        ("extend_512@32k", [512], [32768], 16),
        ("turn_200x8@32k", [200] * 8, [32768] * 8, 16),
    ]
    for name, q_lens, kv_lens, drift in shapes:
        T = sum(q_lens)
        max_k = max(kv_lens)
        S = sum(kv_lens) + 64
        q = torch.randn(T, 16, 256, dtype=torch.bfloat16, device="cuda") * 0.5
        kp = torch.randn(min(S, 131072), 2, 256, dtype=torch.bfloat16, device="cuda") * 0.5
        vp = torch.randn(min(S, 131072), 2, 256, dtype=torch.bfloat16, device="cuda") * 0.5
        kc, ks = quantize_fp4_block16(kp)
        vc, vs = quantize_fp4_block16(vp)
        idx = make_correlated_indices(q_lens, kv_lens, swap_per_row=drift)
        cu_q = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0).tolist()), dtype=torch.int32, device="cuda")
        kv_t = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
        r2t = torch.arange(max_k, dtype=torch.int32, device="cuda").unsqueeze(0).repeat(len(q_lens), 1) % kc.shape[0]
        req_idx = torch.arange(len(q_lens), dtype=torch.int32, device="cuda")

        t_ex = bench_us(
            lambda: qsa_fp4_prefill_sm120(
                q, kc, ks, vc, vs, idx, cu_q, kv_t, r2t, req_idx, q_lens, kv_lens,
                scratch=scratch, use_fp8_pv=False
            )
        )
        t_fp8 = bench_us(
            lambda: qsa_fp4_prefill_sm120(
                q, kc, ks, vc, vs, idx, cu_q, kv_t, r2t, req_idx, q_lens, kv_lens,
                scratch=scratch, use_fp8_pv=True
            )
        )
        print(f"  {name:16s} | Exact-V: {t_ex:6.1f} us | FP8-PV: {t_fp8:6.1f} us")


if __name__ == "__main__":
    main()
