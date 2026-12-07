#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include "qsa_sm120_fp4_prefill.cuh"

void qsa_fp4_prefill_sm120(
    torch::Tensor q,
    torch::Tensor kc,
    torch::Tensor ks,
    torch::Tensor vc,
    torch::Tensor vs,
    torch::Tensor idx,
    torch::Tensor cu_q,
    torch::Tensor kv_lens,
    torch::Tensor r2t,
    torch::Tensor req_idx,
    torch::Tensor out,
    torch::Tensor bitmap,
    torch::Tensor uid,
    torch::Tensor umask,
    torch::Tensor ucnt,
    torch::Tensor tinfo,
    torch::Tensor counter,
    torch::Tensor part_acc,
    torch::Tensor part_ml,
    int64_t n_tiles,
    int64_t nb,
    int64_t ucap,
    int64_t wide_blocks,
    int64_t nsplit,
    double qk_scale,
    bool direct,
    bool use_fp8_pv) {
  TORCH_CHECK(q.dtype() == torch::kBFloat16 && q.is_contiguous(), "q must be contiguous bf16");
  TORCH_CHECK(out.dtype() == torch::kBFloat16 && out.is_contiguous(), "out must be contiguous bf16");
  TORCH_CHECK(kc.dtype() == torch::kUInt8 && kc.is_contiguous(), "kc must be contiguous uint8");
  TORCH_CHECK(ks.dtype() == torch::kUInt8 && ks.is_contiguous(), "ks must be contiguous uint8");
  TORCH_CHECK(vc.dtype() == torch::kUInt8 && vc.is_contiguous(), "vc must be contiguous uint8");
  TORCH_CHECK(vs.dtype() == torch::kUInt8 && vs.is_contiguous(), "vs must be contiguous uint8");
  TORCH_CHECK(idx.dtype() == torch::kInt32 && idx.is_contiguous(), "idx must be contiguous int32");
  TORCH_CHECK(cu_q.dtype() == torch::kInt32 && cu_q.is_contiguous(), "cu_q must be contiguous int32");
  TORCH_CHECK(kv_lens.dtype() == torch::kInt32 && kv_lens.is_contiguous(), "kv_lens must be contiguous int32");
  TORCH_CHECK(r2t.dtype() == torch::kInt32 && r2t.is_contiguous(), "r2t must be contiguous int32");
  TORCH_CHECK(req_idx.dtype() == torch::kInt32 && req_idx.is_contiguous(), "req_idx must be contiguous int32");

  const int num_tokens = static_cast<int>(q.size(0));
  const int num_requests = static_cast<int>(kv_lens.size(0));
  const int topk = static_cast<int>(idx.size(1));
  const int r2t_stride = static_cast<int>(r2t.stride(0));

  sglang::qsa_sm120_fp4::launch_qsa_fp4_prefill_sm120(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
      kc.data_ptr<uint8_t>(),
      ks.data_ptr<uint8_t>(),
      vc.data_ptr<uint8_t>(),
      vs.data_ptr<uint8_t>(),
      idx.data_ptr<int32_t>(),
      cu_q.data_ptr<int32_t>(),
      kv_lens.data_ptr<int32_t>(),
      r2t.data_ptr<int32_t>(),
      req_idx.data_ptr<int32_t>(),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      reinterpret_cast<uint32_t*>(bitmap.data_ptr<int32_t>()),
      uid.data_ptr<int32_t>(),
      umask.data_ptr<int32_t>(),
      ucnt.data_ptr<int32_t>(),
      tinfo.data_ptr<int32_t>(),
      counter.data_ptr<int32_t>(),
      part_acc.numel() > 0 ? part_acc.data_ptr<float>() : nullptr,
      part_ml.numel() > 0 ? part_ml.data_ptr<float>() : nullptr,
      num_tokens,
      num_requests,
      static_cast<int>(n_tiles),
      static_cast<int>(nb),
      static_cast<int>(ucap),
      topk,
      r2t_stride,
      static_cast<int>(wide_blocks),
      static_cast<int>(nsplit),
      static_cast<float>(qk_scale),
      direct,
      use_fp8_pv,
      c10::cuda::getCurrentCUDAStream());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qsa_fp4_prefill_sm120", &qsa_fp4_prefill_sm120,
        "SM120 in-place FP4-pool QSA sparse prefill attention");
}
