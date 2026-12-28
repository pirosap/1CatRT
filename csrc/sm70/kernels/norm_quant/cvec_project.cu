// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Control Vector Orthogonal Projection (+ Optional Fused
// RMSNorm) SM70 Kernel (`--cvec-mode project`).
//
//   For each token row `h = residual_inout[tok, 0..hidden_size]`:
//     dot = sum_j (float(h[j]) * direction[j])
//     h_new[j] = half(float(h[j]) - (scale * dot) * direction[j])
//     residual_inout[tok, j] = h_new[j]
//   When `norm_output != nullptr`:
//     inv_rms = rsqrt(mean(float(h_new[j])^2) + eps)
//     norm_output[tok, j] = half(float(h_new[j]) * inv_rms * w_eff[j])
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "../common/sm70_common.cuh"

namespace {

using onecat::sm70::block_reduce_sum;
using onecat::sm70::check_kernel_launch;

__device__ __forceinline__ float dot_u4_f4(uint4 rv, float4 d0, float4 d1) {
  const float2 h0 = __half22float2(*reinterpret_cast<const half2*>(&rv.x));
  const float2 h1 = __half22float2(*reinterpret_cast<const half2*>(&rv.y));
  const float2 h2 = __half22float2(*reinterpret_cast<const half2*>(&rv.z));
  const float2 h3 = __half22float2(*reinterpret_cast<const half2*>(&rv.w));
  float s = fmaf(h0.x, d0.x, h0.y * d0.y);
  s = fmaf(h1.x, d0.z, s);
  s = fmaf(h1.y, d0.w, s);
  s = fmaf(h2.x, d1.x, s);
  s = fmaf(h2.y, d1.y, s);
  s = fmaf(h3.x, d1.z, s);
  s = fmaf(h3.y, d1.w, s);
  return s;
}

__device__ __forceinline__ uint4 project_u4_f32_to_fp16(uint4 rv, float4 d0,
                                                        float4 d1,
                                                        float neg_alpha) {
  auto proj_pair = [neg_alpha](uint32_t hb, float v0, float v1) -> uint32_t {
    const float2 hf = __half22float2(*reinterpret_cast<const half2*>(&hb));
    const half2 o =
        __floats2half2_rn(fmaf(neg_alpha, v0, hf.x), fmaf(neg_alpha, v1, hf.y));
    return *reinterpret_cast<const uint32_t*>(&o);
  };
  return make_uint4(proj_pair(rv.x, d0.x, d0.y), proj_pair(rv.y, d0.z, d0.w),
                    proj_pair(rv.z, d1.x, d1.y), proj_pair(rv.w, d1.z, d1.w));
}

__device__ __forceinline__ float sum_sq_u4(uint4 v) {
  const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&v.x));
  const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&v.y));
  const float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&v.z));
  const float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&v.w));
  float s = fmaf(f0.x, f0.x, f0.y * f0.y);
  s = fmaf(f1.x, f1.x, s);
  s = fmaf(f1.y, f1.y, s);
  s = fmaf(f2.x, f2.x, s);
  s = fmaf(f2.y, f2.y, s);
  s = fmaf(f3.x, f3.x, s);
  s = fmaf(f3.y, f3.y, s);
  return s;
}

template <bool GemmaStyle>
__device__ __forceinline__ uint4 scale_rms_u4(uint4 xv, uint4 wv,
                                              float inv_rms) {
  auto proc_pair = [inv_rms](uint32_t xb, uint32_t wb) -> uint32_t {
    const float2 xf = __half22float2(*reinterpret_cast<const half2*>(&xb));
    const float2 wf = __half22float2(*reinterpret_cast<const half2*>(&wb));
    const float w0 = GemmaStyle ? (1.0f + wf.x) : wf.x;
    const float w1 = GemmaStyle ? (1.0f + wf.y) : wf.y;
    const half2 o = __floats2half2_rn(xf.x * inv_rms * w0, xf.y * inv_rms * w1);
    return *reinterpret_cast<const uint32_t*>(&o);
  };
  return make_uint4(proc_pair(xv.x, wv.x), proc_pair(xv.y, wv.y),
                    proc_pair(xv.z, wv.z), proc_pair(xv.w, wv.w));
}

template <bool DoNorm, bool GemmaStyle, bool Vec8>
__global__ __launch_bounds__(256, 4) void cvec_project_rms_norm_fp16_kernel(
    half* __restrict__ residual_inout, const float* __restrict__ direction,
    const half* __restrict__ norm_weight, half* __restrict__ norm_output,
    int num_tokens, int hidden_size, float scale, float eps) {
  const int tok = blockIdx.x;
  if (tok >= num_tokens) {
    return;
  }
  __shared__ float smem[8];

  half* r_row = residual_inout + static_cast<size_t>(tok) * hidden_size;

  if constexpr (Vec8) {
    const int vec_h = hidden_size >> 3;
    uint4* r_v = reinterpret_cast<uint4*>(r_row);
    const float4* d_v = reinterpret_cast<const float4*>(direction);

    float dot = 0.0f;
    for (int i = threadIdx.x; i < vec_h; i += 256) {
      const uint4 rv = r_v[i];
      const float4 d0 = __ldg(d_v + (i << 1));
      const float4 d1 = __ldg(d_v + (i << 1) + 1);
      dot += dot_u4_f4(rv, d0, d1);
    }
    dot = block_reduce_sum<8>(dot, smem);
    const float neg_alpha = -(scale * dot);

    [[maybe_unused]] float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < vec_h; i += 256) {
      const uint4 rv = r_v[i];
      const float4 d0 = __ldg(d_v + (i << 1));
      const float4 d1 = __ldg(d_v + (i << 1) + 1);
      const uint4 r_new = project_u4_f32_to_fp16(rv, d0, d1, neg_alpha);
      r_v[i] = r_new;
      if constexpr (DoNorm) {
        sum_sq += sum_sq_u4(r_new);
      }
    }

    if constexpr (DoNorm) {
      sum_sq = block_reduce_sum<8>(sum_sq, smem);
      const float inv_rms =
          rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);
      const uint4* w_v = reinterpret_cast<const uint4*>(norm_weight);
      uint4* o_v = reinterpret_cast<uint4*>(
          norm_output + static_cast<size_t>(tok) * hidden_size);
      for (int i = threadIdx.x; i < vec_h; i += 256) {
        o_v[i] = scale_rms_u4<GemmaStyle>(r_v[i], __ldg(w_v + i), inv_rms);
      }
    }
  } else {
    float dot = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += 256) {
      dot = fmaf(__half2float(r_row[i]), __ldg(direction + i), dot);
    }
    dot = block_reduce_sum<8>(dot, smem);
    const float neg_alpha = -(scale * dot);

    [[maybe_unused]] float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < hidden_size; i += 256) {
      const float h_f = __half2float(r_row[i]);
      const float v_f = __ldg(direction + i);
      const half h_new = __float2half_rn(fmaf(neg_alpha, v_f, h_f));
      r_row[i] = h_new;
      if constexpr (DoNorm) {
        const float h_q = __half2float(h_new);
        sum_sq = fmaf(h_q, h_q, sum_sq);
      }
    }

    if constexpr (DoNorm) {
      sum_sq = block_reduce_sum<8>(sum_sq, smem);
      const float inv_rms =
          rsqrtf(sum_sq / static_cast<float>(hidden_size) + eps);
      half* o_row = norm_output + static_cast<size_t>(tok) * hidden_size;
      for (int i = threadIdx.x; i < hidden_size; i += 256) {
        const float v = __half2float(r_row[i]);
        const float w = __half2float(__ldg(norm_weight + i));
        const float w_eff = GemmaStyle ? (1.0f + w) : w;
        o_row[i] = __float2half_rn(v * inv_rms * w_eff);
      }
    }
  }
}

}  // namespace

extern "C" OnecatStatus onecat_cvec_project_rms_norm_fp16(
    void* residual_inout, const float* direction, const void* norm_weight,
    void* norm_output, int32_t num_tokens, int32_t hidden_size, float scale,
    float eps, bool gemma_style, OnecatStream stream) {
  if (num_tokens == 0) {
    return ONECAT_OK;
  }
  if (num_tokens < 0 || hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_cvec_project_rms_norm_fp16: invalid dimensions");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (residual_inout == nullptr || direction == nullptr) {
    onecat::detail::set_last_error(
        "onecat_cvec_project_rms_norm_fp16: null residual or direction");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool do_norm = (norm_output != nullptr);
  if (do_norm && norm_weight == nullptr) {
    onecat::detail::set_last_error(
        "onecat_cvec_project_rms_norm_fp16: null norm_weight with norm_output");
    return ONECAT_ERR_INVALID_ARG;
  }

  cudaStream_t cu = onecat::detail::unwrap_stream(stream);
  auto* r_ptr = static_cast<half*>(residual_inout);
  const auto* w_ptr = static_cast<const half*>(norm_weight);
  auto* o_ptr = static_cast<half*>(norm_output);

  const bool aligned_rd =
      ((hidden_size & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(r_ptr) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(direction) & 15u) == 0u);
  const bool aligned_wo =
      !do_norm ||
      (((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u) &&
       ((reinterpret_cast<uintptr_t>(o_ptr) & 15u) == 0u));
  const bool vec8 = aligned_rd && aligned_wo;

  const dim3 grid(static_cast<unsigned int>(num_tokens));
  if (!do_norm) {
    if (vec8) {
      cvec_project_rms_norm_fp16_kernel<false, false, true><<<grid, 256, 0, cu>>>(
          r_ptr, direction, nullptr, nullptr, num_tokens, hidden_size, scale,
          eps);
    } else {
      cvec_project_rms_norm_fp16_kernel<false, false, false><<<grid, 256, 0, cu>>>(
          r_ptr, direction, nullptr, nullptr, num_tokens, hidden_size, scale,
          eps);
    }
  } else if (gemma_style) {
    if (vec8) {
      cvec_project_rms_norm_fp16_kernel<true, true, true><<<grid, 256, 0, cu>>>(
          r_ptr, direction, w_ptr, o_ptr, num_tokens, hidden_size, scale, eps);
    } else {
      cvec_project_rms_norm_fp16_kernel<true, true, false><<<grid, 256, 0, cu>>>(
          r_ptr, direction, w_ptr, o_ptr, num_tokens, hidden_size, scale, eps);
    }
  } else {
    if (vec8) {
      cvec_project_rms_norm_fp16_kernel<true, false, true><<<grid, 256, 0, cu>>>(
          r_ptr, direction, w_ptr, o_ptr, num_tokens, hidden_size, scale, eps);
    } else {
      cvec_project_rms_norm_fp16_kernel<true, false, false><<<grid, 256, 0, cu>>>(
          r_ptr, direction, w_ptr, o_ptr, num_tokens, hidden_size, scale, eps);
    }
  }
  return check_kernel_launch("cvec_project_rms_norm_fp16_kernel");
}
