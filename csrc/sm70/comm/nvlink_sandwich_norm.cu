// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — L1 DirectPush 1-Stage Sentinel-Push AR + Fused Sandwich-RMSNorm (+ Optional cvec) (SM70).
//
// Fuses:
//   1. 1-stage zero-barrier sentinel-push AllReduce (or DirectPush receive-only) over NVLink or verified PCIe P2P
//   2. Post-sublayer RMSNorm (`post_norm_weight`, `post_eps`, optional `1+w` centered offset)
//   3. Residual add in FP32 (`residual_inout = fp16(residual_inout + post_normed)`)
//   4. Optional orthogonal control-vector projection (`h -= scale * (h . dir) * dir`) in-register
//   5. Next pre-sublayer RMSNorm (`next_norm_weight`, `next_eps`, optional `1+w` centered offset)
//   6. Optional K16-packed activation twin output (`k16_output`) for M = 9..40 QPN2/QPN8 GEMMs
//
// For all H <= 8192 (vec_h <= 1024), executes in a single uint4/thread pass with zero
// intermediate HBM traffic for the post-normed tensor and zero extra residual HBM sweeps for cvec.
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.

#include "comm/nvlink_comm_common.cuh"

namespace onecat::comm {

namespace {

inline int32_t choose_sandwich_norm_threads(int32_t hidden_size) {
  const int32_t vec_h = hidden_size >> 3;
  if (vec_h <= 128) return 128;
  if (vec_h <= 256) return 256;
  if (vec_h <= 512) return 512;
  if (vec_h <= 1024) return (vec_h + 31) & ~31;
  return 512;
}

__device__ __forceinline__ float sandwich_dot_u4_f4(uint4 rv, float4 d0, float4 d1) {
  const float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
  const float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&rv.y));
  const float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&rv.z));
  const float2 h3 = __half22float2(*reinterpret_cast<const __half2*>(&rv.w));
  float s = fmaf(h0.x, d0.x, h0.y * d0.y);
  s = fmaf(h1.x, d0.z, s);
  s = fmaf(h1.y, d0.w, s);
  s = fmaf(h2.x, d1.x, s);
  s = fmaf(h2.y, d1.y, s);
  s = fmaf(h3.x, d1.z, s);
  s = fmaf(h3.y, d1.w, s);
  return s;
}

__device__ __forceinline__ uint4 sandwich_project_u4_f32_to_fp16(
    uint4 rv, float4 d0, float4 d1, float neg_alpha) {
  auto proj_pair = [neg_alpha](uint32_t hb, float v0, float v1) -> uint32_t {
    const float2 hf = __half22float2(*reinterpret_cast<const __half2*>(&hb));
    const __half2 o =
        __floats2half2_rn(fmaf(neg_alpha, v0, hf.x), fmaf(neg_alpha, v1, hf.y));
    return *reinterpret_cast<const uint32_t*>(&o);
  };
  return make_uint4(proj_pair(rv.x, d0.x, d0.y), proj_pair(rv.y, d0.z, d0.w),
                    proj_pair(rv.z, d1.x, d1.y), proj_pair(rv.w, d1.z, d1.w));
}

template <int WORLD_SIZE, bool RECV_ONLY, bool WRITE_K16, bool HAS_CVEC>
__global__ __launch_bounds__(1024, 1) void p2p_allreduce_push_sandwich_norm_fp16_kernel(
    const P2PDevTable* __restrict__ tbl, __half* __restrict__ hidden_inout,
    __half* __restrict__ residual_inout,
    const __half* __restrict__ post_norm_weight,
    const __half* __restrict__ next_norm_weight, __half* __restrict__ k16_output,
    const float* __restrict__ cvec_dir, float cvec_scale,
    float post_eps, float next_eps, float post_bias, float next_bias,
    int32_t num_tokens, int32_t hidden_size, int self) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4,
                "1-stage sentinel push supports WORLD_SIZE 2 or 4");
  constexpr size_t kChanStrideU4 = kPushMaxElems >> 3;
  __shared__ float warp_sums1[32];
  __shared__ float warp_sums2[32];
  __shared__ float warp_sums3[32];

  const uint32_t gen = ld_global_cv_u32(tbl->push_gen) + 1u;
  const uint32_t slot = gen & 1u;

  const int tid = static_cast<int>(threadIdx.x);
  const int vec_h = hidden_size >> 3;
  const size_t num_rows = static_cast<size_t>(num_tokens);
  const float inv_h = 1.0f / static_cast<float>(hidden_size);
  const uint4* post_w_v = reinterpret_cast<const uint4*>(post_norm_weight);
  const uint4* next_w_v = reinterpret_cast<const uint4*>(next_norm_weight);
  const float4* cvec_v = HAS_CVEC ? reinterpret_cast<const float4*>(cvec_dir) : nullptr;
  uint4* k16_v = WRITE_K16 ? reinterpret_cast<uint4*>(k16_output) : nullptr;

  uint4* self_rx = static_cast<uint4*>(tbl->push_buf[slot][self]);
  const int p1 = (WORLD_SIZE == 2) ? (self ^ 1) : ((self + 1) & 3);
  const int p2 = (WORLD_SIZE == 4) ? ((self + 2) & 3) : 0;
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3) : 0;

  const bool single_iter = (vec_h <= static_cast<int>(blockDim.x));
  for (size_t tok = static_cast<size_t>(blockIdx.x); tok < num_rows;
       tok += static_cast<size_t>(gridDim.x)) {
    const size_t row_u4 = tok * static_cast<size_t>(vec_h);
    const bool is_last_tok = (tok + static_cast<size_t>(gridDim.x) >= num_rows);
    uint4* hidden_v = reinterpret_cast<uint4*>(hidden_inout) + row_u4;
    uint4* res_v = reinterpret_cast<uint4*>(residual_inout) + row_u4;

    uint4* peer1_tx = (!RECV_ONLY)
                          ? (static_cast<uint4*>(tbl->push_buf[slot][p1]) +
                             static_cast<size_t>(self) * kChanStrideU4 + row_u4)
                          : nullptr;
    uint4* peer2_tx =
        (!RECV_ONLY && WORLD_SIZE == 4)
            ? (static_cast<uint4*>(tbl->push_buf[slot][p2]) +
               static_cast<size_t>(self) * kChanStrideU4 + row_u4)
            : nullptr;
    uint4* peer3_tx =
        (!RECV_ONLY && WORLD_SIZE == 4)
            ? (static_cast<uint4*>(tbl->push_buf[slot][p3]) +
               static_cast<size_t>(self) * kChanStrideU4 + row_u4)
            : nullptr;

    if (single_iter) {
      uint4 x_u4 = make_uint4(0u, 0u, 0u, 0u);
      uint4 vr = make_uint4(0u, 0u, 0u, 0u);
      uint4 vw = make_uint4(0u, 0u, 0u, 0u);
      float sum_sq1 = 0.0f;
      if (tid < vec_h) {
        const uint4 own_esc = push_escape_sentinel_u4(hidden_v[tid]);
        if constexpr (!RECV_ONLY) {
          st_volatile_v4_u32(peer1_tx + tid, own_esc);
          if constexpr (WORLD_SIZE == 4) {
            st_volatile_v4_u32(peer2_tx + tid, own_esc);
            st_volatile_v4_u32(peer3_tx + tid, own_esc);
          }
        }
        vr = res_v[tid];
        vw = __ldg(post_w_v + tid);
        float a0, a1, a2, a3, a4, a5, a6, a7;
        p2p_recv_reduce_and_reset_u4<WORLD_SIZE>(
            self_rx, p1, p2, p3, row_u4, tid, own_esc, a0, a1, a2, a3, a4, a5,
            a6, a7);
        x_u4 = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
        sum_sq1 = sum_sq_u4(x_u4);
      }

      const float tot1 = fast_block_reduce_sum(sum_sq1, warp_sums1);
      if (is_last_tok) {
        p2p_commit_push_gen_post_barrier(tbl, gen);
      }
      const float inv_rms1 = rsqrtf(tot1 * inv_h + post_eps);

      float sum_sq2 = 0.0f;
      if constexpr (HAS_CVEC) {
        float4 d0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 d1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float dot_val = 0.0f;
        if (tid < vec_h) {
          const uint4 post_u4 = norm_scale_u4(x_u4, vw, inv_rms1, post_bias);
          vw = __ldg(next_w_v + tid);
          x_u4 = ll_ar_sum2<true>(vr, post_u4);
          d0 = __ldg(cvec_v + (tid << 1));
          d1 = __ldg(cvec_v + (tid << 1) + 1);
          dot_val = sandwich_dot_u4_f4(x_u4, d0, d1);
        }
        const float tot_dot = fast_block_reduce_sum(dot_val, warp_sums3);
        const float neg_alpha = -(cvec_scale * tot_dot);
        if (tid < vec_h) {
          x_u4 = sandwich_project_u4_f32_to_fp16(x_u4, d0, d1, neg_alpha);
          res_v[tid] = x_u4;
          sum_sq2 = sum_sq_u4(x_u4);
        }
      } else {
        if (tid < vec_h) {
          const uint4 post_u4 = norm_scale_u4(x_u4, vw, inv_rms1, post_bias);
          vw = __ldg(next_w_v + tid);
          x_u4 = ll_ar_sum2<true>(vr, post_u4);
          res_v[tid] = x_u4;
          sum_sq2 = sum_sq_u4(x_u4);
        }
      }

      const float tot2 = fast_block_reduce_sum(sum_sq2, warp_sums2);
      const float inv_rms2 = rsqrtf(tot2 * inv_h + next_eps);

      if (tid < vec_h) {
        const uint4 out_u4 = norm_scale_u4(x_u4, vw, inv_rms2, next_bias);
        hidden_v[tid] = out_u4;
        if constexpr (WRITE_K16) {
          const size_t k16_idx =
              (static_cast<size_t>(tid >> 1) * num_rows + tok) * 2u +
              static_cast<size_t>(tid & 1);
          k16_v[k16_idx] = out_u4;
        }
      }
    } else {
      float sum_sq1 = 0.0f;
      for (int i = tid; i < vec_h; i += static_cast<int>(blockDim.x)) {
        const uint4 own_esc = push_escape_sentinel_u4(hidden_v[i]);
        if constexpr (!RECV_ONLY) {
          st_volatile_v4_u32(peer1_tx + i, own_esc);
          if constexpr (WORLD_SIZE == 4) {
            st_volatile_v4_u32(peer2_tx + i, own_esc);
            st_volatile_v4_u32(peer3_tx + i, own_esc);
          }
        }
        float a0, a1, a2, a3, a4, a5, a6, a7;
        p2p_recv_reduce_and_reset_u4<WORLD_SIZE>(
            self_rx, p1, p2, p3, row_u4, i, own_esc, a0, a1, a2, a3, a4, a5, a6,
            a7);
        const uint4 x_u4 = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
        hidden_v[i] = x_u4;
        sum_sq1 += sum_sq_u4(x_u4);
      }

      const float tot1 = fast_block_reduce_sum(sum_sq1, warp_sums1);
      if (is_last_tok) {
        p2p_commit_push_gen_post_barrier(tbl, gen);
      }
      const float inv_rms1 = rsqrtf(tot1 * inv_h + post_eps);

      float sum_sq2 = 0.0f;
      if constexpr (HAS_CVEC) {
        float dot_val = 0.0f;
        for (int i = tid; i < vec_h; i += static_cast<int>(blockDim.x)) {
          const uint4 post_u4 =
              norm_scale_u4(hidden_v[i], __ldg(post_w_v + i), inv_rms1, post_bias);
          const uint4 r_new = ll_ar_sum2<true>(res_v[i], post_u4);
          res_v[i] = r_new;
          const float4 d0 = __ldg(cvec_v + (i << 1));
          const float4 d1 = __ldg(cvec_v + (i << 1) + 1);
          dot_val += sandwich_dot_u4_f4(r_new, d0, d1);
        }
        const float tot_dot = fast_block_reduce_sum(dot_val, warp_sums3);
        const float neg_alpha = -(cvec_scale * tot_dot);
        for (int i = tid; i < vec_h; i += static_cast<int>(blockDim.x)) {
          const float4 d0 = __ldg(cvec_v + (i << 1));
          const float4 d1 = __ldg(cvec_v + (i << 1) + 1);
          const uint4 r_proj = sandwich_project_u4_f32_to_fp16(res_v[i], d0, d1, neg_alpha);
          res_v[i] = r_proj;
          sum_sq2 += sum_sq_u4(r_proj);
        }
      } else {
        for (int i = tid; i < vec_h; i += static_cast<int>(blockDim.x)) {
          const uint4 post_u4 =
              norm_scale_u4(hidden_v[i], __ldg(post_w_v + i), inv_rms1, post_bias);
          const uint4 r_new = ll_ar_sum2<true>(res_v[i], post_u4);
          res_v[i] = r_new;
          sum_sq2 += sum_sq_u4(r_new);
        }
      }

      const float tot2 = fast_block_reduce_sum(sum_sq2, warp_sums2);
      const float inv_rms2 = rsqrtf(tot2 * inv_h + next_eps);

      for (int i = tid; i < vec_h; i += static_cast<int>(blockDim.x)) {
        const uint4 out_u4 =
            norm_scale_u4(res_v[i], __ldg(next_w_v + i), inv_rms2, next_bias);
        hidden_v[i] = out_u4;
        if constexpr (WRITE_K16) {
          const size_t k16_idx =
              (static_cast<size_t>(i >> 1) * num_rows + tok) * 2u +
              static_cast<size_t>(i & 1);
          k16_v[k16_idx] = out_u4;
        }
      }
    }

    if (!is_last_tok) {
      __syncthreads();
    }
  }
}

OnecatStatus launch_sandwich_norm_impl(
    OnecatComm comm, const OnecatCommSandwichNormDesc* desc,
    const float* cvec_dir, float cvec_scale, OnecatStream stream) {
  if (!comm || !desc || !desc->hidden_inout || !desc->residual_inout ||
      !desc->post_norm_weight || !desc->next_norm_weight ||
      desc->num_tokens < 0 || desc->hidden_size <= 0) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_sandwich_norm_fp16: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens == 0) {
    return ONECAT_OK;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !(comm->has_nvlink_p2p || comm->p2p_group->all_p2p)) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_sandwich_norm_fp16: requires verified full-mesh P2P");
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto& g = *comm->p2p_group;
  const int W = g.world_size;
  const size_t total_elems =
      static_cast<size_t>(desc->num_tokens) * static_cast<size_t>(desc->hidden_size);
  const bool has_cvec = (cvec_dir != nullptr);
  const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(desc->hidden_inout) |
                             reinterpret_cast<uintptr_t>(desc->residual_inout) |
                             reinterpret_cast<uintptr_t>(desc->post_norm_weight) |
                             reinterpret_cast<uintptr_t>(desc->next_norm_weight) |
                             reinterpret_cast<uintptr_t>(desc->k16_output) |
                             reinterpret_cast<uintptr_t>(cvec_dir);
  if ((W != 2 && W != 4) ||
      ((!desc->recv_only && desc->num_tokens > 64) || desc->num_tokens > 512) ||
      total_elems > onecat::comm::kPushMaxElems || (desc->hidden_size & 15) != 0 ||
      (ptr_bits & 15u) != 0u) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_sandwich_norm_fp16: unsupported shape/alignment");
    return ONECAT_ERR_UNSUPPORTED;
  }

  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const onecat::comm::P2PDevTable* tbl = g.dev_tables[comm->rank];
  const int32_t threads = onecat::comm::choose_sandwich_norm_threads(desc->hidden_size);
  const int32_t grid =
      desc->recv_only ? desc->num_tokens : std::min<int32_t>(desc->num_tokens, 16);
  const float post_bias = desc->post_gemma_style ? 1.0f : 0.0f;
  const float next_bias = desc->next_gemma_style ? 1.0f : 0.0f;
  const bool wk = (desc->k16_output != nullptr);

#define LAUNCH_SANDWICH(WS, RO, WK, CV)                                        \
  onecat::comm::p2p_allreduce_push_sandwich_norm_fp16_kernel<WS, RO, WK, CV>   \
      <<<grid, threads, 0, cu_stream>>>(                                       \
          tbl, static_cast<__half*>(desc->hidden_inout),                       \
          static_cast<__half*>(desc->residual_inout),                          \
          static_cast<const __half*>(desc->post_norm_weight),                  \
          static_cast<const __half*>(desc->next_norm_weight),                  \
          static_cast<__half*>(desc->k16_output), cvec_dir, cvec_scale,        \
          desc->post_eps, desc->next_eps, post_bias, next_bias,                \
          desc->num_tokens, desc->hidden_size, comm->rank)

#define DISPATCH_CV(WS, RO, WK)                                                \
  do {                                                                         \
    if (has_cvec) LAUNCH_SANDWICH(WS, RO, WK, true);                           \
    else LAUNCH_SANDWICH(WS, RO, WK, false);                                   \
  } while (0)

  if (W == 4) {
    if (desc->recv_only) {
      if (wk) DISPATCH_CV(4, true, true);
      else DISPATCH_CV(4, true, false);
    } else {
      if (wk) DISPATCH_CV(4, false, true);
      else DISPATCH_CV(4, false, false);
    }
  } else {
    if (desc->recv_only) {
      if (wk) DISPATCH_CV(2, true, true);
      else DISPATCH_CV(2, true, false);
    } else {
      if (wk) DISPATCH_CV(2, false, true);
      else DISPATCH_CV(2, false, false);
    }
  }
#undef DISPATCH_CV
#undef LAUNCH_SANDWICH
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}


__device__ __forceinline__ float df_round_f32_to_bf16_rne(float x) {
  uint32_t u = __float_as_uint(x);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return x;
  const uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  u &= 0xFFFF0000u;
  return __uint_as_float(u);
}

__device__ __forceinline__ uint4 df_scale_u4_fp16(uint4 v, float s) {
  auto sp = [s](uint32_t hb) -> uint32_t {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&hb));
    const __half2 o = __floats2half2_rn(f.x * s, f.y * s);
    return *reinterpret_cast<const uint32_t*>(&o);
  };
  return make_uint4(sp(v.x), sp(v.y), sp(v.z), sp(v.w));
}

template <bool HAS_ROW_SCALES>
__global__ __launch_bounds__(1024, 1) void p2p_allreduce_push_scaled_tp2_kernel(
    const P2PDevTable* __restrict__ tbl, const __half* __restrict__ partial,
    const float* __restrict__ row_scales, __half* __restrict__ out_ar,
    int32_t num_tokens, int32_t hidden_size, float inv_residual_scale, int self) {
  constexpr size_t kChanStrideU4 = kPushMaxElems >> 3;
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_tokens) return;

  const uint32_t gen = ld_global_cv_u32(tbl->push_gen) + 1u;
  const uint32_t slot = gen & 1u;
  const int tid = static_cast<int>(threadIdx.x);
  const int vec_h = hidden_size >> 3;
  const int p1 = self ^ 1;
  const size_t row_u4 = static_cast<size_t>(row) * static_cast<size_t>(vec_h);

  uint4* self_rx = static_cast<uint4*>(tbl->push_buf[slot][self]);
  uint4* peer1_tx = static_cast<uint4*>(tbl->push_buf[slot][p1]) +
                    static_cast<size_t>(self) * kChanStrideU4 + row_u4;

  if (tid < vec_h) {
    uint4 own_u4 = __ldg(reinterpret_cast<const uint4*>(partial) + row_u4 + tid);
    if constexpr (HAS_ROW_SCALES) {
      const float rs = __ldg(row_scales + row) * inv_residual_scale;
      own_u4 = df_scale_u4_fp16(own_u4, rs);
    }
    const uint4 own_esc = push_escape_sentinel_u4(own_u4);
    st_volatile_v4_u32(peer1_tx + tid, own_esc);

    float c0, c1, c2, c3, c4, c5, c6, c7;
    p2p_recv_reduce_and_reset_u4<2>(self_rx, p1, 0, 0, row_u4, tid, own_esc,
                                    c0, c1, c2, c3, c4, c5, c6, c7);
    reinterpret_cast<uint4*>(out_ar)[row_u4 + tid] =
        pack_f8_to_u4(c0, c1, c2, c3, c4, c5, c6, c7);
  }
  __syncthreads();
  p2p_commit_push_gen_post_barrier(tbl, gen);
}

__global__ __launch_bounds__(1024, 1) void df_grouped_conv_rmsnorm_f32_res_kernel(
    const __half* __restrict__ x_ar, const __half* __restrict__ delta,
    const __half* __restrict__ base, const float* __restrict__ residual_f32,
    const __half* __restrict__ norm_weight, __half* __restrict__ out_norm,
    float* __restrict__ out_res_f32, int32_t num_tokens, int32_t block_size,
    int32_t hidden_size, int32_t d_stride0, int32_t d_stride1,
    float residual_scale, float eps) {
  __shared__ float warp_sums[32];
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= num_tokens) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int vec_h = hidden_size >> 3;
  const float inv_h = 1.0f / static_cast<float>(hidden_size);
  const size_t row_u4 = static_cast<size_t>(row) * static_cast<size_t>(vec_h);
  const int32_t pos = ((block_size & (block_size - 1)) == 0)
                          ? (row & (block_size - 1))
                          : (row % block_size);
  const int32_t grp = tid >> 1;

  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
  float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
  float sum_sq = 0.0f;

  if (tid < vec_h) {
    const uint4 cur_x_u4 = __ldg(reinterpret_cast<const uint4*>(x_ar) + row_u4 + tid);
    float c0, c1, c2, c3, c4, c5, c6, c7;
    unpack_u4_to_f8(cur_x_u4, c0, c1, c2, c3, c4, c5, c6, c7);

    const __half* d_row =
        delta + static_cast<int64_t>(row) * static_cast<int64_t>(d_stride0);
    const float dv0 = __half2float(__ldg(d_row + grp));

    const uint4 b0_u4 = __ldg(reinterpret_cast<const uint4*>(base) + tid);
    float b0, b1, b2, b3, b4, b5, b6, b7;
    unpack_u4_to_f8(b0_u4, b0, b1, b2, b3, b4, b5, b6, b7);

    float a0 = (b0 + dv0) * c0, a1 = (b1 + dv0) * c1;
    float a2 = (b2 + dv0) * c2, a3 = (b3 + dv0) * c3;
    float a4 = (b4 + dv0) * c4, a5 = (b5 + dv0) * c5;
    float a6 = (b6 + dv0) * c6, a7 = (b7 + dv0) * c7;

    if (pos >= 1) {
      const float dv1 = __half2float(__ldg(d_row + d_stride1 + grp));
      const uint4 prev_x_u4 =
          __ldg(reinterpret_cast<const uint4*>(x_ar) +
                static_cast<size_t>(row - 1) * static_cast<size_t>(vec_h) + tid);
      const uint4 b1_u4 =
          __ldg(reinterpret_cast<const uint4*>(base) + static_cast<size_t>(vec_h) + tid);
      float p0, p1v, p2, p3, p4, p5, p6, p7;
      unpack_u4_to_f8(prev_x_u4, p0, p1v, p2, p3, p4, p5, p6, p7);
      float t0, t1, t2, t3, t4, t5, t6, t7;
      unpack_u4_to_f8(b1_u4, t0, t1, t2, t3, t4, t5, t6, t7);
      a0 = fmaf(t0 + dv1, p0, a0);
      a1 = fmaf(t1 + dv1, p1v, a1);
      a2 = fmaf(t2 + dv1, p2, a2);
      a3 = fmaf(t3 + dv1, p3, a3);
      a4 = fmaf(t4 + dv1, p4, a4);
      a5 = fmaf(t5 + dv1, p5, a5);
      a6 = fmaf(t6 + dv1, p6, a6);
      a7 = fmaf(t7 + dv1, p7, a7);
    }

    const uint4 conv_u4 = pack_f8_to_u4(a0, a1, a2, a3, a4, a5, a6, a7);
    unpack_u4_to_f8(conv_u4, a0, a1, a2, a3, a4, a5, a6, a7);

    const float4* res_in_v =
        reinterpret_cast<const float4*>(residual_f32 + static_cast<int64_t>(row) * hidden_size);
    const float4 rf0 = res_in_v[(tid << 1)];
    const float4 rf1 = res_in_v[(tid << 1) + 1];

    r0 = df_round_f32_to_bf16_rne(fmaf(a0, residual_scale, rf0.x));
    r1 = df_round_f32_to_bf16_rne(fmaf(a1, residual_scale, rf0.y));
    r2 = df_round_f32_to_bf16_rne(fmaf(a2, residual_scale, rf0.z));
    r3 = df_round_f32_to_bf16_rne(fmaf(a3, residual_scale, rf0.w));
    r4 = df_round_f32_to_bf16_rne(fmaf(a4, residual_scale, rf1.x));
    r5 = df_round_f32_to_bf16_rne(fmaf(a5, residual_scale, rf1.y));
    r6 = df_round_f32_to_bf16_rne(fmaf(a6, residual_scale, rf1.z));
    r7 = df_round_f32_to_bf16_rne(fmaf(a7, residual_scale, rf1.w));

    float4* res_out_v =
        reinterpret_cast<float4*>(out_res_f32 + static_cast<int64_t>(row) * hidden_size);
    res_out_v[(tid << 1)] = make_float4(r0, r1, r2, r3);
    res_out_v[(tid << 1) + 1] = make_float4(r4, r5, r6, r7);

    sum_sq = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, fmaf(r3, r3,
             fmaf(r4, r4, fmaf(r5, r5, fmaf(r6, r6, r7 * r7)))))));
  }

  const float tot = fast_block_reduce_sum(sum_sq, warp_sums);
  const float inv_rms = rsqrtf(tot * inv_h + eps);

  if (tid < vec_h) {
    const uint4 nw_u4 = __ldg(reinterpret_cast<const uint4*>(norm_weight) + tid);
    float w0, w1, w2, w3, w4, w5, w6, w7;
    unpack_u4_to_f8(nw_u4, w0, w1, w2, w3, w4, w5, w6, w7);
    const uint4 out_u4 = pack_f8_to_u4(
        df_round_f32_to_bf16_rne(r0 * inv_rms * df_round_f32_to_bf16_rne(w0)),
        df_round_f32_to_bf16_rne(r1 * inv_rms * df_round_f32_to_bf16_rne(w1)),
        df_round_f32_to_bf16_rne(r2 * inv_rms * df_round_f32_to_bf16_rne(w2)),
        df_round_f32_to_bf16_rne(r3 * inv_rms * df_round_f32_to_bf16_rne(w3)),
        df_round_f32_to_bf16_rne(r4 * inv_rms * df_round_f32_to_bf16_rne(w4)),
        df_round_f32_to_bf16_rne(r5 * inv_rms * df_round_f32_to_bf16_rne(w5)),
        df_round_f32_to_bf16_rne(r6 * inv_rms * df_round_f32_to_bf16_rne(w6)),
        df_round_f32_to_bf16_rne(r7 * inv_rms * df_round_f32_to_bf16_rne(w7)));
    reinterpret_cast<uint4*>(out_norm)[row_u4 + tid] = out_u4;
  }
}

OnecatStatus launch_df_conv_rmsnorm_tp2_impl(
    OnecatComm comm, const OnecatP2pArConvRmsNormDesc* desc,
    void* tmp_ar, OnecatStream stream) {
  if (comm == nullptr || desc == nullptr || tmp_ar == nullptr) {
    onecat::detail::set_last_error(
        "onecat_comm_1stage_push_df_conv_rmsnorm_fp16: null argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P ||
      !comm->p2p_group || !(comm->has_nvlink_p2p || comm->p2p_group->all_p2p) ||
      comm->p2p_group->world_size != 2) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  auto* h = comm;
  const int32_t H = (desc->hidden_size > 0) ? desc->hidden_size : 2048;
  const int32_t M = desc->num_tokens;
  const int32_t bs = desc->block_size;
  if (M <= 0 || M > 64 || bs <= 0 || (M % bs) != 0 || H <= 0 || H > 8192 || (H & 15) != 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const size_t total_elems = static_cast<size_t>(M) * static_cast<size_t>(H);
  if (total_elems > onecat::comm::kPushMaxElems) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const uintptr_t p_bits = reinterpret_cast<uintptr_t>(desc->partial) |
                           reinterpret_cast<uintptr_t>(desc->base) |
                           reinterpret_cast<uintptr_t>(desc->residual_f32) |
                           reinterpret_cast<uintptr_t>(desc->norm_weight) |
                           reinterpret_cast<uintptr_t>(tmp_ar) |
                           reinterpret_cast<uintptr_t>(desc->out_norm) |
                           reinterpret_cast<uintptr_t>(desc->out_res_f32);
  if ((p_bits & 15u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t threads = choose_sandwich_norm_threads(H);
  const float res_scale = desc->residual_scale;
  const float inv_res_scale = (res_scale != 0.0f) ? (1.0f / res_scale) : 1.0f;

  onecat::detail::ScopedDevice dev_guard(h->device_id);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_comm_1stage_push_df_conv_rmsnorm_fp16(dev)");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (desc->row_scales != nullptr) {
    p2p_allreduce_push_scaled_tp2_kernel<true>
        <<<static_cast<unsigned int>(M), static_cast<unsigned int>(threads), 0, cu_stream>>>(
            h->p2p_group->dev_tables[h->rank],
            static_cast<const __half*>(desc->partial),
            static_cast<const float*>(desc->row_scales),
            static_cast<__half*>(tmp_ar),
            M, H, inv_res_scale, h->rank);
  } else {
    p2p_allreduce_push_scaled_tp2_kernel<false>
        <<<static_cast<unsigned int>(M), static_cast<unsigned int>(threads), 0, cu_stream>>>(
            h->p2p_group->dev_tables[h->rank],
            static_cast<const __half*>(desc->partial),
            nullptr,
            static_cast<__half*>(tmp_ar),
            M, H, inv_res_scale, h->rank);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  df_grouped_conv_rmsnorm_f32_res_kernel
      <<<static_cast<unsigned int>(M), static_cast<unsigned int>(threads), 0, cu_stream>>>(
          static_cast<const __half*>(tmp_ar),
          static_cast<const __half*>(desc->delta),
          static_cast<const __half*>(desc->base),
          static_cast<const float*>(desc->residual_f32),
          static_cast<const __half*>(desc->norm_weight),
          static_cast<__half*>(desc->out_norm),
          static_cast<float*>(desc->out_res_f32),
          M, bs, H, desc->d_stride0, desc->d_stride1, res_scale, desc->eps);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}
template <bool HAS_PEER, bool HAS_CVEC>
__global__ __launch_bounds__(1024, 1) void prefill_ar_sandwich_norm_cvec_fp16_kernel(
    const __half* __restrict__ my_partial,
    const __half* __restrict__ peer_partial,
    __half* __restrict__ residual_inout,
    const __half* __restrict__ post_norm_weight,
    const __half* __restrict__ next_norm_weight,
    __half* __restrict__ out_hidden,
    const float* __restrict__ cvec_dir, float cvec_scale,
    float post_eps, float next_eps, float post_bias, float next_bias,
    int32_t num_tokens, int32_t hidden_size) {
  __shared__ float warp_sums1[32];
  __shared__ float warp_sums2[32];
  __shared__ float warp_sums3[32];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int vec_h = hidden_size >> 3;
  const float inv_h = 1.0f / static_cast<float>(hidden_size);
  const size_t row_u4 = static_cast<size_t>(tok) * static_cast<size_t>(vec_h);

  const uint4* my_v = reinterpret_cast<const uint4*>(my_partial) + row_u4;
  const uint4* peer_v = HAS_PEER ? (reinterpret_cast<const uint4*>(peer_partial) + row_u4) : nullptr;
  uint4* res_v = reinterpret_cast<uint4*>(residual_inout) + row_u4;
  uint4* out_v = reinterpret_cast<uint4*>(out_hidden) + row_u4;
  const uint4* post_w_v = reinterpret_cast<const uint4*>(post_norm_weight);
  const uint4* next_w_v = reinterpret_cast<const uint4*>(next_norm_weight);
  const float4* cvec_v = HAS_CVEC ? reinterpret_cast<const float4*>(cvec_dir) : nullptr;

  if (vec_h <= static_cast<int>(blockDim.x)) {
    uint4 x_u4{}, vr{}, vw{};
    float sum_sq1 = 0.0f;
    if (tid < vec_h) {
      x_u4 = __ldg(my_v + tid);
      if constexpr (HAS_PEER) {
        x_u4 = ll_ar_sum2<true>(x_u4, __ldg(peer_v + tid));
      }
      sum_sq1 = sum_sq_u4(x_u4);
      vr = res_v[tid];
      vw = __ldg(post_w_v + tid);
    }
    const float tot1 = fast_block_reduce_sum(sum_sq1, warp_sums1);
    const float inv_rms1 = rsqrtf(tot1 * inv_h + post_eps);

    float sum_sq2 = 0.0f;
    if constexpr (HAS_CVEC) {
      float dot_val = 0.0f;
      float4 d0{}, d1{};
      if (tid < vec_h) {
        const uint4 post_u4 = norm_scale_u4(x_u4, vw, inv_rms1, post_bias);
        vw = __ldg(next_w_v + tid);
        x_u4 = ll_ar_sum2<true>(vr, post_u4);
        d0 = __ldg(cvec_v + (tid << 1));
        d1 = __ldg(cvec_v + (tid << 1) + 1);
        dot_val = sandwich_dot_u4_f4(x_u4, d0, d1);
      }
      const float tot_dot = fast_block_reduce_sum(dot_val, warp_sums3);
      const float neg_alpha = -(cvec_scale * tot_dot);
      if (tid < vec_h) {
        x_u4 = sandwich_project_u4_f32_to_fp16(x_u4, d0, d1, neg_alpha);
        res_v[tid] = x_u4;
        sum_sq2 = sum_sq_u4(x_u4);
      }
    } else {
      if (tid < vec_h) {
        const uint4 post_u4 = norm_scale_u4(x_u4, vw, inv_rms1, post_bias);
        vw = __ldg(next_w_v + tid);
        x_u4 = ll_ar_sum2<true>(vr, post_u4);
        res_v[tid] = x_u4;
        sum_sq2 = sum_sq_u4(x_u4);
      }
    }
    const float tot2 = fast_block_reduce_sum(sum_sq2, warp_sums2);
    const float inv_rms2 = rsqrtf(tot2 * inv_h + next_eps);
    if (tid < vec_h) {
      out_v[tid] = norm_scale_u4(x_u4, vw, inv_rms2, next_bias);
    }
  }
}

OnecatStatus launch_prefill_ar_sandwich_norm_cvec_impl(
    const void* my_partial, const void* peer_partial, void* residual_inout,
    const void* post_norm_weight, const void* next_norm_weight,
    void* out_hidden, const float* cvec_dir, float cvec_scale,
    float post_eps, float next_eps, bool post_gemma_style,
    bool next_gemma_style, int32_t num_tokens, int32_t hidden_size,
    OnecatStream stream) {
  if (!my_partial || !residual_inout || !post_norm_weight || !next_norm_weight ||
      !out_hidden || num_tokens < 0 || hidden_size <= 0) {
    onecat::detail::set_last_error("onecat_prefill_ar_sandwich_norm_cvec_fp16: invalid arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens == 0) return ONECAT_OK;
  if (hidden_size > 8192 || (hidden_size & 15) != 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_prefill_ar_sandwich_norm_cvec_fp16(dev)");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const int32_t threads = choose_sandwich_norm_threads(hidden_size);
  const float post_bias = post_gemma_style ? 1.0f : 0.0f;
  const float next_bias = next_gemma_style ? 1.0f : 0.0f;
  const bool has_peer = (peer_partial != nullptr);
  const bool has_cvec = (cvec_dir != nullptr);

#define LAUNCH_PF_SN(HP, HC)                                                   \
  prefill_ar_sandwich_norm_cvec_fp16_kernel<HP, HC>                            \
      <<<static_cast<unsigned int>(num_tokens),                                \
         static_cast<unsigned int>(threads), 0, cu_stream>>>(                  \
          static_cast<const __half*>(my_partial),                              \
          static_cast<const __half*>(peer_partial),                            \
          static_cast<__half*>(residual_inout),                                \
          static_cast<const __half*>(post_norm_weight),                        \
          static_cast<const __half*>(next_norm_weight),                        \
          static_cast<__half*>(out_hidden), cvec_dir, cvec_scale,              \
          post_eps, next_eps, post_bias, next_bias, num_tokens, hidden_size)

  if (has_peer) {
    if (has_cvec) LAUNCH_PF_SN(true, true);
    else LAUNCH_PF_SN(true, false);
  } else {
    if (has_cvec) LAUNCH_PF_SN(false, true);
    else LAUNCH_PF_SN(false, false);
  }
#undef LAUNCH_PF_SN
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // namespace

void preload_comm_sandwich_norm_module(int world_size) {
  cudaFuncAttributes attr{};
  if (world_size == 2) {
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<2, false, false, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<2, false, true, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<2, true, false, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<2, true, true, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<2, false, false, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<2, false, true, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<2, true, false, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<2, true, true, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_scaled_tp2_kernel<false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_scaled_tp2_kernel<true>);
    (void)cudaFuncGetAttributes(&attr, df_grouped_conv_rmsnorm_f32_res_kernel);
  } else if (world_size == 4) {
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<4, false, false, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<4, false, true, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<4, true, false, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<4, true, true, false>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<4, false, false, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<4, false, true, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<4, true, false, true>);
    (void)cudaFuncGetAttributes(&attr, p2p_allreduce_push_sandwich_norm_fp16_kernel<4, true, true, true>);
  }
}

}  // namespace onecat::comm

extern "C" OnecatStatus onecat_comm_1stage_push_sandwich_norm_fp16(
    OnecatComm comm, const OnecatCommSandwichNormDesc* desc,
    OnecatStream stream) {
  return onecat::comm::launch_sandwich_norm_impl(comm, desc, nullptr, 0.0f, stream);
}

extern "C" OnecatStatus onecat_comm_1stage_push_sandwich_norm_cvec_fp16(
    OnecatComm comm, const OnecatCommSandwichNormDesc* desc,
    const float* cvec_dir, float cvec_scale, OnecatStream stream) {
  return onecat::comm::launch_sandwich_norm_impl(comm, desc, cvec_dir, cvec_scale, stream);
}

extern "C" OnecatStatus onecat_comm_1stage_push_df_conv_rmsnorm_fp16(
    OnecatComm comm, const OnecatP2pArConvRmsNormDesc* desc,
    void* tmp_ar, OnecatStream stream) {
  return onecat::comm::launch_df_conv_rmsnorm_tp2_impl(comm, desc, tmp_ar, stream);
}

extern "C" OnecatStatus onecat_prefill_ar_sandwich_norm_cvec_fp16(
    const void* my_partial, const void* peer_partial, void* residual_inout,
    const void* post_norm_weight, const void* next_norm_weight,
    void* out_hidden, const float* cvec_dir, float cvec_scale,
    float post_eps, float next_eps, bool post_gemma_style,
    bool next_gemma_style, int32_t num_tokens, int32_t hidden_size,
    OnecatStream stream) {
  return onecat::comm::launch_prefill_ar_sandwich_norm_cvec_impl(
      my_partial, peer_partial, residual_inout, post_norm_weight,
      next_norm_weight, out_hidden, cvec_dir, cvec_scale, post_eps, next_eps,
      post_gemma_style, next_gemma_style, num_tokens, hidden_size, stream);
}
