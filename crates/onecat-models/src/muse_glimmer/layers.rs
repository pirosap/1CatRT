// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.1 — Muse-Glimmer 1.5 52-layer forward backbone (safe Rust, zero `unsafe`).
//
// Implements exact upstream math:
//   - Weightless RMSNorm on target embeddings (`embed_tokens` stays raw for DFlash-2)
//   - 4-Norm Gemma2-style sandwich (`1 + w`; pre `rms_norm_eps=1e-5`, post `post_norm_eps=1e-8`)
//   - Standard final RMSNorm (`w`, no `+1` offset, `eps=1e-5`)
//   - 4-way fused `[q, gate, k, v]` via `DenseLinearExCall` (preserving per-proj `weight_scale_2`)
//   - Weightless QK-Norm (`d_ones_d`) + `qk_scale_factor / sqrt(head_dim)` exact FP32 pre-scale
//   - iRoPE 3:1: SWA layers (`rotary_dim=128, sliding_window=2048`), full layers (NoPE `rotary_dim=0`)
//   - Gated PagedAttention (`sigmoid(gate) * attn_out`), `o_proj`/`down_proj` DirectPush + 1-stage AR
//   - DFlash-2 post-layer residual taps after `residual += post_ffn_ln(mlp_out)`

use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attention;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, DirectPushMailbox, OnecatCommSandwichNormDesc,
    OnecatDtype, OnecatPagedAttnDesc, OnecatQkNormRopeKvDesc, OnecatQuantLayout,
    OnecatRmsNormDesc, OnecatSplit4WayDesc, OnecatStream, Session,
};

use crate::LinearWeight;
use crate::blocks::dense_ops::{
    DenseLinearExCall, supports_k16_activation, try_forward_dense_linear_ex,
};
use crate::blocks::dflash2::DFlash2Shared;
use crate::blocks::{
    GpuControlVector, LayerCancelPacer, PagedKvArena, StepCancelContext, require_comm,
};

use super::types::{MuseGlimmerLayerWeights, MuseGlimmerScratch, MuseGlimmerShared, StepPtrs};
use super::vision::MuseGlimmerVisionState;

#[allow(clippy::too_many_arguments)]
pub(super) fn forward_backbone(
    sess: &Session,
    comm: Option<&Comm>,
    sh: &MuseGlimmerShared,
    sc: &MuseGlimmerScratch,
    swa_kv: Option<&PagedKvArena>,
    df_shared: Option<&DFlash2Shared>,
    df_aux_taps: Option<&[DeviceBuffer]>,
    vision: Option<&mut MuseGlimmerVisionState>,
    cvec: Option<&GpuControlVector>,
    num_seqs: i32,
    num_tokens: i32,
    max_q_len: i32,
    max_kv_len: i32,
    max_blocks_per_seq: i32,
    ptrs: &StepPtrs,
    cancel: Option<StepCancelContext<'_>>,
    stream: OnecatStream,
) -> Result<bool> {
    if num_tokens <= 0 || num_seqs <= 0 {
        return Ok(true);
    }
    let h = sh.hidden_size;
    let q_dim = sh.local_q_heads * sh.head_dim;
    let kv_dim = sh.local_kv_heads * sh.head_dim;
    let pre_eps = sh.meta.rms_norm_eps;
    let post_eps = sh.meta.post_norm_eps;
    let ws_ptr = DeviceMutPtr::from_buf(&sc.d_workspace);
    let ws_bytes = sc.d_workspace.len();
    let dp = if sh.use_direct_push && sh.tp_size > 1 {
        comm.and_then(DirectPushMailbox::query)
    } else {
        None
    };
    let mut pacer = LayerCancelPacer::new(cancel, num_tokens);
    if pacer.before_layer(0)? {
        return Ok(false);
    }

    // 1. Raw embedding lookup -> optional vision scatter -> weightless RMSNorm (`embed_norm`).
    ops_tensor::embedding_lookup_fp16(
        ptrs.token_ids,
        sh.embed_tokens,
        DeviceMutPtr::from_buf(&sc.d_residual),
        num_tokens,
        h,
        sh.vocab_size,
        stream,
    )?;
    if let Some(vis) = vision {
        vis.encode_and_scatter_if_pending(
            sess,
            comm,
            DeviceMutPtr::from_buf(&sc.d_residual),
            num_tokens,
            stream,
        )?;
    }
    rms_norm_inplace_or_copy(
        DevicePtr::from_buf(&sc.d_residual),
        sh.d_ones_h.as_ptr(),
        DeviceMutPtr::from_buf(&sc.d_residual),
        num_tokens,
        h,
        pre_eps,
        false,
        stream,
    )?;
    rms_norm_inplace_or_copy(
        DevicePtr::from_buf(&sc.d_residual),
        sh.layers[0].input_layernorm.as_ptr(),
        DeviceMutPtr::from_buf(&sc.d_hidden),
        num_tokens,
        h,
        pre_eps,
        true,
        stream,
    )?;

    let num_layers = sh.layers.len();
    let in_k16_range = (9..=40).contains(&num_tokens);
    let mut hidden_k16_valid = false;
    let use_pipelined_prefill = sh.tp_size == 2
        && num_tokens >= 1024
        && dp.is_some()
        && comm.is_some()
        && can_pipeline_prefill(sh, ws_bytes);
    let mut qkvg_precomputed = false;
    let mut attn_precomputed = false;
    let split_chunks = compute_prefill_chunks(num_tokens);
    let can_split_causal_attn = use_pipelined_prefill && num_seqs == 1 && max_kv_len >= num_tokens;
    if can_split_causal_attn {
        let split_t = split_chunks[0].1 + split_chunks[1].1 + split_chunks[2].1;
        let tail_t = split_chunks[3].1;
        let split_meta = [max_kv_len - tail_t, 0, split_t, 0, tail_t];
        sc.d_split_meta.copy_from_host_slice(&split_meta, stream)?;
    }
    for (i, l) in sh.layers.iter().enumerate() {
        if i > 0 && pacer.before_layer(i)? {
            return Ok(false);
        }

        if !attn_precomputed {
            // 2a. Q / Gate / K / V projection (skip if precomputed during previous layer's DMA tail).
            if !qkvg_precomputed {
                project_qkvg(
                    sess,
                    l,
                    sc,
                    hidden_k16_valid,
                    num_tokens,
                    q_dim,
                    kv_dim,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
            }
            qkvg_precomputed = false;

            // 2b. Weightless QK-Norm + optional RoPE (iRoPE: SWA uses RoPE, global is NoPE) + KV write.
            let (arena, slot_mapping, block_table) = if l.in_swa_ring {
                let Some(ring) = swa_kv else {
                    bail!("MuseGlimmer layer {i} keeps its KV in the SWA ring, but no ring was given");
                };
                (ring, ptrs.swa_slot_mapping, ptrs.swa_block_table)
            } else {
                (&sh.kv_arena, ptrs.slot_mapping, ptrs.block_table)
            };
            let kv = arena.layer(l.kv_layer);
            ops_attention::qk_norm_rope_kv_write(
                &OnecatQkNormRopeKvDesc {
                    q: sc.d_q.as_mut_ptr(),
                    k: sc.d_k.as_mut_ptr(),
                    v: sc.d_v.as_ptr(),
                    q_norm_w: sh.d_ones_d.as_ptr(),
                    k_norm_w: sh.d_ones_d.as_ptr(),
                    cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                    positions: ptrs.positions.as_typed_ptr::<i32>(),
                    slot_mapping: slot_mapping.as_typed_ptr::<i32>(),
                    k_cache: kv.k_cache.as_mut_ptr(),
                    v_cache: kv.v_cache.as_mut_ptr(),
                    k_scales: kv.k_scales_mut_ptr(),
                    v_scales: kv.v_scales_mut_ptr(),
                    num_tokens,
                    num_q_heads: sh.local_q_heads,
                    num_kv_heads: sh.local_kv_heads,
                    head_dim: sh.head_dim,
                    rotary_dim: l.rotary_dim,
                    block_size: arena.block_size,
                    rms_eps: pre_eps,
                    gemma_norm: false,
                    neox_style: true,
                    kv_codec: arena.kv_codec,
                },
                stream,
            )?;

            // 2c. Gated PagedAttention (`sigmoid(gate) * attn_out`) with per-layer sliding window.
            let pa_desc = OnecatPagedAttnDesc {
                q: sc.d_q.as_ptr(),
                k_cache: kv.k_cache.as_ptr(),
                v_cache: kv.v_cache.as_ptr(),
                k_scales: kv.k_scales_ptr(),
                v_scales: kv.v_scales_ptr(),
                block_table: block_table.as_typed_ptr::<i32>(),
                seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
                query_start_loc: ptrs.query_start_loc.as_typed_ptr::<i32>(),
                output: sc.d_attn_out.as_mut_ptr(),
                workspace: ws_ptr.as_mut_ptr(),
                workspace_bytes: ws_bytes,
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                num_q_heads: sh.local_q_heads,
                num_kv_heads: sh.local_kv_heads,
                head_dim: sh.head_dim,
                block_size: arena.block_size,
                sliding_window: l.sliding_window,
                softmax_scale: sh.softmax_scale,
                kv_codec: arena.kv_codec,
                is_causal: true,
            };
            ops_attention::paged_attention_gated_fp16(
                sess,
                &pa_desc,
                DevicePtr::from_buf(&sc.d_gate),
                stream,
            )?;
        }
        attn_precomputed = false;

        if use_pipelined_prefill {
            let comm_ref = require_comm(comm, "MuseGlimmer pipelined prefill")?;
            let (next_norm, next_gemma, next_layer) = if i + 1 < num_layers {
                (
                    sh.layers[i + 1].input_layernorm,
                    true,
                    Some(&sh.layers[i + 1]),
                )
            } else {
                (sh.final_norm, false, None)
            };
            let cvec_dir = cvec.and_then(|cv| cv.dir_for_layer(i));
            let cvec_scale = cvec.map_or(0.0, GpuControlVector::scale);
            let (q_pre, a_pre) = forward_layer_tail_pipelined_prefill(
                sess,
                comm_ref,
                sh,
                swa_kv,
                ptrs,
                l,
                sc,
                next_norm,
                next_gemma,
                next_layer,
                cvec_dir,
                cvec_scale,
                split_chunks,
                can_split_causal_attn,
                num_tokens,
                max_kv_len,
                max_blocks_per_seq,
                h,
                sh.inter_local,
                q_dim,
                kv_dim,
                pre_eps,
                post_eps,
                stream,
            )?;
            qkvg_precomputed = q_pre;
            attn_precomputed = a_pre;
            hidden_k16_valid = false;
            if let (Some(df_sh), Some(taps)) = (df_shared, df_aux_taps) {
                df_sh.capture_target_hidden_into(
                    i,
                    &sc.d_residual,
                    taps,
                    num_tokens,
                    false,
                    comm,
                    stream,
                )?;
            }
            pacer.after_layer(i, stream)?;
            continue;
        }

        // 2d. `o_proj` (DirectPush when eligible) -> post-attn norm (1e-8) -> res add -> pre-FFN norm.
        let did_attn_dp = forward_row_parallel_dp(
            sess,
            dp.as_ref(),
            &l.o_proj,
            DevicePtr::from_buf(&sc.d_attn_out),
            DevicePtr::null(),
            DeviceMutPtr::from_buf(&sc.d_hidden),
            num_tokens,
            h,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        let want_mlp_k16 = in_k16_range && supports_k16_activation(&l.mlp_gate_up_proj);
        let (mlp_in_k16_valid, _) = ar_sandwich_norm(
            comm,
            sh.tp_size,
            sc,
            l.post_attention_layernorm,
            l.pre_feedforward_layernorm,
            post_eps,
            pre_eps,
            true,
            num_tokens,
            h,
            did_attn_dp,
            want_mlp_k16,
            None,
            0.0,
            stream,
        )?;

        // 2e. SwiGLU MLP (`gate_proj`, `up_proj`) with fused SiLU-mul + optional K16 twin -> `down_proj`.
        let mid_k16_valid = project_swiglu_mlp(
            sess,
            l,
            sc,
            mlp_in_k16_valid,
            sh.inter_local,
            num_tokens,
            ws_ptr,
            ws_bytes,
            stream,
        )?;
        let did_mlp_dp = forward_row_parallel_dp(
            sess,
            dp.as_ref(),
            &l.mlp_down_proj,
            DevicePtr::from_buf(&sc.d_mlp_mid),
            if mid_k16_valid {
                DevicePtr::from_buf(&sc.d_mlp_mid_k16)
            } else {
                DevicePtr::null()
            },
            DeviceMutPtr::from_buf(&sc.d_hidden),
            num_tokens,
            h,
            ws_ptr,
            ws_bytes,
            stream,
        )?;

        // 2f. Post-FFN norm (1e-8, 1+w) -> res add -> next `input_layernorm` (1+w) OR `final_norm` (w).
        let (next_norm, next_gemma, want_next_k16) = if i + 1 < num_layers {
            (
                sh.layers[i + 1].input_layernorm,
                true,
                in_k16_range && supports_k16_activation(&sh.layers[i + 1].qkvg_proj),
            )
        } else {
            (sh.final_norm, false, false)
        };
        let cvec_dir = cvec.and_then(|cv| cv.dir_for_layer(i));
        let cvec_scale = cvec.map_or(0.0, GpuControlVector::scale);
        let (next_k16_ok, cvec_fused) = ar_sandwich_norm(
            comm,
            sh.tp_size,
            sc,
            l.post_feedforward_layernorm,
            next_norm,
            post_eps,
            pre_eps,
            next_gemma,
            num_tokens,
            h,
            did_mlp_dp,
            want_next_k16,
            cvec_dir,
            cvec_scale,
            stream,
        )?;
        hidden_k16_valid = next_k16_ok;
        // Fallback when 1-stage fused sandwich+cvec did not run (prefill M > 64 or TP=1).
        if !cvec_fused
            && let (Some(cv), Some(dir_ptr)) = (cvec, cvec_dir)
        {
            ops_norm::cvec_project_rms_norm_fp16(
                DeviceMutPtr::from_buf(&sc.d_residual),
                dir_ptr,
                next_norm,
                DeviceMutPtr::from_buf(&sc.d_hidden),
                num_tokens,
                h,
                cv.scale(),
                pre_eps,
                next_gemma,
                stream,
            )?;
            hidden_k16_valid = false;
        }

        // 2g. Tap post-layer residual stream for DFlash-2 when layer `i` is in `target_layer_ids`.
        if let (Some(df_sh), Some(taps)) = (df_shared, df_aux_taps) {
            df_sh.capture_target_hidden_into(
                i,
                &sc.d_residual,
                taps,
                num_tokens,
                false,
                comm,
                stream,
            )?;
        }
        pacer.after_layer(i, stream)?;
    }
    Ok(!pacer.check_before_head(num_layers))
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn project_qkvg(
    sess: &Session,
    l: &MuseGlimmerLayerWeights,
    sc: &MuseGlimmerScratch,
    hidden_k16_valid: bool,
    num_tokens: i32,
    q_dim: i32,
    kv_dim: i32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    let a = DevicePtr::from_buf(&sc.d_hidden);
    let a_k16 = if hidden_k16_valid {
        DevicePtr::from_buf(&sc.d_hidden_k16)
    } else {
        DevicePtr::null()
    };
    if num_tokens <= 512 {
        let ws = [&l.qkvg_proj];
        let outs = [
            (DeviceMutPtr::from_buf(&sc.d_q), q_dim),
            (DeviceMutPtr::from_buf(&sc.d_gate), q_dim),
            (DeviceMutPtr::from_buf(&sc.d_k), kv_dim),
            (DeviceMutPtr::from_buf(&sc.d_v), kv_dim),
        ];
        let (ran, _) = try_forward_dense_linear_ex(
            sess,
            &DenseLinearExCall {
                a_fp16: a,
                a_k16,
                weights: &ws,
                outputs: &outs,
                out_k16: DeviceMutPtr::null(),
                ba_tail: None,
                dp: None,
                num_tokens,
                fuse_silu_mul: false,
                ws_ptr,
                ws_bytes,
            },
            stream,
        )?;
        if ran {
            return Ok(());
        }
    }
    l.qkvg_proj.forward(
        sess,
        a.as_ptr(),
        sc.d_gate_up.as_mut_ptr(),
        num_tokens,
        ws_ptr.as_mut_ptr(),
        ws_bytes,
        stream,
    )?;
    ops_tensor::split_4way_fp16(
        &OnecatSplit4WayDesc {
            src: sc.d_gate_up.as_ptr(),
            out0: sc.d_q.as_mut_ptr(),
            out1: sc.d_gate.as_mut_ptr(),
            out2: sc.d_k.as_mut_ptr(),
            out3: sc.d_v.as_mut_ptr(),
            num_tokens,
            d0: q_dim,
            d1: q_dim,
            d2: kv_dim,
            d3: kv_dim,
        },
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn project_swiglu_mlp(
    sess: &Session,
    l: &MuseGlimmerLayerWeights,
    sc: &MuseGlimmerScratch,
    hidden_k16_valid: bool,
    inter_local: i32,
    num_tokens: i32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<bool> {
    let a = DevicePtr::from_buf(&sc.d_hidden);
    let a_k16 = if hidden_k16_valid {
        DevicePtr::from_buf(&sc.d_hidden_k16)
    } else {
        DevicePtr::null()
    };
    if num_tokens <= 512 {
        let ws = [&l.mlp_gate_up_proj];
        let outs = [(DeviceMutPtr::from_buf(&sc.d_mlp_mid), inter_local)];
        let (ran, wrote_k16) = try_forward_dense_linear_ex(
            sess,
            &DenseLinearExCall {
                a_fp16: a,
                a_k16,
                weights: &ws,
                outputs: &outs,
                out_k16: DeviceMutPtr::from_buf(&sc.d_mlp_mid_k16),
                ba_tail: None,
                dp: None,
                num_tokens,
                fuse_silu_mul: true,
                ws_ptr,
                ws_bytes,
            },
            stream,
        )?;
        if ran {
            return Ok(wrote_k16);
        }
    }
    l.mlp_gate_up_proj.forward(
        sess,
        a.as_ptr(),
        sc.d_gate_up.as_mut_ptr(),
        num_tokens,
        ws_ptr.as_mut_ptr(),
        ws_bytes,
        stream,
    )?;
    ops_norm::silu_and_mul_fp16(
        DevicePtr::from_buf(&sc.d_gate_up),
        DeviceMutPtr::from_buf(&sc.d_mlp_mid),
        num_tokens,
        inter_local,
        0.0,
        stream,
    )?;
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn forward_row_parallel_dp(
    sess: &Session,
    dp: Option<&DirectPushMailbox>,
    w: &LinearWeight,
    a_fp16: DevicePtr,
    a_k16: DevicePtr,
    out_fp16: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<bool> {
    if let Some(mb) = dp
        && num_tokens > 0
        && num_tokens <= 256
        && (num_tokens as i64) * (hidden_size as i64) <= mb.max_elems
    {
        let ws = [w];
        let outs = [(out_fp16, hidden_size)];
        let (ran_dp, _) = try_forward_dense_linear_ex(
            sess,
            &DenseLinearExCall {
                a_fp16,
                a_k16,
                weights: &ws,
                outputs: &outs,
                out_k16: DeviceMutPtr::null(),
                ba_tail: None,
                dp: Some(mb),
                num_tokens,
                fuse_silu_mul: false,
                ws_ptr,
                ws_bytes,
            },
            stream,
        )?;
        if ran_dp {
            return Ok(true);
        }
    }
    if num_tokens <= 512 {
        let ws = [w];
        let outs = [(out_fp16, hidden_size)];
        let (ran_ex, _) = try_forward_dense_linear_ex(
            sess,
            &DenseLinearExCall {
                a_fp16,
                a_k16,
                weights: &ws,
                outputs: &outs,
                out_k16: DeviceMutPtr::null(),
                ba_tail: None,
                dp: None,
                num_tokens,
                fuse_silu_mul: false,
                ws_ptr,
                ws_bytes,
            },
            stream,
        )?;
        if ran_ex {
            return Ok(false);
        }
    }
    w.forward(
        sess,
        a_fp16.as_ptr(),
        out_fp16.as_mut_ptr(),
        num_tokens,
        ws_ptr.as_mut_ptr(),
        ws_bytes,
        stream,
    )?;
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn ar_sandwich_norm(
    comm: Option<&Comm>,
    tp_size: usize,
    sc: &MuseGlimmerScratch,
    post_ln_w: DevicePtr,
    next_ln_w: DevicePtr,
    post_eps: f32,
    next_eps: f32,
    next_gemma: bool,
    num_tokens: i32,
    hidden_size: i32,
    did_direct_push: bool,
    want_k16: bool,
    cvec_dir: Option<DevicePtr>,
    cvec_scale: f32,
    stream: OnecatStream,
) -> Result<(bool, bool)> {
    if tp_size > 1 {
        let comm_ref = require_comm(comm, "MuseGlimmer ar_sandwich_norm")?;
        if (did_direct_push || num_tokens <= 64)
            && (num_tokens as i64) * (hidden_size as i64) <= 1_310_720
        {
            let desc = OnecatCommSandwichNormDesc {
                hidden_inout: sc.d_hidden.as_mut_ptr(),
                residual_inout: sc.d_residual.as_mut_ptr(),
                post_norm_weight: post_ln_w.as_ptr(),
                next_norm_weight: next_ln_w.as_ptr(),
                k16_output: if want_k16 {
                    sc.d_hidden_k16.as_mut_ptr()
                } else {
                    ptr::null_mut()
                },
                num_tokens,
                hidden_size,
                post_eps,
                next_eps,
                post_gemma_style: true,
                next_gemma_style: next_gemma,
                recv_only: did_direct_push,
            };
            let res = match cvec_dir {
                Some(dir) => ops_comm::push_1stage_sandwich_norm_cvec_fp16(
                    comm_ref,
                    &desc,
                    dir,
                    cvec_scale,
                    stream,
                ),
                None => ops_comm::push_1stage_sandwich_norm_fp16(comm_ref, &desc, stream),
            };
            match res {
                Ok(()) => return Ok((want_k16, cvec_dir.is_some())),
                Err(err) if did_direct_push => return Err(err),
                Err(_) => {}
            }
        }
        ops_comm::all_reduce(
            comm_ref,
            DevicePtr::from_buf(&sc.d_hidden),
            DeviceMutPtr::from_buf(&sc.d_hidden),
            (num_tokens as usize) * (hidden_size as usize),
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
    }
    rms_norm_inplace_or_copy(
        DevicePtr::from_buf(&sc.d_hidden),
        post_ln_w.as_ptr(),
        DeviceMutPtr::from_buf(&sc.d_hidden),
        num_tokens,
        hidden_size,
        post_eps,
        true,
        stream,
    )?;
    ops_norm::fused_add_rms_norm_fp16(
        &OnecatRmsNormDesc {
            hidden_inout: sc.d_hidden.as_mut_ptr(),
            residual_inout: sc.d_residual.as_mut_ptr(),
            weight: next_ln_w.as_ptr(),
            num_tokens,
            hidden_size,
            eps: next_eps,
            gemma_style: next_gemma,
            ..Default::default()
        },
        stream,
    )?;
    Ok((false, false))
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn rms_norm_inplace_or_copy(
    input: DevicePtr,
    weight: *const std::ffi::c_void,
    output: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    eps: f32,
    gemma_style: bool,
    stream: OnecatStream,
) -> Result<()> {
    ops_norm::rms_norm_fp16(
        &OnecatRmsNormDesc {
            input: input.as_ptr(),
            weight,
            output: output.as_mut_ptr(),
            num_tokens,
            hidden_size,
            eps,
            gemma_style,
            ..Default::default()
        },
        stream,
    )
}


#[inline]
fn nvfp4_qpn2_parts(w: &LinearWeight) -> Option<(DevicePtr, DevicePtr, f32, OnecatQuantLayout, i32, i32)> {
    match *w {
        LinearWeight::Nvfp4 {
            codes,
            scales,
            global_scale,
            layout,
            n,
            k,
        } if matches!(
            layout,
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2
                | OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_TURBOMIND
        ) && (n % 32) == 0
            && (k % 16) == 0 =>
        {
            Some((codes, scales, global_scale, layout, n, k))
        }
        _ => None,
    }
}

fn can_pipeline_prefill(sh: &MuseGlimmerShared, ws_bytes: usize) -> bool {
    let h = sh.hidden_size as usize;
    let il = sh.inter_local as usize;
    let w_gu_bytes = (2 * il * h * 2).next_multiple_of(256);
    let w_dn_bytes = (h * il * 2).next_multiple_of(256);
    if ws_bytes < w_gu_bytes + w_dn_bytes {
        return false;
    }
    sh.layers.iter().all(|l| {
        nvfp4_qpn2_parts(&l.qkvg_proj).is_some()
            && nvfp4_qpn2_parts(&l.o_proj).is_some()
            && nvfp4_qpn2_parts(&l.mlp_gate_up_proj).is_some()
            && nvfp4_qpn2_parts(&l.mlp_down_proj).is_some()
    })
}

#[inline]
fn compute_prefill_chunks(num_tokens: i32) -> [(i32, i32); 4] {
    // On Volta V100 (80 SMs) with cuBLASLt s884gemm 256x128 tile on H=6656 (26 N-tiles),
    // multiples of 384 tokens produce 26 * 3 = 78 CTAs/wave (97.5% SM efficiency -> 103.3 TFLOPS
    // vs 68-86 TFLOPS at 512/1280!). Keep c0 small enough to hide DMA(o[0]) behind o_proj(1..3).
    if num_tokens >= 3072 {
        let c0 = if num_tokens >= 5376 { 768 } else { 384 };
        let rem1 = num_tokens - c0;
        let c1 = ((rem1 / 3) / 384).max(1) * 384;
        let rem2 = rem1 - c1;
        let c2 = ((rem2 / 2) / 384).max(1) * 384;
        let c3 = rem2 - c2;
        [(0, c0), (c0, c1), (c0 + c1, c2), (c0 + c1 + c2, c3)]
    } else if num_tokens >= 1536 {
        let c0 = 384;
        let rem1 = num_tokens - c0;
        let c1 = 384;
        let rem2 = rem1 - c1;
        let c2 = 384;
        let c3 = rem2 - c2;
        [(0, c0), (c0, c1), (c0 + c1, c2), (c0 + c1 + c2, c3)]
    } else {
        let q = ((num_tokens / 4) / 16).max(1) * 16;
        let c0 = q;
        let c1 = q;
        let c2 = q;
        let c3 = num_tokens - c0 - c1 - c2;
        [(0, c0), (c0, c1), (c0 + c1, c2), (c0 + c1 + c2, c3)]
    }
}

/// 4-micro-chunk 0-SM 1-Shot TP2 DMA Exchange + Fused Local SandwichNorm+cvec +
/// Cross-Layer Causal Split-Attention Pipeline for V100 PCIe Gen3 x8.
///
/// Key properties:
///   - `comm_stream` executes 100% pure Copy-Engine `cudaMemcpyPeerAsync` (0 SMs touched,
///     zero `dma_reduce_pair` stall behind cuBLASLt TensorCore GEMMs, ~6.4 GB/s line rate).
///   - `compute_stream` fuses `my_partial + peer_partial + post_norm + res_add + cvec + next_norm`
///     into 1 single local HBM pass (`prefill_ar_sandwich_norm_cvec_fp16`).
///   - Non-uniform 256-aligned chunks `[512, 1024, 1280, 1280]` hide `DMA(o[0])` behind
///     `o_proj(1..3) + dequant(MLP)`, hide `DMA(o[1..3]) + DMA(m[0..2])` behind `MLP`, and
///     hide `DMA(m[3])` behind layer `i+1`'s `qkvg(0..2) + causal Attention(0..2816)`!
///   - 100% bit-exact FP16 output; zero quality degradation.
#[allow(clippy::too_many_arguments)]
fn forward_layer_tail_pipelined_prefill(
    sess: &Session,
    comm: &Comm,
    sh: &MuseGlimmerShared,
    swa_kv: Option<&PagedKvArena>,
    ptrs: &StepPtrs,
    l: &MuseGlimmerLayerWeights,
    sc: &MuseGlimmerScratch,
    next_norm: DevicePtr,
    next_gemma: bool,
    next_layer: Option<&MuseGlimmerLayerWeights>,
    cvec_dir: Option<DevicePtr>,
    cvec_scale: f32,
    chunks: [(i32, i32); 4],
    can_split_causal_attn: bool,
    num_tokens: i32,
    max_kv_len: i32,
    max_blocks_per_seq: i32,
    h: i32,
    inter_local: i32,
    q_dim: i32,
    kv_dim: i32,
    pre_eps: f32,
    post_eps: f32,
    compute_stream: OnecatStream,
) -> Result<(bool, bool)> {
    let comm_stream = sess.comm_stream();
    let h_usize = h as usize;
    let q_usize = q_dim as usize;
    let kv_usize = kv_dim as usize;
    let il_usize = inter_local as usize;
    let w_gu_bytes = (2 * il_usize * h_usize * 2).next_multiple_of(256);

    let (o_c, o_s, o_gs, o_lay, o_n, o_k) = nvfp4_qpn2_parts(&l.o_proj)
        .ok_or_else(|| anyhow::anyhow!("pipelined prefill requires NVFP4 QPN2 o_proj"))?;
    let (gu_c, gu_s, gu_gs, gu_lay, gu_n, gu_k) = nvfp4_qpn2_parts(&l.mlp_gate_up_proj)
        .ok_or_else(|| anyhow::anyhow!("pipelined prefill requires NVFP4 QPN2 mlp_gate_up_proj"))?;
    let (dn_c, dn_s, dn_gs, dn_lay, dn_n, dn_k) = nvfp4_qpn2_parts(&l.mlp_down_proj)
        .ok_or_else(|| anyhow::anyhow!("pipelined prefill requires NVFP4 QPN2 mlp_down_proj"))?;

    // Phase A: Dequant o_proj ONCE -> 4 micro-chunk GEMMs + 0-SM 1-shot DMA exchange into d_peer_o.
    let w_o_mut = DeviceMutPtr::from_buf(&sc.d_workspace);
    let w_o_ptr = DevicePtr::from_buf(&sc.d_workspace);
    ops_linear::nvfp4_dequant_kn_fp16(o_c, o_s, w_o_mut, o_n, o_k, o_lay, compute_stream)?;
    for (c, &(off, m_c)) in chunks.iter().enumerate() {
        let off_u = off as usize;
        let a_in = DevicePtr::from_buf_offset(&sc.d_attn_out, off_u * q_usize * 2);
        let h_out = DeviceMutPtr::from_buf_offset(&sc.d_hidden, off_u * h_usize * 2);
        let h_in = DevicePtr::from_buf_offset(&sc.d_hidden, off_u * h_usize * 2);
        let peer_o_mut = DeviceMutPtr::from_buf_offset(&sc.d_peer_o, off_u * h_usize * 2);
        ops_linear::nvfp4_gemm_predequant_kn_fp16(
            sess,
            a_in,
            w_o_ptr,
            h_out,
            m_c,
            o_n,
            o_k,
            o_gs,
            compute_stream,
        )?;
        sc.ev_gemm_o[c].record(compute_stream)?;
        ops_mem::stream_wait_event(comm_stream, &sc.ev_gemm_o[c])?;
        ops_comm::p2p_exchange_dma_fp16(
            comm,
            h_in,
            peer_o_mut,
            (m_c as usize) * h_usize,
            comm_stream,
        )?;
        sc.ev_ar_o[c].record(comm_stream)?;
    }

    // Hide MLP weight dequantization (gate_up + down) inside DMA(o[0]) flight!
    let w_gu_mut = DeviceMutPtr::from_buf(&sc.d_workspace);
    let w_gu_ptr = DevicePtr::from_buf(&sc.d_workspace);
    let w_dn_mut = DeviceMutPtr::from_buf_offset(&sc.d_workspace, w_gu_bytes);
    let w_dn_ptr = DevicePtr::from_buf_offset(&sc.d_workspace, w_gu_bytes);
    ops_linear::nvfp4_dequant_kn_fp16(gu_c, gu_s, w_gu_mut, gu_n, gu_k, gu_lay, compute_stream)?;
    ops_linear::nvfp4_dequant_kn_fp16(dn_c, dn_s, w_dn_mut, dn_n, dn_k, dn_lay, compute_stream)?;

    // Phase B: 4 micro-chunk MLPs (overlapping DMA(o[1..3]) and DMA(m[0..2]) on 0-SM Copy Engine).
    let gu_scratch_mut = DeviceMutPtr::from_buf(&sc.d_gate_up);
    let gu_scratch_ptr = DevicePtr::from_buf(&sc.d_gate_up);
    let mid_scratch_mut = DeviceMutPtr::from_buf(&sc.d_mlp_mid);
    let mid_scratch_ptr = DevicePtr::from_buf(&sc.d_mlp_mid);
    for (c, &(off, m_c)) in chunks.iter().enumerate() {
        let off_u = off as usize;
        let h_ptr = DevicePtr::from_buf_offset(&sc.d_hidden, off_u * h_usize * 2);
        let h_mut = DeviceMutPtr::from_buf_offset(&sc.d_hidden, off_u * h_usize * 2);
        let peer_o_ptr = DevicePtr::from_buf_offset(&sc.d_peer_o, off_u * h_usize * 2);
        let peer_m_mut = DeviceMutPtr::from_buf_offset(&sc.d_peer_m, off_u * h_usize * 2);
        let r_mut = DeviceMutPtr::from_buf_offset(&sc.d_residual, off_u * h_usize * 2);

        ops_mem::stream_wait_event(compute_stream, &sc.ev_ar_o[c])?;
        ops_comm::prefill_ar_sandwich_norm_cvec_fp16(
            h_ptr,
            peer_o_ptr,
            r_mut,
            l.post_attention_layernorm,
            l.pre_feedforward_layernorm,
            h_mut,
            None,
            0.0,
            post_eps,
            pre_eps,
            true,
            true,
            m_c,
            h,
            compute_stream,
        )?;
        ops_linear::nvfp4_gemm_predequant_kn_fp16(
            sess,
            h_ptr,
            w_gu_ptr,
            gu_scratch_mut,
            m_c,
            gu_n,
            gu_k,
            gu_gs,
            compute_stream,
        )?;
        ops_norm::silu_and_mul_fp16(
            gu_scratch_ptr,
            mid_scratch_mut,
            m_c,
            inter_local,
            0.0,
            compute_stream,
        )?;
        ops_linear::nvfp4_gemm_predequant_kn_fp16(
            sess,
            mid_scratch_ptr,
            w_dn_ptr,
            h_mut,
            m_c,
            dn_n,
            dn_k,
            dn_gs,
            compute_stream,
        )?;
        sc.ev_gemm_m[c].record(compute_stream)?;
        ops_mem::stream_wait_event(comm_stream, &sc.ev_gemm_m[c])?;
        ops_comm::p2p_exchange_dma_fp16(
            comm,
            h_ptr,
            peer_m_mut,
            (m_c as usize) * h_usize,
            comm_stream,
        )?;
        sc.ev_ar_m[c].record(comm_stream)?;
    }

    // Phase C: Fused post-FFN norm + cvec + next layer's qkvg_proj + causal half-Attention overlap!
    let next_qkvg_parts = next_layer.and_then(|nl| nvfp4_qpn2_parts(&nl.qkvg_proj));
    let w_qkvg_bytes = next_qkvg_parts.map_or(0usize, |(_, _, _, _, qn, qk)| {
        ((qn as usize) * (qk as usize) * 2).next_multiple_of(256)
    });
    if let Some((qc, qs, _, qlay, qn, qk)) = next_qkvg_parts {
        ops_linear::nvfp4_dequant_kn_fp16(qc, qs, w_gu_mut, qn, qk, qlay, compute_stream)?;
    }

    let do_split_attn = can_split_causal_attn
        && next_layer.is_some()
        && next_qkvg_parts.is_some()
        && sc.d_workspace.len() > w_qkvg_bytes + 32 * 1024 * 1024;

    let run_phase_c_chunk = |c: usize, off: i32, m_c: i32| -> Result<()> {
        let off_u = off as usize;
        let h_ptr = DevicePtr::from_buf_offset(&sc.d_hidden, off_u * h_usize * 2);
        let h_mut = DeviceMutPtr::from_buf_offset(&sc.d_hidden, off_u * h_usize * 2);
        let peer_m_ptr = DevicePtr::from_buf_offset(&sc.d_peer_m, off_u * h_usize * 2);
        let r_mut = DeviceMutPtr::from_buf_offset(&sc.d_residual, off_u * h_usize * 2);

        ops_mem::stream_wait_event(compute_stream, &sc.ev_ar_m[c])?;
        ops_comm::prefill_ar_sandwich_norm_cvec_fp16(
            h_ptr,
            peer_m_ptr,
            r_mut,
            l.post_feedforward_layernorm,
            next_norm,
            h_mut,
            cvec_dir,
            cvec_scale,
            post_eps,
            pre_eps,
            true,
            next_gemma,
            m_c,
            h,
            compute_stream,
        )?;
        if let Some((_, _, qgs, _, qn, qk)) = next_qkvg_parts {
            ops_linear::nvfp4_gemm_predequant_kn_fp16(
                sess,
                h_ptr,
                w_gu_ptr,
                gu_scratch_mut,
                m_c,
                qn,
                qk,
                qgs,
                compute_stream,
            )?;
            ops_tensor::split_4way_fp16(
                &OnecatSplit4WayDesc {
                    src: gu_scratch_ptr.as_ptr(),
                    out0: DeviceMutPtr::from_buf_offset(&sc.d_q, off_u * q_usize * 2).as_mut_ptr(),
                    out1: DeviceMutPtr::from_buf_offset(&sc.d_gate, off_u * q_usize * 2)
                        .as_mut_ptr(),
                    out2: DeviceMutPtr::from_buf_offset(&sc.d_k, off_u * kv_usize * 2).as_mut_ptr(),
                    out3: DeviceMutPtr::from_buf_offset(&sc.d_v, off_u * kv_usize * 2).as_mut_ptr(),
                    num_tokens: m_c,
                    d0: q_dim,
                    d1: q_dim,
                    d2: kv_dim,
                    d3: kv_dim,
                },
                compute_stream,
            )?;
        }
        Ok(())
    };

    for c in 0..3 {
        let (off, m_c) = chunks[c];
        run_phase_c_chunk(c, off, m_c)?;
    }

    if do_split_attn && let Some(nl) = next_layer {
        let split_t = chunks[0].1 + chunks[1].1 + chunks[2].1;
        let tail_t = chunks[3].1;
        let split_u = split_t as usize;
        let (arena, slot_mapping, block_table) = if nl.in_swa_ring {
            let Some(ring) = swa_kv else {
                bail!("MuseGlimmer next layer keeps KV in SWA ring, but no ring was given");
            };
            (ring, ptrs.swa_slot_mapping, ptrs.swa_block_table)
        } else {
            (&sh.kv_arena, ptrs.slot_mapping, ptrs.block_table)
        };
        let kv = arena.layer(nl.kv_layer);
        let attn_ws_ptr = DeviceMutPtr::from_buf_offset(&sc.d_workspace, w_qkvg_bytes);
        let attn_ws_bytes = sc.d_workspace.len() - w_qkvg_bytes;

        // Overlap next layer's QK-Norm+RoPE+KV-Write and Causal Attention [0..split_t]
        // directly behind DMA(m[3]) flying over PCIe on comm_stream!
        ops_attention::qk_norm_rope_kv_write(
            &OnecatQkNormRopeKvDesc {
                q: sc.d_q.as_mut_ptr(),
                k: sc.d_k.as_mut_ptr(),
                v: sc.d_v.as_ptr(),
                q_norm_w: sh.d_ones_d.as_ptr(),
                k_norm_w: sh.d_ones_d.as_ptr(),
                cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                positions: ptrs.positions.as_typed_ptr::<i32>(),
                slot_mapping: slot_mapping.as_typed_ptr::<i32>(),
                k_cache: kv.k_cache.as_mut_ptr(),
                v_cache: kv.v_cache.as_mut_ptr(),
                k_scales: kv.k_scales_mut_ptr(),
                v_scales: kv.v_scales_mut_ptr(),
                num_tokens: split_t,
                num_q_heads: sh.local_q_heads,
                num_kv_heads: sh.local_kv_heads,
                head_dim: sh.head_dim,
                rotary_dim: nl.rotary_dim,
                block_size: arena.block_size,
                rms_eps: pre_eps,
                gemma_norm: false,
                neox_style: true,
                kv_codec: arena.kv_codec,
            },
            compute_stream,
        )?;
        let pa_half1 = OnecatPagedAttnDesc {
            q: sc.d_q.as_ptr(),
            k_cache: kv.k_cache.as_ptr(),
            v_cache: kv.v_cache.as_ptr(),
            k_scales: kv.k_scales_ptr(),
            v_scales: kv.v_scales_ptr(),
            block_table: block_table.as_typed_ptr::<i32>(),
            seq_lens: DevicePtr::from_buf_offset(&sc.d_split_meta, 0).as_typed_ptr::<i32>(),
            query_start_loc: DevicePtr::from_buf_offset(&sc.d_split_meta, 4).as_typed_ptr::<i32>(),
            output: sc.d_attn_out.as_mut_ptr(),
            workspace: attn_ws_ptr.as_mut_ptr(),
            workspace_bytes: attn_ws_bytes,
            num_seqs: 1,
            num_tokens: split_t,
            max_q_len: split_t,
            max_kv_len: max_kv_len - tail_t,
            max_blocks_per_seq,
            num_q_heads: sh.local_q_heads,
            num_kv_heads: sh.local_kv_heads,
            head_dim: sh.head_dim,
            block_size: arena.block_size,
            sliding_window: nl.sliding_window,
            softmax_scale: sh.softmax_scale,
            kv_codec: arena.kv_codec,
            is_causal: true,
        };
        ops_attention::paged_attention_gated_fp16(
            sess,
            &pa_half1,
            DevicePtr::from_buf(&sc.d_gate),
            compute_stream,
        )?;

        // Now finish chunk 3 (ev_ar_m[3] is already complete!) + half-2 QK-Norm/RoPE/KV + Attention!
        run_phase_c_chunk(3, chunks[3].0, chunks[3].1)?;
        ops_attention::qk_norm_rope_kv_write(
            &OnecatQkNormRopeKvDesc {
                q: DeviceMutPtr::from_buf_offset(&sc.d_q, split_u * q_usize * 2).as_mut_ptr(),
                k: DeviceMutPtr::from_buf_offset(&sc.d_k, split_u * kv_usize * 2).as_mut_ptr(),
                v: DevicePtr::from_buf_offset(&sc.d_v, split_u * kv_usize * 2).as_ptr(),
                q_norm_w: sh.d_ones_d.as_ptr(),
                k_norm_w: sh.d_ones_d.as_ptr(),
                cos_sin_cache: sh.cos_sin_cache.as_ptr(),
                positions: ptrs.positions.byte_add(split_u * 4).as_typed_ptr::<i32>(),
                slot_mapping: slot_mapping.byte_add(split_u * 4).as_typed_ptr::<i32>(),
                k_cache: kv.k_cache.as_mut_ptr(),
                v_cache: kv.v_cache.as_mut_ptr(),
                k_scales: kv.k_scales_mut_ptr(),
                v_scales: kv.v_scales_mut_ptr(),
                num_tokens: tail_t,
                num_q_heads: sh.local_q_heads,
                num_kv_heads: sh.local_kv_heads,
                head_dim: sh.head_dim,
                rotary_dim: nl.rotary_dim,
                block_size: arena.block_size,
                rms_eps: pre_eps,
                gemma_norm: false,
                neox_style: true,
                kv_codec: arena.kv_codec,
            },
            compute_stream,
        )?;
        let pa_half2 = OnecatPagedAttnDesc {
            q: DevicePtr::from_buf_offset(&sc.d_q, split_u * q_usize * 2).as_ptr(),
            k_cache: kv.k_cache.as_ptr(),
            v_cache: kv.v_cache.as_ptr(),
            k_scales: kv.k_scales_ptr(),
            v_scales: kv.v_scales_ptr(),
            block_table: block_table.as_typed_ptr::<i32>(),
            seq_lens: ptrs.seq_lens.as_typed_ptr::<i32>(),
            query_start_loc: DevicePtr::from_buf_offset(&sc.d_split_meta, 12).as_typed_ptr::<i32>(),
            output: DeviceMutPtr::from_buf_offset(&sc.d_attn_out, split_u * q_usize * 2)
                .as_mut_ptr(),
            workspace: attn_ws_ptr.as_mut_ptr(),
            workspace_bytes: attn_ws_bytes,
            num_seqs: 1,
            num_tokens: tail_t,
            max_q_len: tail_t,
            max_kv_len,
            max_blocks_per_seq,
            num_q_heads: sh.local_q_heads,
            num_kv_heads: sh.local_kv_heads,
            head_dim: sh.head_dim,
            block_size: arena.block_size,
            sliding_window: nl.sliding_window,
            softmax_scale: sh.softmax_scale,
            kv_codec: arena.kv_codec,
            is_causal: true,
        };
        ops_attention::paged_attention_gated_fp16(
            sess,
            &pa_half2,
            DevicePtr::from_buf_offset(&sc.d_gate, split_u * q_usize * 2),
            compute_stream,
        )?;
        let _ = num_tokens;
        return Ok((true, true));
    }

    run_phase_c_chunk(3, chunks[3].0, chunks[3].1)?;
    Ok((next_qkvg_parts.is_some(), false))
}
