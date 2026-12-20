// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Pure-SM70 Muse-Glimmer 1.5 Vision Transformer + Pixel-Shuffle Projector.
//
// Matches `MuseGlimmerForConditionalGeneration` / `llama.cpp` `mtmd_graph_muse_glimmer`:
//   - 50-layer ViT (H=1536, 16 heads, D=96, FFN=8960, LayerNorm eps=1e-5, GELU)
//   - 3:1 Window (32x32) / Full Attention via zero-copy `varlen_sdpa_fp16` (`cu_seqlens_win/full`)
//   - 2D RoPE (1-indexed W/H halves, interleaved, theta=10000.0)
//   - Bilinear-interpolated learned 32x32 pos_emb + static-folded Conv3d patch_embed
//   - 2x2 pixel-shuffle gather via `embedding_lookup_fp16` + 3-layer GELU projector -> 6656
// Strictly zero `unsafe`, zero `.unwrap()/.expect()`.

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::vision as ops_vision;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatSplit4WayDesc, OnecatStream,
    OnecatVisionLayerNormDesc, OnecatVisionPatchifyDesc, OnecatVisionRope2dDesc,
    OnecatVisionSdpaDesc, Session,
};
use onecat_weights::{MUSE_GLIMMER_VISION_RESIDUAL_SCALE, WeightArena};
use tracing::info;

use crate::preprocess::RgbImage;
use crate::tower_types::VisionLinear;

pub use crate::muse_glimmer_preprocess::{
    MUSE_GLIMMER_IMAGE_END_TOKEN_ID, MUSE_GLIMMER_IMAGE_START_TOKEN_ID,
    MUSE_GLIMMER_IMAGE_TOKEN_ID, MUSE_GLIMMER_MAX_IMAGE_TOKENS, MUSE_GLIMMER_MERGE_SIZE,
    MUSE_GLIMMER_NORM_EPS, MUSE_GLIMMER_NUM_HEADS, MUSE_GLIMMER_PATCH_SIZE,
    MUSE_GLIMMER_ROPE_THETA, MUSE_GLIMMER_SPARSE_FACTOR, MuseGlimmerGrid, plan_muse_glimmer_grid,
};
use crate::muse_glimmer_preprocess::{MuseGlimmerShapeCache, f16_to_f32, prepare_host_inputs};

/// Inverse downscale applied to residual-writing ViT GEMM outputs so the packed
/// `proj.bias` / `fc2.bias` (pre-scaled in `.1cw`) and the outer residual stream stay
/// inside FP16 range. LayerNorm is invariant to this power-of-two scale.
const VISION_RESIDUAL_INV: f32 = 1.0 / MUSE_GLIMMER_VISION_RESIDUAL_SCALE;
/// LayerNorm eps adjusted for the downscaled residual stream (`var` scales by `1/S^2`).
const VISION_NORM_EPS_SCALED: f32 = MUSE_GLIMMER_NORM_EPS
    / (MUSE_GLIMMER_VISION_RESIDUAL_SCALE * MUSE_GLIMMER_VISION_RESIDUAL_SCALE);

struct MuseGlimmerBlockWeights {
    norm1_w: DevicePtr,
    norm1_b: DevicePtr,
    qkv: VisionLinear,
    proj: VisionLinear,
    norm2_w: DevicePtr,
    norm2_b: DevicePtr,
    fc1: VisionLinear,
    fc2: VisionLinear,
}

/// Reusable GPU scratch workspace for `MuseGlimmerVisionTower` (bounded by sub-batching).
#[derive(Default)]
pub struct MuseGlimmerVisionWorkspace {
    cap_patches: usize,
    cap_merged: usize,
    cap_windows: usize,
    cap_images: usize,
    d_raw_rgb: Option<DeviceBuffer>,
    d_patch_fp16: Option<DeviceBuffer>,
    d_hidden: Option<DeviceBuffer>,
    d_residual: Option<DeviceBuffer>,
    d_normed: Option<DeviceBuffer>,
    d_qkv: Option<DeviceBuffer>,
    d_q: Option<DeviceBuffer>,
    d_k: Option<DeviceBuffer>,
    d_v: Option<DeviceBuffer>,
    d_attn_out: Option<DeviceBuffer>,
    d_ffn_mid: Option<DeviceBuffer>,
    d_rope_cos: Option<DeviceBuffer>,
    d_rope_sin: Option<DeviceBuffer>,
    d_cu_win: Option<DeviceBuffer>,
    d_cu_full: Option<DeviceBuffer>,
    d_gather_ids: Option<DeviceBuffer>,
    d_merged: Option<DeviceBuffer>,
    d_proj_mid1: Option<DeviceBuffer>,
    d_proj_mid2: Option<DeviceBuffer>,
    d_proj_out: Option<DeviceBuffer>,
    pub(super) shape_cache: MuseGlimmerShapeCache,
}

impl MuseGlimmerVisionWorkspace {
    fn ensure_capacity(
        &mut self,
        sess: &Session,
        tower: &MuseGlimmerVisionTower,
        num_patches: usize,
        num_merged: usize,
        num_windows: usize,
        num_images: usize,
    ) -> Result<()> {
        let p = num_patches.max(1);
        let m = num_merged.max(1);
        let w = num_windows.max(1);
        let imgs = num_images.max(1);
        let h = tower.hidden_size;
        let local_h = tower.local_hidden_size;
        let local_inter = tower.local_intermediate_size;
        let patch_dim = 3 * tower.patch_size * tower.patch_size;
        let half_hd = tower.head_dim / 2;
        let m2 = tower.merge_size * tower.merge_size;

        if p > self.cap_patches {
            self.d_raw_rgb = Some(sess.alloc_buffer(p * patch_dim)?);
            self.d_patch_fp16 = Some(sess.alloc_buffer(p * patch_dim * 2)?);
            self.d_hidden = Some(sess.alloc_buffer(p * h * 2)?);
            self.d_residual = Some(sess.alloc_buffer(p * h * 2)?);
            self.d_normed = Some(sess.alloc_buffer(p * h * 2)?);
            self.d_qkv = Some(sess.alloc_buffer(p * 3 * local_h * 2)?);
            self.d_q = Some(sess.alloc_buffer(p * local_h * 2)?);
            self.d_k = Some(sess.alloc_buffer(p * local_h * 2)?);
            self.d_v = Some(sess.alloc_buffer(p * local_h * 2)?);
            self.d_attn_out = Some(sess.alloc_buffer(p * local_h * 2)?);
            self.d_ffn_mid = Some(sess.alloc_buffer(p * local_inter * 2)?);
            self.d_rope_cos = Some(sess.alloc_buffer(p * half_hd * 4)?);
            self.d_rope_sin = Some(sess.alloc_buffer(p * half_hd * 4)?);
            self.d_gather_ids = Some(sess.alloc_buffer(p * 4)?);
            self.cap_patches = p;
        }
        if m > self.cap_merged {
            self.d_merged = Some(sess.alloc_buffer(m * m2 * h * 2)?);
            self.d_proj_mid1 = Some(sess.alloc_buffer(m * tower.adapter_hidden_size * 2)?);
            self.d_proj_mid2 = Some(sess.alloc_buffer(m * tower.adapter_hidden_size * 2)?);
            self.d_proj_out = Some(sess.alloc_buffer(m * tower.text_hidden_size * 2)?);
            self.cap_merged = m;
        }
        if w > self.cap_windows {
            self.d_cu_win = Some(sess.alloc_buffer((w + 1) * 4)?);
            self.cap_windows = w;
        }
        if imgs > self.cap_images {
            self.d_cu_full = Some(sess.alloc_buffer((imgs + 1) * 4)?);
            self.cap_images = imgs;
        }
        Ok(())
    }
}

/// Pure-SM70 TP-sharded Muse-Glimmer 1.5 Vision Tower + 2x2 Pixel-Shuffle Projector.
pub struct MuseGlimmerVisionTower {
    pub hidden_size: usize,
    pub local_hidden_size: usize,
    pub local_intermediate_size: usize,
    pub local_num_heads: usize,
    pub head_dim: usize,
    pub patch_size: usize,
    pub merge_size: usize,
    pub pos_grid_side: usize,
    pub adapter_hidden_size: usize,
    pub text_hidden_size: usize,
    pub tp_size: usize,
    patch_embedding: VisionLinear,
    pos_emb_host: Vec<f32>,
    ln_pre_w: DevicePtr,
    ln_pre_b: DevicePtr,
    ln_post_w: DevicePtr,
    ln_post_b: DevicePtr,
    blocks: Vec<MuseGlimmerBlockWeights>,
    adapter_fc1: VisionLinear,
    adapter_fc2: VisionLinear,
    vision_projection: VisionLinear,
}

fn req_linear(arena: &WeightArena, w_name: &str, b_name: Option<&str>) -> Result<VisionLinear> {
    let (wm, wp) = arena.get(w_name)?;
    if wm.shape.len() != 2 {
        bail!(
            "Muse-Glimmer vision '{w_name}' expected 2D, got {:?}",
            wm.shape
        );
    }
    let bias = match b_name {
        Some(bn) => Some(DevicePtr::from_raw(arena.get(bn)?.1)),
        None => None,
    };
    Ok(VisionLinear {
        weight: DevicePtr::from_raw(wp),
        bias,
        out_features: wm.shape[0] as i32,
        in_features: wm.shape[1] as i32,
    })
}

fn req_ptr(arena: &WeightArena, name: &str) -> Result<DevicePtr> {
    Ok(DevicePtr::from_raw(arena.get(name)?.1))
}

impl MuseGlimmerVisionTower {
    /// Auto-loads the Muse-Glimmer vision tower from `arena` if `vision.patch_embedding.weight` exists.
    pub fn from_arena(
        arena: &WeightArena,
        tp_size: usize,
        rank: usize,
        stream: OnecatStream,
    ) -> Result<Option<Self>> {
        if arena.get_opt("vision.patch_embedding.weight").is_none() {
            return Ok(None);
        }
        let patch_embedding = req_linear(arena, "vision.patch_embedding.weight", None)?;
        let hidden_size = patch_embedding.out_features as usize;
        let tp = tp_size.max(1);
        if !hidden_size.is_multiple_of(tp) || !MUSE_GLIMMER_NUM_HEADS.is_multiple_of(tp) {
            bail!(
                "Muse-Glimmer vision H={hidden_size} heads={MUSE_GLIMMER_NUM_HEADS} not div by tp={tp}"
            );
        }
        let local_hidden_size = hidden_size / tp;
        let local_num_heads = MUSE_GLIMMER_NUM_HEADS / tp;
        let head_dim = hidden_size / MUSE_GLIMMER_NUM_HEADS;

        let (pos_meta, pos_raw) = arena.get("vision.position_embedding_table.weight")?;
        if pos_meta.shape.len() != 2 || pos_meta.shape[1] as usize != hidden_size {
            bail!(
                "unexpected vision.position_embedding_table shape {:?}",
                pos_meta.shape
            );
        }
        let pos_len = pos_meta.shape[0] as usize;
        let pos_grid_side = (pos_len as f64).sqrt().round() as usize;
        if pos_grid_side * pos_grid_side != pos_len {
            bail!("position_embedding_table len {pos_len} is not a perfect square");
        }
        let mut pos_fp16 = vec![0u16; pos_len * hidden_size];
        ops_mem::memcpy_d2h_slice_async(&mut pos_fp16, DevicePtr::from_raw(pos_raw), stream)?;
        ops_mem::stream_sync(stream)?;
        let pos_emb_host: Vec<f32> = pos_fp16.into_iter().map(f16_to_f32).collect();

        let num_layers = (0usize..)
            .take_while(|l| {
                arena
                    .get_opt(&format!("vision.layers.{l}.attn.qkv.weight"))
                    .is_some()
            })
            .count();
        if num_layers == 0 {
            bail!("vision.patch_embedding.weight present but zero vision.layers found");
        }

        let add_rank0_bias = rank == 0;
        let mut blocks = Vec::with_capacity(num_layers);
        let mut local_intermediate_size = 0usize;
        for l in 0..num_layers {
            let p = format!("vision.layers.{l}");
            let qkv = req_linear(
                arena,
                &format!("{p}.attn.qkv.weight"),
                Some(&format!("{p}.attn.qkv.bias")),
            )?;
            let proj_b = format!("{p}.attn.proj.bias");
            let proj = req_linear(
                arena,
                &format!("{p}.attn.proj.weight"),
                add_rank0_bias.then_some(proj_b.as_str()),
            )?;
            let fc1 = req_linear(
                arena,
                &format!("{p}.mlp.fc1.weight"),
                Some(&format!("{p}.mlp.fc1.bias")),
            )?;
            let fc2_b = format!("{p}.mlp.fc2.bias");
            let fc2 = req_linear(
                arena,
                &format!("{p}.mlp.fc2.weight"),
                add_rank0_bias.then_some(fc2_b.as_str()),
            )?;
            if l == 0 {
                local_intermediate_size = fc1.out_features as usize;
            }
            blocks.push(MuseGlimmerBlockWeights {
                norm1_w: req_ptr(arena, &format!("{p}.norm1.weight"))?,
                norm1_b: req_ptr(arena, &format!("{p}.norm1.bias"))?,
                qkv,
                proj,
                norm2_w: req_ptr(arena, &format!("{p}.norm2.weight"))?,
                norm2_b: req_ptr(arena, &format!("{p}.norm2.bias"))?,
                fc1,
                fc2,
            });
        }

        let adapter_fc1 = req_linear(arena, "vision.adapter.fc1.weight", None)?;
        let adapter_fc2 = req_linear(arena, "vision.adapter.fc2.weight", None)?;
        let vision_projection = req_linear(arena, "vision.projection.weight", None)?;
        let adapter_hidden_size = adapter_fc1.out_features as usize;
        let text_hidden_size = vision_projection.out_features as usize;

        if rank == 0 {
            info!(
                layers = num_layers,
                hidden_size,
                local_num_heads,
                head_dim,
                local_intermediate_size,
                adapter_hidden_size,
                text_hidden_size,
                tp,
                "initialized MuseGlimmerVisionTower"
            );
        }

        Ok(Some(Self {
            hidden_size,
            local_hidden_size,
            local_intermediate_size,
            local_num_heads,
            head_dim,
            patch_size: MUSE_GLIMMER_PATCH_SIZE,
            merge_size: MUSE_GLIMMER_MERGE_SIZE,
            pos_grid_side,
            adapter_hidden_size,
            text_hidden_size,
            tp_size: tp,
            patch_embedding,
            pos_emb_host,
            ln_pre_w: req_ptr(arena, "vision.ln_pre.weight")?,
            ln_pre_b: req_ptr(arena, "vision.ln_pre.bias")?,
            ln_post_w: req_ptr(arena, "vision.ln_post.weight")?,
            ln_post_b: req_ptr(arena, "vision.ln_post.bias")?,
            blocks,
            adapter_fc1,
            adapter_fc2,
            vision_projection,
        }))
    }

    /// Encodes a batch of pre-resized RGB images into projected `[total_merged, text_hidden]` FP16.
    pub fn encode_images(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        images: &[&RgbImage],
        ws: &mut MuseGlimmerVisionWorkspace,
        stream: OnecatStream,
    ) -> Result<(DevicePtr, usize)> {
        let ps = self.patch_size;
        let ms = self.merge_size;
        let h = self.hidden_size;
        let patch_bytes = ps * ps * 3;
        let prep = prepare_host_inputs(
            images,
            ps,
            ms,
            h,
            self.pos_grid_side,
            &self.pos_emb_host,
            MUSE_GLIMMER_ROPE_THETA,
            &mut ws.shape_cache,
        )?;
        let total_patches = prep.total_patches;
        let total_merged = prep.total_merged;
        let num_windows = prep.num_windows;
        ws.ensure_capacity(
            sess,
            self,
            total_patches,
            total_merged,
            num_windows,
            images.len(),
        )?;

        let d_raw = ws
            .d_raw_rgb
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_raw"))?;
        let d_patch = ws
            .d_patch_fp16
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_patch"))?;
        let d_hidden = ws
            .d_hidden
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_hidden"))?;
        let d_res = ws
            .d_residual
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_res"))?;
        let d_norm = ws
            .d_normed
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_norm"))?;
        let d_qkv = ws
            .d_qkv
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_qkv"))?;
        let d_q = ws.d_q.as_ref().ok_or_else(|| anyhow::anyhow!("ws d_q"))?;
        let d_k = ws.d_k.as_ref().ok_or_else(|| anyhow::anyhow!("ws d_k"))?;
        let d_v = ws.d_v.as_ref().ok_or_else(|| anyhow::anyhow!("ws d_v"))?;
        let d_attn = ws
            .d_attn_out
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_attn"))?;
        let d_ffn = ws
            .d_ffn_mid
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_ffn"))?;
        let d_rcos = ws
            .d_rope_cos
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_rcos"))?;
        let d_rsin = ws
            .d_rope_sin
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_rsin"))?;
        let d_cu_w = ws
            .d_cu_win
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_cu_w"))?;
        let d_cu_f = ws
            .d_cu_full
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_cu_f"))?;
        let d_gids = ws
            .d_gather_ids
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_gids"))?;
        let d_merged = ws
            .d_merged
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_merged"))?;
        let d_pm1 = ws
            .d_proj_mid1
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_pm1"))?;
        let d_pm2 = ws
            .d_proj_mid2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_pm2"))?;
        let d_pout = ws
            .d_proj_out
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ws d_pout"))?;

        d_raw.copy_from_host_slice(&prep.raw_rgb, stream)?;
        d_hidden.copy_from_host_slice(&prep.pos_emb_fp16, stream)?;
        d_rcos.copy_from_host_slice(&prep.rope_cos, stream)?;
        d_rsin.copy_from_host_slice(&prep.rope_sin, stream)?;
        d_cu_w.copy_from_host_slice(&prep.cu_win, stream)?;
        d_cu_f.copy_from_host_slice(&prep.cu_full, stream)?;
        d_gids.copy_from_host_slice(&prep.gather_ids, stream)?;

        let n_i32 = total_patches as i32;
        let h_i32 = h as i32;
        let local_h_i32 = self.local_hidden_size as i32;
        let local_heads_i32 = self.local_num_heads as i32;
        let hd_i32 = self.head_dim as i32;
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let tp_comm = (self.tp_size > 1).then_some(comm).flatten();

        // 1. Patchify -> patch_embedding + pos_emb (beta=1.0) -> ln_pre -> layer 0 norm1.
        ops_vision::normalize_patchify_fp16(
            &OnecatVisionPatchifyDesc {
                src_rgb_u8: d_raw.as_ptr() as *const u8,
                dst_fp16: d_patch.as_mut_ptr(),
                num_patches: n_i32,
                patch_dim: patch_bytes as i32,
                mean_r: 0.5,
                mean_g: 0.5,
                mean_b: 0.5,
                std_r: 0.5,
                std_g: 0.5,
                std_b: 0.5,
                dst_channel_first: true,
            },
            stream,
        )?;
        self.patch_embedding.forward(
            sess,
            DevicePtr::from_buf(d_patch),
            DeviceMutPtr::from_buf(d_hidden),
            n_i32,
            1.0,
            stream,
        )?;
        ops_vision::layernorm_fp16(
            &OnecatVisionLayerNormDesc {
                input: d_hidden.as_ptr(),
                residual_in: std::ptr::null(),
                gamma: self.ln_pre_w.as_ptr(),
                beta: self.ln_pre_b.as_ptr(),
                output: d_res.as_mut_ptr(),
                residual_out: std::ptr::null_mut(),
                num_tokens: n_i32,
                hidden_size: h_i32,
                eps: MUSE_GLIMMER_NORM_EPS,
            },
            stream,
        )?;
        ops_vision::layernorm_fp16(
            &OnecatVisionLayerNormDesc {
                input: d_res.as_ptr(),
                residual_in: std::ptr::null(),
                gamma: self.blocks[0].norm1_w.as_ptr(),
                beta: self.blocks[0].norm1_b.as_ptr(),
                output: d_norm.as_mut_ptr(),
                residual_out: std::ptr::null_mut(),
                num_tokens: n_i32,
                hidden_size: h_i32,
                eps: VISION_NORM_EPS_SCALED,
            },
            stream,
        )?;

        // 2. 50 ViT layers (3:1 window/full attention, 2D RoPE, LayerNorm, GELU MLP).
        let num_blocks = self.blocks.len();
        for (l, blk) in self.blocks.iter().enumerate() {
            blk.qkv.forward(
                sess,
                DevicePtr::from_buf(d_norm),
                DeviceMutPtr::from_buf(d_qkv),
                n_i32,
                0.0,
                stream,
            )?;
            ops_tensor::split_4way_fp16(
                &OnecatSplit4WayDesc {
                    src: d_qkv.as_ptr(),
                    out0: d_q.as_mut_ptr(),
                    out1: d_k.as_mut_ptr(),
                    out2: d_v.as_mut_ptr(),
                    out3: DeviceMutPtr::null().as_mut_ptr(),
                    num_tokens: n_i32,
                    d0: local_h_i32,
                    d1: local_h_i32,
                    d2: local_h_i32,
                    d3: 0,
                },
                stream,
            )?;
            ops_vision::rope_2d_fp16(
                &OnecatVisionRope2dDesc {
                    q_inout: d_q.as_mut_ptr(),
                    k_inout: d_k.as_mut_ptr(),
                    rotary_pos_cos: DevicePtr::from_buf(d_rcos).as_typed_ptr::<f32>(),
                    rotary_pos_sin: DevicePtr::from_buf(d_rsin).as_typed_ptr::<f32>(),
                    total_tokens: n_i32,
                    num_heads: local_heads_i32,
                    head_dim: hd_i32,
                    neox_style: true,
                },
                stream,
            )?;
            let is_global =
                (l + 1 == num_blocks) || (l + 1).is_multiple_of(MUSE_GLIMMER_SPARSE_FACTOR);
            let (cu_ptr, cu_cnt) = if is_global {
                (
                    DevicePtr::from_buf(d_cu_f).as_typed_ptr::<i32>(),
                    images.len() as i32,
                )
            } else {
                (
                    DevicePtr::from_buf(d_cu_w).as_typed_ptr::<i32>(),
                    num_windows as i32,
                )
            };
            ops_vision::varlen_sdpa_fp16(
                &OnecatVisionSdpaDesc {
                    q: d_q.as_ptr(),
                    k: d_k.as_ptr(),
                    v: d_v.as_ptr(),
                    cu_seqlens: cu_ptr,
                    output: d_attn.as_mut_ptr(),
                    total_tokens: n_i32,
                    num_images: cu_cnt,
                    num_heads: local_heads_i32,
                    head_dim: hd_i32,
                    softmax_scale: scale,
                },
                stream,
            )?;
            blk.proj.forward_alpha(
                sess,
                DevicePtr::from_buf(d_attn),
                DeviceMutPtr::from_buf(d_hidden),
                n_i32,
                VISION_RESIDUAL_INV,
                0.0,
                stream,
            )?;
            if let Some(c) = tp_comm {
                ops_comm::all_reduce(
                    c,
                    DevicePtr::from_buf(d_hidden),
                    DeviceMutPtr::from_buf(d_hidden),
                    total_patches * h,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
            }
            ops_vision::layernorm_fp16(
                &OnecatVisionLayerNormDesc {
                    input: d_hidden.as_ptr(),
                    residual_in: d_res.as_ptr(),
                    gamma: blk.norm2_w.as_ptr(),
                    beta: blk.norm2_b.as_ptr(),
                    output: d_norm.as_mut_ptr(),
                    residual_out: d_res.as_mut_ptr(),
                    num_tokens: n_i32,
                    hidden_size: h_i32,
                    eps: VISION_NORM_EPS_SCALED,
                },
                stream,
            )?;
            blk.fc1.forward(
                sess,
                DevicePtr::from_buf(d_norm),
                DeviceMutPtr::from_buf(d_ffn),
                n_i32,
                0.0,
                stream,
            )?;
            ops_vision::gelu_fp16(
                DevicePtr::from_buf(d_ffn),
                DeviceMutPtr::from_buf(d_ffn),
                (total_patches * self.local_intermediate_size) as i64,
                stream,
            )?;
            blk.fc2.forward_alpha(
                sess,
                DevicePtr::from_buf(d_ffn),
                DeviceMutPtr::from_buf(d_hidden),
                n_i32,
                VISION_RESIDUAL_INV,
                0.0,
                stream,
            )?;
            if let Some(c) = tp_comm {
                ops_comm::all_reduce(
                    c,
                    DevicePtr::from_buf(d_hidden),
                    DeviceMutPtr::from_buf(d_hidden),
                    total_patches * h,
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
            }
            let (next_w, next_b) = if l + 1 < num_blocks {
                (self.blocks[l + 1].norm1_w, self.blocks[l + 1].norm1_b)
            } else {
                (self.ln_post_w, self.ln_post_b)
            };
            ops_vision::layernorm_fp16(
                &OnecatVisionLayerNormDesc {
                    input: d_hidden.as_ptr(),
                    residual_in: d_res.as_ptr(),
                    gamma: next_w.as_ptr(),
                    beta: next_b.as_ptr(),
                    output: d_norm.as_mut_ptr(),
                    residual_out: d_res.as_mut_ptr(),
                    num_tokens: n_i32,
                    hidden_size: h_i32,
                    eps: VISION_NORM_EPS_SCALED,
                },
                stream,
            )?;
        }

        // 3. `d_norm` holds `ln_post(x)`. Un-permute + 2x2 pixel-shuffle gather -> 3-layer projector.
        ops_tensor::embedding_lookup_fp16(
            DevicePtr::from_buf(d_gids),
            DevicePtr::from_buf(d_norm),
            DeviceMutPtr::from_buf(d_merged),
            n_i32,
            h_i32,
            n_i32,
            stream,
        )?;
        let m_i32 = total_merged as i32;
        let ah_elems = (total_merged * self.adapter_hidden_size) as i64;
        self.adapter_fc1.forward(
            sess,
            DevicePtr::from_buf(d_merged),
            DeviceMutPtr::from_buf(d_pm1),
            m_i32,
            0.0,
            stream,
        )?;
        ops_vision::gelu_fp16(
            DevicePtr::from_buf(d_pm1),
            DeviceMutPtr::from_buf(d_pm1),
            ah_elems,
            stream,
        )?;
        self.adapter_fc2.forward(
            sess,
            DevicePtr::from_buf(d_pm1),
            DeviceMutPtr::from_buf(d_pm2),
            m_i32,
            0.0,
            stream,
        )?;
        ops_vision::gelu_fp16(
            DevicePtr::from_buf(d_pm2),
            DeviceMutPtr::from_buf(d_pm2),
            ah_elems,
            stream,
        )?;
        self.vision_projection.forward(
            sess,
            DevicePtr::from_buf(d_pm2),
            DeviceMutPtr::from_buf(d_pout),
            m_i32,
            0.0,
            stream,
        )?;
        Ok((DevicePtr::from_buf(d_pout), total_merged))
    }
}
