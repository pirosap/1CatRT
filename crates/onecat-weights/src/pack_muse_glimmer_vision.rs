// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Pure-Rust Muse-Glimmer 1.5 Vision Tower & Projector `.1cw` Packer.
//
// Handles mixed-precision vision checkpoints (BF16 / MXFP8 UE8M0 / NVFP4 ModelOpt):
//   - Folds static-image temporal patch_embedding `[H, T=2, C=3, 14, 14]` -> `[H, 3*14*14]` FP16
//   - Permutes `vision_adapter.fc1.weight` columns `[c, s] -> [s, c]` for 0-ULP pixel shuffle
//   - TP-shards 50-layer ViT QKV / proj / MLP fc1 / fc2 across ranks (replicated norms & biases)
// Strictly zero `unsafe`, zero `.unwrap()/.expect()`.

use anyhow::{Result, bail};

use crate::gguf_dequant::f32_to_f16;
use crate::onecw_writer::OnecwWriter;
use crate::pack_ops::{
    bytes_to_f32, bytes_to_fp16, bytes_to_fp16_scaled, concat_rows, dequant_fp8_block_to_fp16,
    dequant_nvfp4_to_fp16, fp8_e4m3_to_f32, read_scalar_max_f32,
};
use crate::safetensors::SafetensorsSource;
use crate::source::{SourceDtype, WeightSource};

use super::{emit_rep_fp16_all, emit_rep_raw_all};

/// Downscale for the FP16-safe Muse-Glimmer Vision residual stream (see packer `emit_replicated`).
pub const MUSE_GLIMMER_VISION_RESIDUAL_SCALE: f32 = 32.0;

/// Detected Muse-Glimmer vision tower metadata in a raw Safetensors source.
#[derive(Debug, Clone, Copy)]
pub(super) struct MuseGlimmerVisionPlan {
    pub(super) prefix: &'static str,
    pub(super) num_layers: usize,
    pub(super) hidden_size: usize,
    pub(super) intermediate_size: usize,
    pub(super) patch_temporal: usize,
    pub(super) merge_size: usize,
}

/// Detects Muse-Glimmer vision tower weights in `src`.
pub(super) fn detect_from_config(
    root: &serde_json::Value,
    src: &SafetensorsSource,
) -> Option<MuseGlimmerVisionPlan> {
    let vc = root.get("vision_config");
    let patch_temporal = vc
        .and_then(|v| v.get("patch_temporal"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(2) as usize;
    let merge_size = vc
        .and_then(|v| v.get("merge_size"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(2) as usize;
    let prefix = if src
        .meta("model.vision_tower.patch_embedder.patch_embedding.weight")
        .is_some()
    {
        "model"
    } else if src
        .meta("vision_tower.patch_embedder.patch_embedding.weight")
        .is_some()
    {
        ""
    } else {
        return None;
    };
    let join = |rel: &str| {
        if prefix.is_empty() {
            rel.to_string()
        } else {
            format!("{prefix}.{rel}")
        }
    };
    let num_layers = (0usize..)
        .take_while(|l| {
            src.meta(&join(&format!(
                "vision_tower.layers.{l}.attn.q_proj.weight"
            )))
            .is_some()
        })
        .count();
    if num_layers == 0 {
        return None;
    }
    let pe_meta = src.meta(&join("vision_tower.patch_embedder.patch_embedding.weight"))?;
    let fc1_meta = src.meta(&join("vision_tower.layers.0.mlp.fc1.weight"))?;
    if pe_meta.shape.len() != 2 || fc1_meta.shape.len() != 2 {
        return None;
    }
    Some(MuseGlimmerVisionPlan {
        prefix,
        num_layers,
        hidden_size: pe_meta.shape[0],
        intermediate_size: fc1_meta.shape[0],
        patch_temporal: patch_temporal.max(1),
        merge_size: merge_size.max(1),
    })
}

fn join_pfx(prefix: &str, rel: &str) -> String {
    if prefix.is_empty() {
        rel.to_string()
    } else {
        format!("{prefix}.{rel}")
    }
}

#[inline]
fn ue8m0_to_f32(e8m0: u8) -> f32 {
    match e8m0 {
        255 => f32::NAN,
        0 => f32::from_bits(1u32 << 22),
        v => f32::from_bits((v as u32) << 23),
    }
}

/// Exact MXFP8 dequantization (`e4m3[code] * 2^(e8m0 - 127)` per 32 along K) -> FP16 bytes.
fn dequant_mxfp8_to_fp16(codes: &[u8], scales: &[u8], rows: usize, k: usize) -> Result<Vec<u8>> {
    if !k.is_multiple_of(32) {
        bail!("Muse-Glimmer vision MXFP8 requires K % 32 == 0, got K={k}");
    }
    let groups = k / 32;
    if codes.len() != rows * k || scales.len() != rows * groups {
        bail!(
            "Muse-Glimmer vision MXFP8 size mismatch: codes={} scales={} for [{rows}, {k}]",
            codes.len(),
            scales.len()
        );
    }
    let mut out = Vec::with_capacity(rows * k * 2);
    for r in 0..rows {
        let c_row = &codes[r * k..(r + 1) * k];
        let s_row = &scales[r * groups..(r + 1) * groups];
        for (g, &e8m0) in s_row.iter().enumerate() {
            let scale = ue8m0_to_f32(e8m0);
            for &code in &c_row[g * 32..(g + 1) * 32] {
                out.extend_from_slice(&f32_to_f16(fp8_e4m3_to_f32(code) * scale).to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Reads a 2D vision linear weight (BF16/F16/F32, MXFP8, FP8-block, or NVFP4) as dense FP16.
fn read_vision_linear_fp16(
    src: &SafetensorsSource,
    hf_prefix: &str,
) -> Result<(Vec<u8>, usize, usize)> {
    let w_key = format!("{hf_prefix}.weight");
    let meta = src
        .meta(&w_key)
        .ok_or_else(|| anyhow::anyhow!("missing Muse-Glimmer vision tensor '{w_key}'"))?;
    if meta.shape.len() != 2 {
        bail!("expected 2D vision weight '{w_key}', got {:?}", meta.shape);
    }
    let rows = meta.shape[0];
    let raw_cols = meta.shape[1];
    let raw = src.read_tensor_vec(&w_key)?;
    let ws_key = format!("{hf_prefix}.weight_scale");
    let wsi_key = format!("{hf_prefix}.weight_scale_inv");

    if meta.dtype == SourceDtype::U8 && src.meta(&ws_key).is_some() {
        let k = raw_cols * 2;
        let scales = src.read_tensor_vec(&ws_key)?;
        let ws2_key = format!("{hf_prefix}.weight_scale_2");
        let eff_scale = if src.meta(&ws2_key).is_some() {
            read_scalar_max_f32(src, &ws2_key)?
        } else {
            1.0
        };
        let fp16 = dequant_nvfp4_to_fp16(&raw, &scales, rows, k, eff_scale)?;
        return Ok((fp16, rows, k));
    }

    if meta.dtype == SourceDtype::Fp8E4m3 && src.meta(&wsi_key).is_some() {
        let s_meta = src
            .meta(&wsi_key)
            .ok_or_else(|| anyhow::anyhow!("missing '{wsi_key}'"))?;
        let s_raw = src.read_tensor_vec(&wsi_key)?;
        if matches!(s_meta.dtype, SourceDtype::U8 | SourceDtype::Fp8E8m0) {
            let fp16 = dequant_mxfp8_to_fp16(&raw, &s_raw, rows, raw_cols)?;
            return Ok((fp16, rows, raw_cols));
        }
        let s_f32_bytes = bytes_to_f32(s_meta.dtype, &s_raw)?;
        let (sr, sc) = if s_meta.shape.len() == 2 {
            (s_meta.shape[0], s_meta.shape[1])
        } else {
            (1, 1)
        };
        let fp16 = dequant_fp8_block_to_fp16(&raw, &s_f32_bytes, rows, raw_cols, sr, sc)?;
        return Ok((fp16, rows, raw_cols));
    }

    let fp16 = bytes_to_fp16(meta.dtype, &raw)?;
    Ok((fp16, rows, raw_cols))
}

/// Folds `[out_c, T, C, P, P]` patch_embedding across `T` (identical static frames) -> `[out_c, C*P*P]`.
fn fold_static_patch_embedding(
    src: &SafetensorsSource,
    key: &str,
    patch_temporal: usize,
) -> Result<(Vec<u8>, usize, usize)> {
    let meta = src
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
    if meta.shape.len() != 2 {
        bail!("expected 2D patch_embedding '{key}', got {:?}", meta.shape);
    }
    let out_c = meta.shape[0];
    let in_dim = meta.shape[1];
    let raw = src.read_tensor_vec(key)?;
    if patch_temporal <= 1 {
        return Ok((bytes_to_fp16(meta.dtype, &raw)?, out_c, in_dim));
    }
    if !in_dim.is_multiple_of(patch_temporal) {
        bail!("patch_embedding in_dim={in_dim} not divisible by patch_temporal={patch_temporal}");
    }
    let frame_dim = in_dim / patch_temporal;
    let f32_bytes = bytes_to_f32(meta.dtype, &raw)?;
    let vals: Vec<f32> = f32_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut out = Vec::with_capacity(out_c * frame_dim * 2);
    for r in 0..out_c {
        let base = r * in_dim;
        for c in 0..frame_dim {
            let mut acc = 0.0f32;
            for t in 0..patch_temporal {
                acc += vals[base + t * frame_dim + c];
            }
            out.extend_from_slice(&f32_to_f16(acc).to_le_bytes());
        }
    }
    Ok((out, out_c, frame_dim))
}

/// Permutes `vision_adapter.fc1.weight` columns `[c * m2 + s]` -> `[s * hidden + c]`
/// so row-gathered pixel-shuffle tokens `[n_out, m2, hidden]` multiply with 0-ULP identity.
fn permute_adapter_fc1_cols_fp16(
    src_fp16: &[u8],
    out_h: usize,
    in_dim: usize,
    hidden: usize,
) -> Result<Vec<u8>> {
    if hidden == 0 || !in_dim.is_multiple_of(hidden) {
        bail!("vision_adapter.fc1 in_dim={in_dim} not divisible by hidden={hidden}");
    }
    let m2 = in_dim / hidden;
    let expected = out_h * in_dim * 2;
    if src_fp16.len() != expected {
        bail!(
            "vision_adapter.fc1 byte len {} != expected {expected}",
            src_fp16.len()
        );
    }
    let mut dst = vec![0u8; expected];
    for r in 0..out_h {
        let srow = &src_fp16[r * in_dim * 2..(r + 1) * in_dim * 2];
        let drow = &mut dst[r * in_dim * 2..(r + 1) * in_dim * 2];
        for c in 0..hidden {
            for s in 0..m2 {
                let si = (c * m2 + s) * 2;
                let di = (s * hidden + c) * 2;
                drow[di] = srow[si];
                drow[di + 1] = srow[si + 1];
            }
        }
    }
    Ok(dst)
}

/// Reads an FP16 bias vector from safetensors (BF16/F16/F32 -> FP16).
fn read_bias_fp16(src: &SafetensorsSource, key: &str) -> Result<Vec<u8>> {
    let meta = src
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
    let raw = src.read_tensor_vec(key)?;
    bytes_to_fp16(meta.dtype, &raw)
}

/// Emits replicated FP16 tensor bytes with a uniform scalar multiplier folded in.
fn emit_rep_fp16_scaled(
    writers: &mut [OnecwWriter],
    src: &SafetensorsSource,
    src_key: &str,
    canon: &str,
    scale: f32,
) -> Result<()> {
    let meta = src
        .meta(src_key)
        .ok_or_else(|| anyhow::anyhow!("missing '{src_key}'"))?;
    let raw = src.read_tensor_vec(src_key)?;
    let fp16 = bytes_to_fp16_scaled(meta.dtype, &raw, scale)?;
    let shape: Vec<i64> = meta.shape.iter().map(|&d| d as i64).collect();
    emit_rep_raw_all(writers, canon, &fp16, "fp16", "row_major", shape, 1.0)
}

/// Emits the full Muse-Glimmer vision tower replicated on every rank.
///
/// The vision tower is intentionally not TP-sharded: a TP2 shard would require
/// two all-reduces per ViT layer (100 per image) over PCIe-host-mapped LL comm,
/// which dominated the vision encode latency. Replicating the full tiny ViT
/// weights lets each rank encode independently with zero collectives.
pub(super) fn emit_replicated(
    src: &SafetensorsSource,
    plan: MuseGlimmerVisionPlan,
    writers: &mut [OnecwWriter],
) -> Result<()> {
    let p = plan.prefix;
    let h = plan.hidden_size;
    let inter = plan.intermediate_size;
    let (pe_fp16, pe_out, pe_in) = fold_static_patch_embedding(
        src,
        &join_pfx(p, "vision_tower.patch_embedder.patch_embedding.weight"),
        plan.patch_temporal,
    )?;
    emit_rep_raw_all(
        writers,
        "vision.patch_embedding.weight",
        &pe_fp16,
        "fp16",
        "row_major",
        vec![pe_out as i64, pe_in as i64],
        1.0,
    )?;
    emit_rep_fp16_all(
        writers,
        src,
        &join_pfx(
            p,
            "vision_tower.patch_embedder.position_embedding_table.weight",
        ),
        "vision.position_embedding_table.weight",
    )?;
    let residual_inv = 1.0 / MUSE_GLIMMER_VISION_RESIDUAL_SCALE;
    for rel in ["ln_pre.weight", "ln_pre.bias"] {
        emit_rep_fp16_scaled(
            writers,
            src,
            &join_pfx(p, &format!("vision_tower.{rel}")),
            &format!("vision.{rel}"),
            residual_inv,
        )?;
    }
    for rel in ["ln_post.weight", "ln_post.bias"] {
        emit_rep_fp16_all(
            writers,
            src,
            &join_pfx(p, &format!("vision_tower.{rel}")),
            &format!("vision.{rel}"),
        )?;
    }

    for l in 0..plan.num_layers {
        let lp = join_pfx(p, &format!("vision_tower.layers.{l}"));
        let cp = format!("vision.layers.{l}");
        for suffix in ["norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"] {
            emit_rep_fp16_all(
                writers,
                src,
                &format!("{lp}.{suffix}"),
                &format!("{cp}.{suffix}"),
            )?;
        }
        // Residual-writing biases are downscaled to match the scaled FP16 residual stream.
        for suffix in ["attn.proj.bias", "mlp.fc2.bias"] {
            emit_rep_fp16_scaled(
                writers,
                src,
                &format!("{lp}.{suffix}"),
                &format!("{cp}.{suffix}"),
                residual_inv,
            )?;
        }

        // Full (unsharded) QKV [3*h, h] + bias [3*h].
        let mut qkv_w_parts = Vec::with_capacity(3);
        let mut qkv_b_parts = Vec::with_capacity(3);
        for proj in ["q_proj", "k_proj", "v_proj"] {
            let (w, rows, cols) = read_vision_linear_fp16(src, &format!("{lp}.attn.{proj}"))?;
            if rows != h || cols != h {
                bail!("{lp}.attn.{proj} shape [{rows},{cols}] != [{h},{h}]");
            }
            qkv_w_parts.push(w);
            qkv_b_parts.push(read_bias_fp16(src, &format!("{lp}.attn.{proj}.bias"))?);
        }
        let w_refs: Vec<&[u8]> = qkv_w_parts.iter().map(Vec::as_slice).collect();
        let b_refs: Vec<&[u8]> = qkv_b_parts.iter().map(Vec::as_slice).collect();
        emit_rep_raw_all(
            writers,
            &format!("{cp}.attn.qkv.weight"),
            &concat_rows(&w_refs),
            "fp16",
            "row_major",
            vec![(3 * h) as i64, h as i64],
            1.0,
        )?;
        emit_rep_raw_all(
            writers,
            &format!("{cp}.attn.qkv.bias"),
            &concat_rows(&b_refs),
            "fp16",
            "row_major",
            vec![(3 * h) as i64],
            1.0,
        )?;

        let (proj_w, pr, pc) = read_vision_linear_fp16(src, &format!("{lp}.attn.proj"))?;
        if pr != h || pc != h {
            bail!("{lp}.attn.proj shape [{pr},{pc}] != [{h},{h}]");
        }
        emit_rep_raw_all(
            writers,
            &format!("{cp}.attn.proj.weight"),
            &proj_w,
            "fp16",
            "row_major",
            vec![h as i64, h as i64],
            1.0,
        )?;

        let (fc1_w, fr, fc) = read_vision_linear_fp16(src, &format!("{lp}.mlp.fc1"))?;
        if fr != inter || fc != h {
            bail!("{lp}.mlp.fc1 shape [{fr},{fc}] != [{inter},{h}]");
        }
        emit_rep_raw_all(
            writers,
            &format!("{cp}.mlp.fc1.weight"),
            &fc1_w,
            "fp16",
            "row_major",
            vec![inter as i64, h as i64],
            1.0,
        )?;
        emit_rep_fp16_all(
            writers,
            src,
            &format!("{lp}.mlp.fc1.bias"),
            &format!("{cp}.mlp.fc1.bias"),
        )?;

        let (fc2_w, r2, c2) = read_vision_linear_fp16(src, &format!("{lp}.mlp.fc2"))?;
        if r2 != h || c2 != inter {
            bail!("{lp}.mlp.fc2 shape [{r2},{c2}] != [{h},{inter}]");
        }
        emit_rep_raw_all(
            writers,
            &format!("{cp}.mlp.fc2.weight"),
            &fc2_w,
            "fp16",
            "row_major",
            vec![h as i64, inter as i64],
            1.0,
        )?;
    }

    // Adapter fc1 (column-permuted for pixel-shuffle), fc2, and LLM vision_projection.
    let (fc1_raw, fc1_out, fc1_in) =
        read_vision_linear_fp16(src, &join_pfx(p, "vision_adapter.fc1"))?;
    let expected_in = plan.hidden_size * plan.merge_size * plan.merge_size;
    if fc1_in != expected_in {
        bail!("vision_adapter.fc1 in_dim={fc1_in} != expected {expected_in}");
    }
    let fc1_perm = permute_adapter_fc1_cols_fp16(&fc1_raw, fc1_out, fc1_in, plan.hidden_size)?;
    emit_rep_raw_all(
        writers,
        "vision.adapter.fc1.weight",
        &fc1_perm,
        "fp16",
        "row_major",
        vec![fc1_out as i64, fc1_in as i64],
        1.0,
    )?;
    let (fc2_fp16, fc2_out, fc2_in) =
        read_vision_linear_fp16(src, &join_pfx(p, "vision_adapter.fc2"))?;
    emit_rep_raw_all(
        writers,
        "vision.adapter.fc2.weight",
        &fc2_fp16,
        "fp16",
        "row_major",
        vec![fc2_out as i64, fc2_in as i64],
        1.0,
    )?;
    let (vp_fp16, vp_out, vp_in) = read_vision_linear_fp16(src, &join_pfx(p, "vision_projection"))?;
    emit_rep_raw_all(
        writers,
        "vision.projection.weight",
        &vp_fp16,
        "fp16",
        "row_major",
        vec![vp_out as i64, vp_in as i64],
        1.0,
    )
}
