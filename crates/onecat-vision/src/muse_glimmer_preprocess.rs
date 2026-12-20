// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Pure-Rust Muse-Glimmer 1.5 Vision Host Preprocessing.
//
// Grid planning, FP16 conversion helpers, bilinear position-embedding interpolation,
// window permutation, 2D RoPE tables, and pixel-shuffle gather index construction.
// Strictly zero `unsafe`, zero `.unwrap()/.expect()`.

use anyhow::{Result, bail};

use crate::preprocess::RgbImage;

pub const MUSE_GLIMMER_PATCH_SIZE: usize = 14;
pub const MUSE_GLIMMER_MERGE_SIZE: usize = 2;
pub const MUSE_GLIMMER_MAX_IMAGE_TOKENS: usize = 4096;
pub const MUSE_GLIMMER_NUM_HEADS: usize = 16;
pub const MUSE_GLIMMER_ROPE_THETA: f64 = 10_000.0;
pub const MUSE_GLIMMER_NORM_EPS: f32 = 1e-5;
pub const MUSE_GLIMMER_SPARSE_FACTOR: usize = 4;
pub const MUSE_GLIMMER_IMAGE_START_TOKEN_ID: i32 = 200_080;
pub const MUSE_GLIMMER_IMAGE_END_TOKEN_ID: i32 = 200_081;
pub const MUSE_GLIMMER_IMAGE_TOKEN_ID: i32 = 200_092;

/// Planned Muse-Glimmer resized image grid (all dimensions divisible by `patch_size * merge_size`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseGlimmerGrid {
    pub height: usize,
    pub width: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    pub merged_h: usize,
    pub merged_w: usize,
}

impl MuseGlimmerGrid {
    #[inline]
    pub const fn num_merged_tokens(self) -> usize {
        self.merged_h * self.merged_w
    }
}

/// Replicates `transformers` `smart_resize` / `llama.cpp` `muse_glimmer_grid_size`.
pub fn plan_muse_glimmer_grid(
    img_h: usize,
    img_w: usize,
    patch_size: usize,
    merge_size: usize,
    max_tokens: usize,
) -> Result<MuseGlimmerGrid> {
    if img_h == 0 || img_w == 0 || patch_size == 0 || merge_size == 0 || max_tokens == 0 {
        bail!("invalid Muse-Glimmer grid params: {img_h}x{img_w} ps={patch_size} ms={merge_size}");
    }
    let patch_hw = patch_size * merge_size;
    let mut i_nph = img_h as f64 / patch_hw as f64;
    let mut i_npw = img_w as f64 / patch_hw as f64;
    let ratio = if i_nph > 0.0 { i_npw / i_nph } else { 1.0 };
    if i_nph * i_npw > max_tokens as f64 {
        i_nph = (max_tokens as f64 / ratio).sqrt();
        i_npw = i_nph * ratio;
    }
    let hs = [i_nph.floor() as isize, i_nph.ceil() as isize];
    let ws = [i_npw.floor() as isize, i_npw.ceil() as isize];
    let target_ar = img_h as f64 / img_w as f64;
    let mut best_nph: isize = -1;
    let mut best_npw: isize = -1;
    let mut best_d = 0.0f64;
    for &nph in &hs {
        for &npw in &ws {
            if nph < 1 || npw < 1 || (nph as usize).saturating_mul(npw as usize) > max_tokens {
                continue;
            }
            let d = (nph as f64 / npw as f64 - target_ar).abs();
            let n_tok = nph * npw;
            let best_tok = best_nph * best_npw;
            if best_nph < 0 || d < best_d || ((d - best_d).abs() == 0.0 && n_tok > best_tok) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    }
    let (mh, mw) = if best_nph < 0 {
        (
            (i_nph.round() as usize).max(1),
            (i_npw.round() as usize).max(1),
        )
    } else {
        (best_nph as usize, best_npw as usize)
    };
    Ok(MuseGlimmerGrid {
        height: mh * patch_hw,
        width: mw * patch_hw,
        grid_h: mh * merge_size,
        grid_w: mw * merge_size,
        merged_h: mh,
        merged_w: mw,
    })
}

#[inline]
pub(crate) fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let v = (frac as f32) * (2.0f32).powi(-24);
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        let f_bits = sign | 0x7f80_0000 | (frac << 13);
        return f32::from_bits(f_bits);
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

#[inline]
pub(crate) fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 112;
    if new_exp >= 31 {
        return sign | 0x7bff;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (1 - new_exp);
        return sign | (((m + 0x0000_1000) >> 13) as u16);
    }
    let rounded = frac + 0x0000_1000;
    if rounded >= 0x0080_0000 {
        let e = (new_exp + 1).min(30) as u16;
        return sign | (e << 10);
    }
    sign | ((new_exp as u16) << 10) | ((rounded >> 13) as u16)
}

#[inline]
fn axis_taps(src: f32, side: usize) -> (usize, usize, f32, f32) {
    let floor = src.floor();
    let frac = src - floor;
    let raw0 = floor as isize;
    let raw1 = raw0 + 1;
    let side_i = side as isize;
    let mut w0 = 1.0 - frac;
    let mut w1 = frac;
    if raw0 < 0 || raw0 >= side_i {
        w0 = 0.0;
    }
    if raw1 < 0 || raw1 >= side_i {
        w1 = 0.0;
    }
    let t0 = raw0.clamp(0, side_i - 1) as usize;
    let t1 = raw1.clamp(0, side_i - 1) as usize;
    (t0, t1, w0, w1)
}

/// Bilinear interpolation of the learned square position-embedding table for one patch.
///
/// Matches HF `get_vision_interpolation_indices_and_weights(..., align_corners=False,
/// padding="zeros")`: out-of-range taps are clamped to the border index but their weight
/// is zeroed (they are not border-extended), and no renormalisation is applied.
#[allow(clippy::too_many_arguments)]
pub(crate) fn interp_pos_emb_fp16(
    pos_emb_host: &[f32],
    pos_grid_side: usize,
    hidden_size: usize,
    grid_h: usize,
    grid_w: usize,
    orig_idx: usize,
    dst: &mut [u16],
) {
    let side = pos_grid_side;
    let h = hidden_size;
    // Matches HF `get_vision_interpolation_indices_and_weights(grid_thw[:, [0, 2, 1]])`:
    // `iy = orig % grid_h` maps to the table column axis (`w`), `ix = orig / grid_h` maps
    // to the table row axis (`h`).
    let iy = orig_idx % grid_h;
    let ix = orig_idx / grid_h;
    let fy = (iy as f32 + 0.5) * (side as f32 / grid_h as f32) - 0.5;
    let fx = (ix as f32 + 0.5) * (side as f32 / grid_w as f32) - 0.5;
    let (y0, y1, wy0, wy1) = axis_taps(fy, side);
    let (x0, x1, wx0, wx1) = axis_taps(fx, side);
    let w00 = wx0 * wy0;
    let w01 = wx0 * wy1;
    let w10 = wx1 * wy0;
    let w11 = wx1 * wy1;
    let r00 = &pos_emb_host[(x0 * side + y0) * h..(x0 * side + y0 + 1) * h];
    let r01 = &pos_emb_host[(x0 * side + y1) * h..(x0 * side + y1 + 1) * h];
    let r10 = &pos_emb_host[(x1 * side + y0) * h..(x1 * side + y0 + 1) * h];
    let r11 = &pos_emb_host[(x1 * side + y1) * h..(x1 * side + y1 + 1) * h];
    for c in 0..h {
        let v = r00[c] * w00 + r01[c] * w01 + r10[c] * w10 + r11[c] * w11;
        dst[c] = f32_to_f16(v);
    }
}

/// Shape-dependent host preprocessing shared across images/requests of the same grid.
struct MuseGlimmerShapeTemplate {
    gh: usize,
    gw: usize,
    sp_perm: Vec<usize>,
    win_lens: Vec<usize>,
    pos_emb_fp16: Vec<u16>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    gather_ids: Vec<i32>,
}

/// Small LRU cache of grid-shape host preprocessing tables.
#[derive(Default)]
pub(crate) struct MuseGlimmerShapeCache {
    entries: Vec<MuseGlimmerShapeTemplate>,
}

impl MuseGlimmerShapeCache {
    const MAX_ENTRIES: usize = 4;

    fn find(&self, gh: usize, gw: usize) -> Option<usize> {
        self.entries.iter().position(|t| t.gh == gh && t.gw == gw)
    }

    fn insert(&mut self, tpl: MuseGlimmerShapeTemplate) {
        if self.entries.len() >= Self::MAX_ENTRIES {
            self.entries.remove(0);
        }
        self.entries.push(tpl);
    }
}

#[allow(clippy::too_many_arguments)]
fn build_shape_template(
    gh: usize,
    gw: usize,
    merge_size: usize,
    hidden_size: usize,
    win: usize,
    inv_freqs: &[f64],
    pos_emb_host: &[f32],
    pos_grid_side: usize,
) -> MuseGlimmerShapeTemplate {
    let ms = merge_size;
    let h = hidden_size;
    let inv_freq_len = inv_freqs.len();
    let n_tok = gh * gw;
    let nwin_h = gh.div_ceil(win);
    let nwin_w = gw.div_ceil(win);
    let mut sp_perm = Vec::with_capacity(n_tok);
    let mut win_lens = Vec::new();
    for wy in 0..nwin_h {
        for wx in 0..nwin_w {
            let mut cnt = 0usize;
            for hh in 0..win {
                for ww in 0..win {
                    let gy = wy * win + hh;
                    let gx = wx * win + ww;
                    if gy < gh && gx < gw {
                        sp_perm.push(gy * gw + gx);
                        cnt += 1;
                    }
                }
            }
            if cnt > 0 {
                win_lens.push(cnt);
            }
        }
    }
    let mut inv_perm = vec![0usize; n_tok];
    for (i, &orig) in sp_perm.iter().enumerate() {
        inv_perm[orig] = i;
    }
    let mut pos_emb_fp16 = vec![0u16; n_tok * h];
    let mut rope_cos = Vec::with_capacity(n_tok * inv_freq_len * 2);
    let mut rope_sin = Vec::with_capacity(n_tok * inv_freq_len * 2);
    for (i, &orig) in sp_perm.iter().enumerate() {
        let gy = orig / gw;
        let gx = orig % gw;
        let p_off = i * h;
        interp_pos_emb_fp16(
            pos_emb_host,
            pos_grid_side,
            h,
            gh,
            gw,
            orig,
            &mut pos_emb_fp16[p_off..p_off + h],
        );
        let pw = (gx + 1) as f64;
        let ph = (gy + 1) as f64;
        for &inv_f in inv_freqs {
            let a = pw * inv_f;
            rope_cos.push(a.cos() as f32);
            rope_sin.push(a.sin() as f32);
        }
        for &inv_f in inv_freqs {
            let a = ph * inv_f;
            rope_cos.push(a.cos() as f32);
            rope_sin.push(a.sin() as f32);
        }
    }
    let mut gather_ids = Vec::with_capacity(n_tok);
    for oy in 0..(gh / ms) {
        for ox in 0..(gw / ms) {
            for ry in 0..ms {
                for rx in 0..ms {
                    let orig = (oy * ms + ry) * gw + (ox * ms + rx);
                    gather_ids.push(inv_perm[orig] as i32);
                }
            }
        }
    }
    MuseGlimmerShapeTemplate {
        gh,
        gw,
        sp_perm,
        win_lens,
        pos_emb_fp16,
        rope_cos,
        rope_sin,
        gather_ids,
    }
}

/// Host-prepared patch/attention buffers for one ViT sub-batch.
pub(crate) struct MuseGlimmerHostPrep {
    pub(crate) total_patches: usize,
    pub(crate) total_merged: usize,
    pub(crate) num_windows: usize,
    pub(crate) raw_rgb: Vec<u8>,
    pub(crate) pos_emb_fp16: Vec<u16>,
    pub(crate) rope_cos: Vec<f32>,
    pub(crate) rope_sin: Vec<f32>,
    pub(crate) cu_win: Vec<i32>,
    pub(crate) cu_full: Vec<i32>,
    pub(crate) gather_ids: Vec<i32>,
}

/// Builds all host-side patch, position, RoPE, window, and pixel-shuffle buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_host_inputs(
    images: &[&RgbImage],
    patch_size: usize,
    merge_size: usize,
    hidden_size: usize,
    pos_grid_side: usize,
    pos_emb_host: &[f32],
    rope_theta: f64,
    cache: &mut MuseGlimmerShapeCache,
) -> Result<MuseGlimmerHostPrep> {
    if images.is_empty() {
        bail!("MuseGlimmerVisionTower::encode_images called with empty image slice");
    }
    let ps = patch_size;
    let ms = merge_size;
    let mult = ps * ms;
    let h = hidden_size;
    let head_dim = h / MUSE_GLIMMER_NUM_HEADS;
    let half_hd = head_dim / 2;
    let q_dim = half_hd / 2;
    let win = pos_grid_side;
    let patch_bytes = ps * ps * 3;

    let inv_freqs: Vec<f64> = (0..q_dim)
        .map(|j| 1.0 / rope_theta.powf((2 * j) as f64 / half_hd as f64))
        .collect();

    let mut total_patches = 0usize;
    let mut total_merged = 0usize;
    for img in images {
        if !img.height.is_multiple_of(mult) || !img.width.is_multiple_of(mult) {
            bail!(
                "Muse-Glimmer image {}x{} not divisible by {mult}",
                img.height,
                img.width
            );
        }
        let gh = img.height / ps;
        let gw = img.width / ps;
        total_patches += gh * gw;
        total_merged += (gh / ms) * (gw / ms);
    }

    let mut raw_rgb = Vec::with_capacity(total_patches * patch_bytes);
    let mut pos_emb_fp16 = Vec::with_capacity(total_patches * h);
    let mut rope_cos = Vec::with_capacity(total_patches * half_hd);
    let mut rope_sin = Vec::with_capacity(total_patches * half_hd);
    let mut cu_win: Vec<i32> = vec![0];
    let mut cu_full: Vec<i32> = vec![0];
    let mut gather_ids: Vec<i32> = Vec::with_capacity(total_patches);

    let mut patch_base = 0usize;
    for img in images {
        let gh = img.height / ps;
        let gw = img.width / ps;
        let n_tok = gh * gw;
        let tpl_idx = if let Some(idx) = cache.find(gh, gw) {
            idx
        } else {
            cache.insert(build_shape_template(
                gh,
                gw,
                ms,
                h,
                win,
                &inv_freqs,
                pos_emb_host,
                pos_grid_side,
            ));
            cache
                .find(gh, gw)
                .ok_or_else(|| anyhow::anyhow!("shape template cache insert failed"))?
        };
        let tpl = &cache.entries[tpl_idx];
        for &orig in &tpl.sp_perm {
            let gy = orig / gw;
            let gx = orig % gw;
            for py in 0..ps {
                let row_start = ((gy * ps + py) * img.width + gx * ps) * 3;
                raw_rgb.extend_from_slice(&img.data[row_start..row_start + ps * 3]);
            }
        }
        pos_emb_fp16.extend_from_slice(&tpl.pos_emb_fp16);
        rope_cos.extend_from_slice(&tpl.rope_cos);
        rope_sin.extend_from_slice(&tpl.rope_sin);
        for &len in &tpl.win_lens {
            let last = *cu_win.last().unwrap_or(&0);
            cu_win.push(last + len as i32);
        }
        let last_full = *cu_full.last().unwrap_or(&0);
        cu_full.push(last_full + n_tok as i32);
        let base_i32 = patch_base as i32;
        gather_ids.extend(tpl.gather_ids.iter().map(|&v| v + base_i32));
        patch_base += n_tok;
    }

    let num_windows = cu_win.len().saturating_sub(1);
    Ok(MuseGlimmerHostPrep {
        total_patches,
        total_merged,
        num_windows,
        raw_rgb,
        pos_emb_fp16,
        rope_cos,
        rope_sin,
        cu_win,
        cu_full,
        gather_ids,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(h: usize, w: usize, max_tokens: usize) -> MuseGlimmerGrid {
        plan_muse_glimmer_grid(
            h,
            w,
            MUSE_GLIMMER_PATCH_SIZE,
            MUSE_GLIMMER_MERGE_SIZE,
            max_tokens,
        )
        .unwrap()
    }

    #[test]
    fn grid_plan_matches_reference_shapes() {
        let g = plan(224, 224, 4096);
        assert_eq!(
            (
                g.height, g.width, g.grid_h, g.grid_w, g.merged_h, g.merged_w
            ),
            (224, 224, 16, 16, 8, 8)
        );
        assert_eq!(g.num_merged_tokens(), 64);

        let g = plan(448, 224, 4096);
        assert_eq!(
            (
                g.height, g.width, g.grid_h, g.grid_w, g.merged_h, g.merged_w
            ),
            (448, 224, 32, 16, 16, 8)
        );
        assert_eq!(g.num_merged_tokens(), 128);

        let g = plan(512, 256, 4096);
        assert_eq!(
            (g.height, g.width, g.merged_h, g.merged_w),
            (504, 252, 18, 9)
        );

        let g = plan(2048, 2048, 4096);
        assert_eq!(
            (g.height, g.width, g.merged_h, g.merged_w),
            (1792, 1792, 64, 64)
        );
        assert_eq!(g.num_merged_tokens(), 4096);

        let g = plan(4096, 1024, 4096);
        assert_eq!(
            (g.height, g.width, g.merged_h, g.merged_w),
            (3584, 896, 128, 32)
        );
        assert_eq!(g.num_merged_tokens(), 4096);
    }

    #[test]
    fn grid_plan_rejects_invalid_params() {
        assert!(plan_muse_glimmer_grid(0, 224, 14, 2, 4096).is_err());
        assert!(plan_muse_glimmer_grid(224, 0, 14, 2, 4096).is_err());
        assert!(plan_muse_glimmer_grid(224, 224, 0, 2, 4096).is_err());
        assert!(plan_muse_glimmer_grid(224, 224, 14, 0, 4096).is_err());
        assert!(plan_muse_glimmer_grid(224, 224, 14, 2, 0).is_err());
    }

    fn gradient_image(w: usize, h: usize) -> RgbImage {
        let mut data = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 3;
                data[o] = x as u8;
                data[o + 1] = y as u8;
                data[o + 2] = (x + y) as u8;
            }
        }
        RgbImage::new(w, h, data).unwrap()
    }

    fn table_pos_emb(side: usize, hidden: usize) -> Vec<f32> {
        let mut t = vec![0.0f32; side * side * hidden];
        for r in 0..side {
            for c in 0..side {
                let v = (r * side + c) as f32;
                let off = (r * side + c) * hidden;
                for d in 0..hidden {
                    t[off + d] = v;
                }
            }
        }
        t
    }

    #[test]
    fn host_prep_window_perm_rope_and_gather_order() {
        let img = gradient_image(16, 8);
        let (ps, ms, hidden) = (2usize, 2usize, 64usize);
        let side = 4usize;
        let pos = table_pos_emb(side, hidden);
        let prep = prepare_host_inputs(
            &[&img],
            ps,
            ms,
            hidden,
            side,
            &pos,
            MUSE_GLIMMER_ROPE_THETA,
            &mut MuseGlimmerShapeCache::default(),
        )
        .unwrap();
        assert_eq!(prep.total_patches, 32);
        assert_eq!(prep.total_merged, 8);
        assert_eq!(prep.num_windows, 2);
        assert_eq!(prep.cu_win, vec![0, 16, 32]);
        assert_eq!(prep.cu_full, vec![0, 32]);
        // sp_perm order: window (0,0) rows 0..4 cols 0..4, then window (0,1)
        // rows 0..4 cols 4..8. Verify packed RGB follows that order.
        let sp_perm = [
            0usize, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27, 4, 5, 6, 7, 12, 13, 14,
            15, 20, 21, 22, 23, 28, 29, 30, 31,
        ];
        for (i, &orig) in sp_perm.iter().enumerate() {
            let gy = orig / 8;
            let gx = orig % 8;
            let o = i * ps * ps * 3;
            let (r, g, b) = (prep.raw_rgb[o], prep.raw_rgb[o + 1], prep.raw_rgb[o + 2]);
            assert_eq!(
                (r as usize, g as usize, b as usize),
                (gx * ps, gy * ps, gx * ps + gy * ps)
            );
        }
        // Pixel-shuffle gather un-permutes back to row-major merged order.
        assert_eq!(prep.gather_ids[..4], [0, 1, 4, 5]);
        assert_eq!(prep.gather_ids[4..8], [2, 3, 6, 7]);
        assert_eq!(prep.gather_ids.len(), prep.total_patches);
        // First RoPE token corresponds to orig=0 -> W=1,H=1 (one freq pair each).
        assert_eq!(prep.rope_cos.len(), prep.total_patches * 2);
        assert!((prep.rope_cos[0] - 1.0f32.cos()).abs() < 1e-6);
        assert!((prep.rope_cos[1] - 1.0f32.cos()).abs() < 1e-6);
        assert!((prep.rope_sin[0] - 1.0f32.sin()).abs() < 1e-6);
        assert!((prep.rope_sin[1] - 1.0f32.sin()).abs() < 1e-6);
    }

    #[test]
    fn host_prep_square_pos_identity_and_multi_image_boundaries() {
        let img_a = gradient_image(8, 8);
        let img_b = gradient_image(8, 4);
        let (ps, ms, hidden) = (2usize, 2usize, 64usize);
        let side = 4usize;
        let pos = table_pos_emb(side, hidden);
        let prep = prepare_host_inputs(
            &[&img_a, &img_b],
            ps,
            ms,
            hidden,
            side,
            &pos,
            MUSE_GLIMMER_ROPE_THETA,
            &mut MuseGlimmerShapeCache::default(),
        )
        .unwrap();
        assert_eq!(prep.total_patches, 16 + 8);
        assert_eq!(prep.total_merged, 4 + 2);
        assert_eq!(prep.cu_full, vec![0, 16, 24]);
        assert_eq!(prep.gather_ids.len(), 24);
        // For a 4x4 patch grid with a 4x4 position table, the square
        // interpolation is the identity: patch (gy,gx) -> cell(gy,gx).
        for p in [0usize, 1, 5, 11, 15] {
            let got = f16_to_f32(prep.pos_emb_fp16[p * hidden]);
            assert!((got - p as f32).abs() < 1e-3, "p={p} got={got}");
        }
        // Second image starts at patch_base = 16.
        assert!(prep.gather_ids[16..].iter().all(|&i| (16..24).contains(&i)));
    }

    #[test]
    fn host_prep_rejects_indivisible_image() {
        let img = gradient_image(6, 6);
        let pos = table_pos_emb(4, 64);
        assert!(
            prepare_host_inputs(
                &[&img],
                2,
                2,
                64,
                4,
                &pos,
                MUSE_GLIMMER_ROPE_THETA,
                &mut MuseGlimmerShapeCache::default(),
            )
            .is_err()
        );
    }

    #[test]
    fn pos_emb_zero_padding_matches_grid_sample_for_upscaled_grids() {
        let (hidden, side) = (16usize, 2usize);
        let mut pos = vec![0.0f32; side * side * hidden];
        for cell in 0..side * side {
            let v = (cell + 1) as f32;
            for d in 0..hidden {
                pos[cell * hidden + d] = v;
            }
        }
        // Grid 4x2 patches with a 2x2 source table. Along the 4-row grid axis the source
        // coordinate at index 0 is -0.25: tap -1 is dropped by zero-padding, leaving
        // weight 0.75 on the border tap (no renormalisation). Along the 2-column grid
        // axis index 0 maps to source coordinate 0.0 (weight 1.0).
        // Cell values are 1, 2, 3, 4 (row-major 2x2).
        let mut dst = vec![0u16; hidden];
        interp_pos_emb_fp16(&pos, side, hidden, 4, 2, 0, &mut dst);
        let expected = 0.75 * 1.0;
        assert!((f16_to_f32(dst[0]) - expected).abs() < 1e-3);
        // orig=1 -> iy=1: src_y=0.25 -> col0 weight 0.75, col1 weight 0.25.
        let mut dst = vec![0u16; hidden];
        interp_pos_emb_fp16(&pos, side, hidden, 4, 2, 1, &mut dst);
        let expected = 0.75 * 1.0 + 0.25 * 2.0;
        assert!((f16_to_f32(dst[0]) - expected).abs() < 1e-3);
        // orig=2 -> iy=2: src_y=0.75 -> col0 weight 0.25, col1 weight 0.75.
        let mut dst = vec![0u16; hidden];
        interp_pos_emb_fp16(&pos, side, hidden, 4, 2, 2, &mut dst);
        let expected = 0.25 * 1.0 + 0.75 * 2.0;
        assert!((f16_to_f32(dst[0]) - expected).abs() < 1e-3);
        // orig=4 -> ix=1: row1 weight 1.0; grid row0 border weight 0.75 -> 0.75 * 3.
        let mut dst = vec![0u16; hidden];
        interp_pos_emb_fp16(&pos, side, hidden, 4, 2, 4, &mut dst);
        let expected = 0.75 * 3.0;
        assert!((f16_to_f32(dst[0]) - expected).abs() < 1e-3);
    }
}
