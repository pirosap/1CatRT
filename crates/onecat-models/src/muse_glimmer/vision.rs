// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Muse-Glimmer 1.5 Vision State, Bounded Sub-Batching & LRU Embed Cache.
//
// Features:
//   - Auto-enabled whenever `.1cw` arena contains `vision.patch_embedding.weight`
//   - Sub-batches arbitrarily many images in chunks of `<= MAX_VIT_SUBBATCH_MERGED_TOKENS` (4096)
//   - Scatters projected FP16 embeddings into raw `d_residual` BEFORE weightless `embed_norm`
//   - Zero GPU overhead on pure decode steps & CUDA graph capture/replay
// Strictly zero `unsafe`, zero `.unwrap()/.expect()`.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::vision as ops_vision;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_vision::{MuseGlimmerVisionTower, MuseGlimmerVisionWorkspace, RgbImage};
use onecat_weights::WeightArena;

use crate::VisionStepInput;
use crate::blocks::vision_bridge::{VisionCacheKey, VisionEmbedCache};

/// Max merged visual tokens per ViT GPU sub-batch.
const MAX_VIT_SUBBATCH_MERGED_TOKENS: usize = 4096;

/// VRAM safety reserve for lazy `MuseGlimmerVisionWorkspace` growth (384 MiB).
pub(super) const MUSE_GLIMMER_VISION_SCRATCH_RESERVE_BYTES: usize = 384 * 1024 * 1024;

/// Rank-local Muse-Glimmer Vision state owned by `MuseGlimmerRank`.
pub(super) struct MuseGlimmerVisionState {
    tower: Option<MuseGlimmerVisionTower>,
    ws: MuseGlimmerVisionWorkspace,
    cache: VisionEmbedCache,
    pending: Vec<VisionStepInput>,
    d_scatter_embeds: Option<DeviceBuffer>,
    cap_scatter_elems: usize,
    d_scatter_pos: Option<DeviceBuffer>,
    cap_scatter_pos: usize,
}

impl MuseGlimmerVisionState {
    pub(super) fn from_arena(arena: &WeightArena, stream: OnecatStream) -> Result<Self> {
        // Vision weights are packed full-replicated, so each rank encodes the tiny
        // ViT independently at TP=1 with zero per-layer TP all-reduces.
        let tower = MuseGlimmerVisionTower::from_arena(arena, 1, 0, stream)?;
        Ok(Self {
            tower,
            ws: MuseGlimmerVisionWorkspace::default(),
            cache: VisionEmbedCache::default(),
            pending: Vec::new(),
            d_scatter_embeds: None,
            cap_scatter_elems: 0,
            d_scatter_pos: None,
            cap_scatter_pos: 0,
        })
    }

    #[inline]
    pub(super) fn has_vision(&self) -> bool {
        self.tower.is_some()
    }

    /// Stages multimodal inputs for the upcoming prefill step (zero GPU work on pure decode).
    pub(super) fn stage_prefill(
        &mut self,
        is_pure_decode: bool,
        vision_inputs: &[VisionStepInput],
    ) -> Result<()> {
        self.pending.clear();
        if is_pure_decode || vision_inputs.is_empty() {
            return Ok(());
        }
        if self.tower.is_none() {
            bail!(
                "Muse-Glimmer received {} vision input(s) but this .1cw pack does not contain vision weights",
                vision_inputs.len()
            );
        }
        self.pending.extend(vision_inputs.iter().cloned());
        Ok(())
    }

    fn ensure_scatter_pos(&mut self, sess: &Session, count: usize) -> Result<&DeviceBuffer> {
        let n = count.max(1);
        if n > self.cap_scatter_pos || self.d_scatter_pos.is_none() {
            self.d_scatter_pos = Some(sess.alloc_buffer(n * 4)?);
            self.cap_scatter_pos = n;
        }
        self.d_scatter_pos
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmerVisionState d_scatter_pos missing"))
    }

    fn ensure_scatter_embeds(&mut self, sess: &Session, elems: usize) -> Result<&DeviceBuffer> {
        let n = elems.max(1);
        if n > self.cap_scatter_elems || self.d_scatter_embeds.is_none() {
            self.d_scatter_embeds = Some(sess.alloc_buffer(n * 2)?);
            self.cap_scatter_elems = n;
        }
        self.d_scatter_embeds
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("MuseGlimmerVisionState d_scatter_embeds missing"))
    }

    /// Runs Muse-Glimmer ViT (cache misses only) and scatters projected FP16 embeddings
    /// into raw `d_residual` (`[num_tokens, text_hidden]`) BEFORE weightless `embed_norm`.
    pub(super) fn encode_and_scatter_if_pending(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        d_residual: DeviceMutPtr,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.pending.is_empty() || num_tokens <= 0 {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.pending);
        let Some(ref tower) = self.tower else {
            bail!("Muse-Glimmer vision tower missing while scattering pending vision inputs");
        };
        let text_h = tower.text_hidden_size;
        let ps = tower.patch_size;
        let ms = tower.merge_size;

        struct PreparedItem<'a> {
            img: &'a RgbImage,
            key: VisionCacheKey,
            merged_tokens: usize,
            positions: Vec<i32>,
        }

        let mut items: Vec<PreparedItem<'_>> = Vec::with_capacity(pending.len());
        for vi in &pending {
            if !vi.video_frames.is_empty() {
                bail!("Muse-Glimmer vision currently supports static image inputs");
            }
            let (mh, mw) = match vi.grid_thw {
                Some([_, h, w]) if h > 0 && w > 0 => (h as usize, w as usize),
                _ => {
                    let mult = ps * ms;
                    if !vi.image.height.is_multiple_of(mult) || !vi.image.width.is_multiple_of(mult)
                    {
                        bail!(
                            "Muse-Glimmer vision image {}x{} missing grid_thw and not divisible by {mult}",
                            vi.image.height,
                            vi.image.width
                        );
                    }
                    (vi.image.height / mult, vi.image.width / mult)
                }
            };
            let merged_tokens = mh * mw;
            if vi.step_token_positions.len() != merged_tokens {
                bail!(
                    "Muse-Glimmer vision span mismatch: step_token_positions.len()={} != {merged_tokens} ({mh}x{mw})",
                    vi.step_token_positions.len()
                );
            }
            if !vi
                .step_token_positions
                .iter()
                .any(|&p| p >= 0 && p < num_tokens)
            {
                continue;
            }
            let key = VisionCacheKey {
                content_hash: vi.content_hash,
                grid_thw: [1, mh as i32, mw as i32],
            };
            items.push(PreparedItem {
                img: vi.image.as_ref(),
                key,
                merged_tokens,
                positions: vi.step_token_positions.clone(),
            });
        }
        if items.is_empty() {
            return Ok(());
        }

        // 1. Scatter LRU cache hits directly.
        let mut hit_embeds: Vec<u16> = Vec::new();
        let mut hit_pos: Vec<i32> = Vec::new();
        let mut miss_indices: Vec<usize> = Vec::new();
        for (idx, it) in items.iter().enumerate() {
            let expected = it.merged_tokens * text_h;
            if let Some(cached) = self.cache.get(it.key)
                && cached.len() == expected
            {
                hit_embeds.extend_from_slice(cached);
                hit_pos.extend_from_slice(&it.positions);
            } else {
                miss_indices.push(idx);
            }
        }
        if !hit_pos.is_empty() {
            let n_hit = hit_pos.len();
            let d_emb = self.ensure_scatter_embeds(sess, hit_embeds.len())?;
            d_emb.copy_from_host_slice(&hit_embeds, stream)?;
            let emb_ptr = DevicePtr::from_buf(d_emb);
            let d_pos = self.ensure_scatter_pos(sess, n_hit)?;
            d_pos.copy_from_host_slice(&hit_pos, stream)?;
            let pos_ptr = DevicePtr::from_buf(d_pos);
            ops_vision::scatter_embed_fp16(
                emb_ptr,
                pos_ptr,
                d_residual,
                n_hit as i32,
                num_tokens,
                text_h as i32,
                stream,
            )?;
        }

        // 2. Sub-batch cache misses.
        let mut cur = 0usize;
        while cur < miss_indices.len() {
            let sb_start = cur;
            let mut sb_tokens = 0usize;
            while cur < miss_indices.len() {
                let next_t = items[miss_indices[cur]].merged_tokens;
                if sb_tokens > 0 && sb_tokens + next_t > MAX_VIT_SUBBATCH_MERGED_TOKENS {
                    break;
                }
                sb_tokens += next_t;
                cur += 1;
            }
            let chunk = &miss_indices[sb_start..cur];
            let chunk_imgs: Vec<&RgbImage> = chunk.iter().map(|&i| items[i].img).collect();
            let mut chunk_pos: Vec<i32> = Vec::with_capacity(sb_tokens);
            for &i in chunk {
                chunk_pos.extend_from_slice(&items[i].positions);
            }
            let (out_ptr, produced) = {
                let Some(ref tower) = self.tower else {
                    bail!("Muse-Glimmer vision tower missing");
                };
                tower.encode_images(sess, comm, &chunk_imgs, &mut self.ws, stream)?
            };
            if produced != sb_tokens {
                bail!("MuseGlimmerVisionTower produced {produced} tokens != {sb_tokens} expected");
            }
            let d_pos = self.ensure_scatter_pos(sess, sb_tokens)?;
            d_pos.copy_from_host_slice(&chunk_pos, stream)?;
            let pos_ptr = DevicePtr::from_buf(d_pos);
            ops_vision::scatter_embed_fp16(
                out_ptr,
                pos_ptr,
                d_residual,
                sb_tokens as i32,
                num_tokens,
                text_h as i32,
                stream,
            )?;

            if self.cache.max_entries() > 0 {
                let mut host_fp16 = vec![0u16; sb_tokens * text_h];
                ops_mem::memcpy_d2h_slice_async(&mut host_fp16, out_ptr, stream)?;
                ops_mem::stream_sync(stream)?;
                let mut off = 0usize;
                for &i in chunk {
                    let it = &items[i];
                    let len = it.merged_tokens * text_h;
                    if len * 2 <= self.cache.max_bytes() {
                        self.cache.insert(
                            it.key,
                            it.merged_tokens,
                            text_h,
                            host_fp16[off..off + len].to_vec(),
                        );
                    }
                    off += len;
                }
            } else if cur < miss_indices.len() {
                ops_mem::stream_sync(stream)?;
            }
        }
        Ok(())
    }
}
