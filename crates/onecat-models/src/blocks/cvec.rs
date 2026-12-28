// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — GPU-Resident Per-Layer Control Vector Storage (`--cvec-mode project`).
//
// Stores all active layer direction vectors contiguously in one FP32 `DeviceBuffer`
// (`active_layers * hidden_size * 4` bytes, ~1.36 MiB for Muse-Glimmer 1.5 51x6656)
// and exposes zero-cost per-layer `DevicePtr` lookup compatible with CUDA Graph capture.
// Strictly zero `unsafe`, zero `.unwrap()/.expect()`.

use anyhow::{Result, bail, ensure};
use onecat_ops::{DeviceBuffer, DevicePtr, OnecatStream, Session};
use onecat_weights::{ControlVectorHost, ControlVectorMode};

/// Device-resident control vectors for one TP rank (full hidden vector replicated on each rank).
pub struct GpuControlVector {
    _d_dirs: DeviceBuffer,
    layer_ptrs: Vec<Option<DevicePtr>>,
    mode: ControlVectorMode,
    scale: f32,
    hidden_size: i32,
    layer_start: usize,
    layer_end: usize,
    active_layers: usize,
}

impl GpuControlVector {
    /// Validates `host` against `(num_layers, hidden_size)` and uploads all active layers
    /// to a single contiguous FP32 GPU buffer on `stream`.
    pub fn upload(
        sess: &Session,
        host: &ControlVectorHost,
        num_layers: usize,
        hidden_size: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        ensure!(
            host.hidden_size == hidden_size,
            "control vector hidden_size ({}) does not match model hidden_size ({hidden_size})",
            host.hidden_size
        );
        ensure!(
            num_layers > 0 && hidden_size > 0,
            "invalid model geometry (num_layers={num_layers}, hidden_size={hidden_size})"
        );
        let hidden_i32 = i32::try_from(hidden_size)
            .map_err(|_| anyhow::anyhow!("hidden_size {hidden_size} exceeds i32"))?;

        let active_entries: Vec<(usize, &[f32])> = host
            .directions
            .iter()
            .filter(|&(&layer, _)| layer < num_layers)
            .map(|(&layer, vec)| (layer, vec.as_slice()))
            .collect();
        if active_entries.is_empty() {
            bail!(
                "control vector '{}' has no active layers within model layer range 0..{num_layers} (requested {}..={})",
                host.path.display(),
                host.layer_start,
                host.layer_end
            );
        }

        let active_layers = active_entries.len();
        let total_elems = active_layers
            .checked_mul(hidden_size)
            .ok_or_else(|| anyhow::anyhow!("control vector element count overflow"))?;
        let mut flat = Vec::with_capacity(total_elems);
        for &(_, vec) in &active_entries {
            ensure!(vec.len() == hidden_size, "control vector length mismatch");
            flat.extend_from_slice(vec);
        }

        let d_dirs = sess.alloc_buffer(total_elems * std::mem::size_of::<f32>())?;
        d_dirs.copy_from_host_slice(&flat, stream)?;

        let row_bytes = hidden_size * std::mem::size_of::<f32>();
        let mut layer_ptrs = vec![None; num_layers];
        let mut min_applied = usize::MAX;
        let mut max_applied = 0usize;
        for (slot, &(layer_idx, _)) in active_entries.iter().enumerate() {
            layer_ptrs[layer_idx] = Some(DevicePtr::from_buf_offset(&d_dirs, slot * row_bytes));
            min_applied = min_applied.min(layer_idx);
            max_applied = max_applied.max(layer_idx);
        }

        Ok(Self {
            _d_dirs: d_dirs,
            layer_ptrs,
            mode: host.mode,
            scale: host.scale,
            hidden_size: hidden_i32,
            layer_start: min_applied,
            layer_end: max_applied,
            active_layers,
        })
    }

    /// Returns the FP32 device pointer `[hidden_size]` for 0-based decoder layer `layer_idx`,
    /// or `None` if no control vector applies to that layer.
    #[inline]
    pub fn dir_for_layer(&self, layer_idx: usize) -> Option<DevicePtr> {
        self.layer_ptrs.get(layer_idx).copied().flatten()
    }

    #[inline]
    pub fn mode(&self) -> ControlVectorMode {
        self.mode
    }

    #[inline]
    pub fn scale(&self) -> f32 {
        self.scale
    }

    #[inline]
    pub fn hidden_size(&self) -> i32 {
        self.hidden_size
    }

    #[inline]
    pub fn active_layers(&self) -> usize {
        self.active_layers
    }

    #[inline]
    pub fn active_layer_range(&self) -> (usize, usize) {
        (self.layer_start, self.layer_end)
    }
}
