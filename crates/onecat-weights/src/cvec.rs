// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — GGUF Control Vector Loader (`--cvec-mode project`).
//
// Parses llama.cpp-compatible `controlvector` GGUF files (`direction.<layer>`,
// F32/F16/BF16 1D tensors of length `hidden_size`) into validated host buffers
// for runtime per-layer orthogonal projection removal: `h -= s * (h . v) * v`.
// Strictly zero `unsafe`, zero production `.unwrap()/.expect()`.

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};

use crate::gguf::{GgufSource, GgufValue, bf16_to_f32, f16_to_f32};
use crate::source::{SourceDtype, WeightSource};

/// Runtime control vector application mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ControlVectorMode {
    /// Orthogonal projection removal: `h -= scale * (h . v) * v` (`--cvec-mode project`).
    #[default]
    Project,
}

impl ControlVectorMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Project => "project",
        }
    }

    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "project" | "proj" => Ok(Self::Project),
            other => bail!("unsupported --cvec-mode '{other}' (supported: project)"),
        }
    }
}

/// CLI / startup specification for a runtime control vector GGUF file.
#[derive(Debug, Clone, PartialEq)]
pub struct ControlVectorSpec {
    pub path: PathBuf,
    pub mode: ControlVectorMode,
    pub scale: f32,
    pub layer_start: Option<usize>,
    pub layer_end: Option<usize>,
}

/// Validated, CPU-resident per-layer F32 control vectors ready for H2D upload to all TP ranks.
#[derive(Debug, Clone)]
pub struct ControlVectorHost {
    pub path: PathBuf,
    pub mode: ControlVectorMode,
    pub scale: f32,
    pub hidden_size: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub model_hint: Option<String>,
    /// Per-layer unit/direction F32 vectors keyed by 0-based decoder layer index `il`
    /// matching GGUF tensor name `direction.<il>` (e.g. `direction.1`..`direction.51`).
    pub directions: BTreeMap<usize, Vec<f32>>,
}

impl ControlVectorHost {
    /// Parses and validates a llama.cpp `controlvector` GGUF file according to `spec`.
    pub fn load_gguf(spec: &ControlVectorSpec) -> Result<Self> {
        ensure!(
            spec.scale.is_finite(),
            "control vector scale must be finite (got {})",
            spec.scale
        );
        if let (Some(s), Some(e)) = (spec.layer_start, spec.layer_end) {
            ensure!(
                s <= e,
                "control vector layer range start ({s}) must be <= end ({e})"
            );
        }

        let src = GgufSource::open(&spec.path).with_context(|| {
            format!(
                "failed to open control vector GGUF '{}'",
                spec.path.display()
            )
        })?;
        let meta = src.metadata();
        if let Some(arch) = meta.arch()
            && !arch.eq_ignore_ascii_case("controlvector")
        {
            bail!(
                "GGUF '{}' has general.architecture='{arch}', expected 'controlvector'",
                spec.path.display()
            );
        }
        let model_hint = meta
            .get("controlvector.model_hint")
            .and_then(GgufValue::as_str)
            .map(str::to_owned);

        let mut all_dirs: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
        let mut hidden_size: Option<usize> = None;

        for name in src.tensor_names() {
            let Some(layer_str) = name.strip_prefix("direction.") else {
                continue;
            };
            let layer_idx: usize = layer_str.parse().with_context(|| {
                format!(
                    "invalid control vector tensor name '{name}' in '{}'",
                    spec.path.display()
                )
            })?;
            let tmeta = src
                .meta(&name)
                .ok_or_else(|| anyhow::anyhow!("missing tensor metadata for '{name}'"))?;
            ensure!(
                tmeta.shape.len() == 1 && tmeta.shape[0] > 0,
                "control vector tensor '{name}' must be 1D non-empty (got shape {:?})",
                tmeta.shape
            );
            let dim = tmeta.shape[0];
            if let Some(expected) = hidden_size {
                ensure!(
                    dim == expected,
                    "control vector tensor '{name}' dim {dim} != previous dim {expected}"
                );
            } else {
                hidden_size = Some(dim);
            }

            let raw = src.read_tensor_vec(&name)?;
            let vec_f32 = decode_direction_f32(tmeta.dtype, &raw, dim, &name)?;
            for (j, &v) in vec_f32.iter().enumerate() {
                ensure!(
                    v.is_finite(),
                    "control vector tensor '{name}' contains non-finite value at index {j}"
                );
            }
            if all_dirs.insert(layer_idx, vec_f32).is_some() {
                bail!("duplicate control vector tensor for layer {layer_idx}");
            }
        }

        let Some(hidden_size) = hidden_size else {
            bail!(
                "control vector GGUF '{}' contains no 'direction.<layer>' tensors",
                spec.path.display()
            );
        };
        let min_layer = all_dirs.keys().next().copied().unwrap_or(1);
        let max_layer = all_dirs.keys().next_back().copied().unwrap_or(min_layer);
        let layer_start = spec.layer_start.unwrap_or(min_layer);
        let layer_end = spec.layer_end.unwrap_or(max_layer);
        ensure!(
            layer_start <= layer_end,
            "resolved control vector layer range {layer_start}..={layer_end} is empty"
        );

        let directions: BTreeMap<usize, Vec<f32>> = all_dirs
            .into_iter()
            .filter(|&(layer, _)| layer >= layer_start && layer <= layer_end)
            .collect();
        ensure!(
            !directions.is_empty(),
            "control vector GGUF '{}' has no direction tensors in layer range {layer_start}..={layer_end} (available: {min_layer}..={max_layer})",
            spec.path.display()
        );

        Ok(Self {
            path: spec.path.clone(),
            mode: spec.mode,
            scale: spec.scale,
            hidden_size,
            layer_start,
            layer_end,
            model_hint,
            directions,
        })
    }
}

fn decode_direction_f32(
    dtype: SourceDtype,
    raw: &[u8],
    dim: usize,
    name: &str,
) -> Result<Vec<f32>> {
    match dtype {
        SourceDtype::F32 => {
            ensure!(
                raw.len() == dim * 4,
                "control vector '{name}' F32 byte length {} != {}",
                raw.len(),
                dim * 4
            );
            let mut out = Vec::with_capacity(dim);
            for chunk in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        SourceDtype::F16 => {
            ensure!(
                raw.len() == dim * 2,
                "control vector '{name}' F16 byte length {} != {}",
                raw.len(),
                dim * 2
            );
            let mut out = Vec::with_capacity(dim);
            for chunk in raw.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            Ok(out)
        }
        SourceDtype::Bf16 => {
            ensure!(
                raw.len() == dim * 2,
                "control vector '{name}' BF16 byte length {} != {}",
                raw.len(),
                dim * 2
            );
            let mut out = Vec::with_capacity(dim);
            for chunk in raw.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            Ok(out)
        }
        other => bail!(
            "unsupported control vector dtype {other:?} for '{name}' (expected F32, F16, or BF16)"
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use super::*;
    use crate::format::align_up;

    fn write_test_cvec_gguf(path: &Path, arch: &str, layers: &[(usize, Vec<f32>)]) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(layers.len() as u64).to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes()); // n_kv

        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        // KV 1: general.architecture
        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes()); // string
        write_str(&mut buf, arch);
        // KV 2: controlvector.model_hint
        write_str(&mut buf, "controlvector.model_hint");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, "muse-glimmer");
        // KV 3: controlvector.layer_count
        write_str(&mut buf, "controlvector.layer_count");
        buf.extend_from_slice(&4u32.to_le_bytes()); // u32
        buf.extend_from_slice(&(layers.len() as u32).to_le_bytes());

        // Tensor headers
        let mut rel_off = 0u64;
        for (layer, vals) in layers {
            write_str(&mut buf, &format!("direction.{layer}"));
            buf.extend_from_slice(&1u32.to_le_bytes()); // n_dims = 1
            buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // GGML_TYPE_F32
            buf.extend_from_slice(&rel_off.to_le_bytes());
            rel_off += (vals.len() * 4) as u64;
        }
        let data_off = align_up(buf.len() as u64, 32) as usize;
        buf.resize(data_off, 0);
        for (_, vals) in layers {
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        fs::write(path, buf).unwrap();
    }

    #[test]
    fn loads_and_filters_cvec_gguf() {
        let dir = std::env::temp_dir().join(format!("onecat_cvec_test_{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let p = dir.join("refusal.gguf");
        write_test_cvec_gguf(
            &p,
            "controlvector",
            &[
                (1, vec![1.0, 0.0, 0.0, 0.0]),
                (2, vec![0.0, 1.0, 0.0, 0.0]),
                (3, vec![0.0, 0.0, 1.0, 0.0]),
            ],
        );

        let full = ControlVectorHost::load_gguf(&ControlVectorSpec {
            path: p.clone(),
            mode: ControlVectorMode::Project,
            scale: 1.0,
            layer_start: None,
            layer_end: None,
        })
        .unwrap();
        assert_eq!(full.hidden_size, 4);
        assert_eq!(full.layer_start, 1);
        assert_eq!(full.layer_end, 3);
        assert_eq!(full.directions.len(), 3);
        assert_eq!(full.model_hint.as_deref(), Some("muse-glimmer"));

        let sliced = ControlVectorHost::load_gguf(&ControlVectorSpec {
            path: p.clone(),
            mode: ControlVectorMode::Project,
            scale: 0.8,
            layer_start: Some(2),
            layer_end: Some(2),
        })
        .unwrap();
        assert_eq!(sliced.directions.len(), 1);
        assert_eq!(sliced.directions[&2], vec![0.0, 1.0, 0.0, 0.0]);

        let bad_arch = dir.join("not_cvec.gguf");
        write_test_cvec_gguf(&bad_arch, "llama", &[(1, vec![1.0, 0.0, 0.0, 0.0])]);
        assert!(
            ControlVectorHost::load_gguf(&ControlVectorSpec {
                path: bad_arch.clone(),
                mode: ControlVectorMode::Project,
                scale: 1.0,
                layer_start: None,
                layer_end: None,
            })
            .is_err()
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_cvec_mode() {
        assert_eq!(
            ControlVectorMode::parse_str("project").unwrap(),
            ControlVectorMode::Project
        );
        assert_eq!(
            ControlVectorMode::parse_str("PROJECT").unwrap(),
            ControlVectorMode::Project
        );
        assert!(ControlVectorMode::parse_str("add").is_err());
    }
}
