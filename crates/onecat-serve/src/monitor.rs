// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Built-in Web Monitor UI (`/monitor`) & Lazy Host/GPU Hardware Sampler (`/v1/1cat/monitor/hw`).
//
// Zero background polling threads when disabled (`--no-monitor`) or when no client is viewing `/monitor`.
// Hardware sampling uses stale-while-revalidate async refresh (`nvidia-smi` + `/proc`) completely outside
// the GPU inference worker threads, with zero CUDA context interference and zero `unsafe`.

use std::collections::HashMap;
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use tokio::process::Command;
use tokio::time::timeout;

use crate::ServeState;

/// Embedded single-file Monitor UI (HTML + CSS + vanilla JS + inline SVGs; zero external CDN dependencies).
pub const MONITOR_HTML: &str = include_str!("monitor.html");

const HW_SAMPLE_TTL: Duration = Duration::from_millis(1200);
const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_millis(800);
const BYTES_PER_MIB: u64 = 1024 * 1024;

/// Per-GPU live telemetry row (collected via `nvidia-smi` when available).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct GpuCardTelemetry {
    pub index: i32,
    pub name: Option<String>,
    pub util_pct: Option<f64>,
    pub mem_used_bytes: Option<u64>,
    pub mem_total_bytes: Option<u64>,
    pub temp_c: Option<f64>,
    pub power_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub pcie_gen: Option<u32>,
    pub pcie_gen_max: Option<u32>,
    pub pcie_width: Option<u32>,
}

/// Cached live hardware readings shared across `/v1/1cat/monitor/hw` responses.
#[derive(Debug, Clone, Default, Serialize)]
pub struct MonitorHwSample {
    pub gpus: Vec<GpuCardTelemetry>,
    pub cpu_pct: Option<f64>,
    pub ram_used_bytes: Option<u64>,
    pub ram_total_bytes: Option<u64>,
}

/// JSON payload returned by `GET /v1/1cat/monitor/hw`.
#[derive(Debug, Clone, Serialize)]
pub struct MonitorHwSnapshot {
    pub uptime_secs: u64,
    pub started_unix: u64,
    pub cpu_model: Option<String>,
    pub cpu_threads: usize,
    pub gpus: Vec<GpuCardTelemetry>,
    pub cpu_pct: Option<f64>,
    pub ram_used_bytes: Option<u64>,
    pub ram_total_bytes: Option<u64>,
}

#[derive(Default)]
struct SamplerInner {
    last_sample_at: Option<Instant>,
    prev_cpu_totals: Option<(u64, u64)>,
    latest: MonitorHwSample,
}

struct ClearFlagOnDrop<'a>(&'a AtomicBool);

impl Drop for ClearFlagOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// On-demand stale-while-revalidate host/GPU hardware sampler.
/// Performs zero periodic work until a client requests `/v1/1cat/monitor/hw`.
pub struct MonitorHwSampler {
    devices: Vec<i32>,
    started_at: Instant,
    started_unix: u64,
    cpu_model: Option<String>,
    cpu_threads: usize,
    refreshing: AtomicBool,
    inner: Mutex<SamplerInner>,
}

impl MonitorHwSampler {
    pub fn new(devices: Vec<i32>, started_unix: u64) -> Self {
        let cpu_model = fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|txt| parse_proc_cpuinfo_model(&txt));
        let cpu_threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(0);
        Self {
            devices,
            started_at: Instant::now(),
            started_unix,
            cpu_model,
            cpu_threads,
            refreshing: AtomicBool::new(false),
            inner: Mutex::new(SamplerInner::default()),
        }
    }

    /// Immediately returns the latest cached snapshot and triggers a non-blocking background
    /// refresh if the cache is empty or older than `HW_SAMPLE_TTL`.
    pub fn snapshot_and_maybe_refresh(self: &Arc<Self>) -> MonitorHwSnapshot {
        let (latest, needs_refresh) = match self.inner.lock() {
            Ok(guard) => {
                let stale = guard
                    .last_sample_at
                    .is_none_or(|t| t.elapsed() >= HW_SAMPLE_TTL);
                (guard.latest.clone(), stale)
            }
            Err(_) => (MonitorHwSample::default(), false),
        };

        if needs_refresh
            && self
                .refreshing
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
        {
            let sampler = Arc::clone(self);
            tokio::spawn(async move {
                let _guard = ClearFlagOnDrop(&sampler.refreshing);
                sampler.refresh_once().await;
            });
        }

        MonitorHwSnapshot {
            uptime_secs: self.started_at.elapsed().as_secs(),
            started_unix: self.started_unix,
            cpu_model: self.cpu_model.clone(),
            cpu_threads: self.cpu_threads,
            gpus: latest.gpus,
            cpu_pct: latest.cpu_pct,
            ram_used_bytes: latest.ram_used_bytes,
            ram_total_bytes: latest.ram_total_bytes,
        }
    }

    async fn refresh_once(&self) {
        let gpus = query_nvidia_smi(&self.devices).await;
        let meminfo = fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| parse_proc_meminfo(&s));
        let cpu_now = fs::read_to_string("/proc/stat")
            .ok()
            .and_then(|s| parse_proc_stat_cpu(&s));

        if let Ok(mut guard) = self.inner.lock() {
            let cpu_pct = match (guard.prev_cpu_totals, cpu_now) {
                (Some(prev), Some(curr)) => compute_cpu_pct(prev, curr),
                _ => guard.latest.cpu_pct,
            };
            if cpu_now.is_some() {
                guard.prev_cpu_totals = cpu_now;
            }
            let (ram_used_bytes, ram_total_bytes) = match meminfo {
                Some((used, total)) => (Some(used), Some(total)),
                None => (guard.latest.ram_used_bytes, guard.latest.ram_total_bytes),
            };
            let gpus = match gpus {
                Some(rows) => rows,
                None => guard.latest.gpus.clone(),
            };
            guard.latest = MonitorHwSample {
                gpus,
                cpu_pct,
                ram_used_bytes,
                ram_total_bytes,
            };
            guard.last_sample_at = Some(Instant::now());
        }
    }
}

async fn query_nvidia_smi(devices: &[i32]) -> Option<Vec<GpuCardTelemetry>> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current",
        "--format=csv,noheader,nounits",
    ])
    .kill_on_drop(true);
    let output = timeout(NVIDIA_SMI_TIMEOUT, cmd.output()).await.ok()?.ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    Some(parse_nvidia_smi_csv(&text, devices))
}

fn parse_opt_f64(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if s.is_empty() || s.starts_with('[') || s.eq_ignore_ascii_case("n/a") {
        return None;
    }
    s.parse::<f64>().ok().filter(|v| v.is_finite())
}

fn parse_opt_u32(raw: &str) -> Option<u32> {
    parse_opt_f64(raw)
        .filter(|&v| v >= 0.0 && v <= u32::MAX as f64)
        .map(|v| v.round() as u32)
}

fn parse_opt_mib_bytes(raw: &str) -> Option<u64> {
    parse_opt_f64(raw)
        .filter(|&v| v >= 0.0)
        .map(|mib| (mib * (BYTES_PER_MIB as f64)).round() as u64)
}

/// Parses `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output and optionally
/// filters/orders rows to match `devices`.
pub(crate) fn parse_nvidia_smi_csv(csv: &str, devices: &[i32]) -> Vec<GpuCardTelemetry> {
    let mut parsed = Vec::new();
    for line in csv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').collect();
        if cols.len() < 11 {
            continue;
        }
        let Ok(index) = cols[0].trim().parse::<i32>() else {
            continue;
        };
        let name_raw = cols[1].trim();
        let name = if name_raw.is_empty() || name_raw.starts_with('[') {
            None
        } else {
            Some(name_raw.to_string())
        };
        parsed.push(GpuCardTelemetry {
            index,
            name,
            util_pct: parse_opt_f64(cols[2]),
            mem_used_bytes: parse_opt_mib_bytes(cols[3]),
            mem_total_bytes: parse_opt_mib_bytes(cols[4]),
            temp_c: parse_opt_f64(cols[5]),
            power_w: parse_opt_f64(cols[6]),
            power_limit_w: parse_opt_f64(cols[7]),
            pcie_gen: parse_opt_u32(cols[8]),
            pcie_gen_max: parse_opt_u32(cols[9]),
            pcie_width: parse_opt_u32(cols[10]),
        });
    }

    if devices.is_empty() {
        return parsed;
    }
    let mut by_idx: HashMap<i32, GpuCardTelemetry> =
        parsed.into_iter().map(|g| (g.index, g)).collect();
    let mut ordered = Vec::with_capacity(devices.len());
    for &dev in devices {
        if let Some(card) = by_idx.remove(&dev) {
            ordered.push(card);
        }
    }
    ordered
}

/// Parses Linux `/proc/meminfo` and returns `(used_bytes, total_bytes)`.
pub(crate) fn parse_proc_meminfo(content: &str) -> Option<(u64, u64)> {
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    let mut free_kb: Option<u64> = None;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next()?.parse::<u64>().ok();
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next()?.parse::<u64>().ok();
        } else if let Some(rest) = line.strip_prefix("MemFree:") {
            free_kb = rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    let total = total_kb?;
    let available = avail_kb.or(free_kb).unwrap_or(0).min(total);
    let used = total.saturating_sub(available);
    Some((used.saturating_mul(1024), total.saturating_mul(1024)))
}

/// Parses the aggregate `cpu ` line from Linux `/proc/stat`, returning `(idle_jiffies, total_jiffies)`.
pub(crate) fn parse_proc_stat_cpu(content: &str) -> Option<(u64, u64)> {
    let line = content.lines().find(|l| l.starts_with("cpu "))?;
    let mut vals = line
        .split_whitespace()
        .skip(1)
        .filter_map(|t| t.parse::<u64>().ok());
    let user = vals.next()?;
    let nice = vals.next()?;
    let system = vals.next()?;
    let idle = vals.next()?;
    let iowait = vals.next().unwrap_or(0);
    let mut total = user
        .saturating_add(nice)
        .saturating_add(system)
        .saturating_add(idle)
        .saturating_add(iowait);
    for extra in vals {
        total = total.saturating_add(extra);
    }
    Some((idle.saturating_add(iowait), total))
}

/// Computes aggregate host CPU utilization percentage in `[0.0, 100.0]` from two `/proc/stat` samples.
pub(crate) fn compute_cpu_pct(prev: (u64, u64), curr: (u64, u64)) -> Option<f64> {
    let d_total = curr.1.checked_sub(prev.1)?;
    if d_total == 0 {
        return None;
    }
    let d_idle = curr.0.saturating_sub(prev.0).min(d_total);
    let busy = d_total - d_idle;
    Some(((busy as f64) * 100.0 / (d_total as f64)).clamp(0.0, 100.0))
}

/// Extracts the first `model name` entry from Linux `/proc/cpuinfo`.
pub(crate) fn parse_proc_cpuinfo_model(content: &str) -> Option<String> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("model name")
            && let Some((_, val)) = rest.split_once(':')
        {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// `GET /monitor` — Serves the self-contained single-file HTML monitor shell (zero secrets/data).
pub async fn monitor_html_handler() -> Response {
    let mut resp = (StatusCode::OK, MONITOR_HTML).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/html; charset=utf-8"),
    );
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp.headers_mut().insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    resp
}

/// `GET /v1/1cat/monitor/hw` — Returns uptime and cached/lazy-refreshed host & per-GPU telemetry.
pub async fn monitor_hw_handler(State(state): State<ServeState>) -> Response {
    let Some(ref sampler) = state.monitor_hw else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let snap = sampler.snapshot_and_maybe_refresh();
    let mut resp = (StatusCode::OK, Json(snap)).into_response();
    resp.headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nvidia_smi_csv_and_filters_devices() {
        let sample = "\
0, Tesla V100-PCIE-32GB, 87, 28816, 32768, 61, 184.50, 250.00, 3, 3, 16\n\
1, Tesla V100-PCIE-32GB, 85, 28814, 32768, 59, 179.25, 250.00, 1, 3, 16\n\
2, Tesla V100-PCIE-32GB, 0, 10, 32768, 34, [N/A], 250.00, 1, 3, 16\n";

        let tp2 = parse_nvidia_smi_csv(sample, &[1, 0]);
        assert_eq!(tp2.len(), 2);
        assert_eq!(tp2[0].index, 1);
        assert_eq!(tp2[0].pcie_gen, Some(1));
        assert_eq!(tp2[0].pcie_gen_max, Some(3));
        assert_eq!(tp2[0].pcie_width, Some(16));
        assert_eq!(tp2[1].index, 0);
        assert_eq!(tp2[1].name.as_deref(), Some("Tesla V100-PCIE-32GB"));
        assert_eq!(tp2[1].util_pct, Some(87.0));
        assert_eq!(tp2[1].mem_used_bytes, Some(28816 * BYTES_PER_MIB));
        assert_eq!(tp2[1].mem_total_bytes, Some(32768 * BYTES_PER_MIB));
        assert_eq!(tp2[1].temp_c, Some(61.0));
        assert_eq!(tp2[1].power_w, Some(184.5));
        assert_eq!(tp2[1].power_limit_w, Some(250.0));

        let all = parse_nvidia_smi_csv(sample, &[]);
        assert_eq!(all.len(), 3);
        assert_eq!(all[2].power_w, None);
    }

    #[test]
    fn parses_proc_meminfo_stat_and_cpuinfo() {
        let meminfo = "MemTotal:       131072000 kB\nMemFree:        10000000 kB\nMemAvailable:   120000000 kB\n";
        let (used, total) = parse_proc_meminfo(meminfo).unwrap();
        assert_eq!(total, 131_072_000 * 1024);
        assert_eq!(used, 11_072_000 * 1024);

        let stat1 = "cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 50 0 25 400 25 0 0 0 0 0\n";
        let stat2 = "cpu  160 0 90 850 50 0 0 0 0 0\n";
        let c1 = parse_proc_stat_cpu(stat1).unwrap();
        let c2 = parse_proc_stat_cpu(stat2).unwrap();
        let pct = compute_cpu_pct(c1, c2).unwrap();
        assert!((pct - (100.0 * 100.0 / 150.0)).abs() < 1e-6);

        let cpuinfo = "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz\n";
        assert_eq!(
            parse_proc_cpuinfo_model(cpuinfo).as_deref(),
            Some("Intel(R) Xeon(R) Gold 6148 CPU @ 2.40GHz")
        );
    }

    #[test]
    fn monitor_html_is_self_contained_with_zero_external_urls() {
        let lower = MONITOR_HTML.to_ascii_lowercase();
        for forbidden in [
            "http://",
            "https://",
            "//cdn.",
            "googleapis.com",
            "unpkg.com",
            "jsdelivr.net",
            "cdnjs.",
        ] {
            assert!(
                !lower.contains(forbidden),
                "monitor.html must not reference external URL or CDN '{forbidden}'"
            );
        }
        assert!(MONITOR_HTML.contains("/v1/1cat/status"));
        assert!(MONITOR_HTML.contains("/v1/1cat/monitor/hw"));
    }
}
