//! Versioned stderr records. Stdout remains the token or frame stream.
use ml2_runtime::{KernelProfile, Metrics, Phases, Session};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::time::{Duration, Instant};

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.
}

fn phase(p: &Phases, compute: Duration, dispatch: &KernelProfile) -> Value {
    let mut kernels = serde_json::Map::new();
    for e in dispatch.entries() {
        // Include tile shape and stride so different dispatches cannot overwrite one another.
        let key = format!(
            "{}/{}/{}/{}x{}/{}B/{}",
            e.operation,
            e.format,
            e.path,
            e.rows,
            e.tokens,
            e.row_bytes,
            e.fallback.unwrap_or("direct")
        );
        kernels.insert(
            key,
            json!({
                "operation": e.operation, "format": e.format, "path": e.path, "fallback": e.fallback,
                "calls": e.calls, "rows": e.rows, "tokens": e.tokens,
                "row_bytes": e.row_bytes, "weight_bytes": e.weight_bytes,
            }),
        );
    }
    let w = &p.workers;
    let workers = json!({
        "jobs": w.jobs, "chunks": w.chunks, "dispatch_ms": ms(w.dispatch),
        "caller_ms": ms(w.caller), "join_ms": ms(w.join),
        "active_peer_slots": w.active_mask.count_ones(), "peer_claims": w.worker_claims,
        "caller_claims": w.caller_claims, "peer_work_sum_ms": ms(w.worker_time),
        "capacity": w.capacity, "static_jobs": w.static_jobs,
        "width_changes": w.width_changes, "transition_ms": ms(w.transition),
        "rebuilds": w.rebuilds, "rebuild_ms": ms(w.rebuild_time),
        "wakeups": w.wakeups, "entries": w.entries, "entry_wait_max_ms": ms(w.entry_wait_max),
        "peer_work_min_ms": ms(w.peer_work_min), "peer_work_max_ms": ms(w.peer_work_max),
    });
    let math = &p.math;
    let context = json!({
        "kv_page_visits": p.kv_page_visits, "packed_page_visits": p.packed_page_visits,
        "tiled_unpack_worker_ms": ms(p.tiled_unpack), "activation_copy_bytes": p.activation_copy_bytes,
        "scratch_reused_rows": p.scratch_reused_rows, "scratch_new_rows": p.scratch_new_rows,
    });
    json!({
        "context": context,
        "compute_ms": ms(compute), "pool_threads": p.pool_threads,
        "placement": w.placement, "placement_fallback": w.placement_fallback, "schedule": w.schedule,
        "pinned_workers": p.pinned_workers, "workers": workers, "kernels": kernels,
        "logits_hash": format!("{:016x}", p.logits_hash),
        "projection_bytes": p.projection_bytes, "projection_ms": ms(p.projection),
        "read_wait_ms": ms(p.read_wait), "pack_ms": ms(p.pack), "repack_ms": ms(p.repack),
        "head_ms": ms(p.head), "attention_ms": ms(p.attention), "kv_ms": ms(p.kv),
        "qkv_ms": ms(math.qkv), "ffn_ms": ms(math.feed_forward),
        "fused_qkv_calls": p.fused_qkv_calls, "mixed_qkv_kernel_ms": ms(p.mixed_qkv_kernel),
        "normalization_ms": ms(math.normalization), "convolution_ms": ms(math.convolution),
        "projection_macs": math.projection_macs, "attention_macs": math.attention_macs,
        "accelerator_calls": p.accelerator_calls, "accelerator_failures": p.accelerator_failures,
        "accelerator_ms": ms(p.accelerator_time),
    })
}

fn field(text: &str, name: &str) -> Option<u64> {
    text.lines()
        .find_map(|line| line.strip_prefix(name))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

#[derive(Default)]
pub(super) struct Counters {
    minor: Option<u64>,
    major: Option<u64>,
    storage: Option<u64>,
}

impl Counters {
    pub(super) fn sample() -> Self {
        let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
        let io = std::fs::read_to_string("/proc/self/io").unwrap_or_default();
        Self::parse(&stat, &io)
    }
    fn parse(stat: &str, io: &str) -> Self {
        // Field 2 is parenthesized and can itself contain spaces and ')'.
        let suffix = stat.rsplit_once(')').map_or("", |(_, rest)| rest);
        let number = |n| {
            suffix
                .split_whitespace()
                .nth(n)
                .and_then(|v| v.parse().ok())
        };
        Self {
            minor: number(7),
            major: number(9),
            storage: field(io, "read_bytes:"),
        }
    }
    pub(super) fn delta(&self) -> Value {
        let end = Self::sample();
        let diff = |a: Option<u64>, b: Option<u64>| b?.checked_sub(a?);
        json!({
            "minor_faults": diff(self.minor, end.minor),
            "major_faults": diff(self.major, end.major),
            "process_storage_read_bytes": diff(self.storage, end.storage),
        })
    }
}

pub struct Recorder {
    pub threads: usize,
    pub load: Duration,
    pub requested_backend: String,
    pub enabled: bool,
    pub open_io: Option<Value>,
}

impl Recorder {
    pub fn begin(&self, lifecycle: &'static str) -> Option<Delivery> {
        self.enabled.then(|| Delivery {
            lifecycle,
            counters: Counters::sample(),
            hash: Sha256::new(),
            start: Instant::now(),
            first_visible: None,
        })
    }

    pub fn emit(&self, s: &Session, m: &Metrics, delivery: Option<Delivery>) {
        let (Some(d), Some(r), Some(pre), Some(dec)) =
            (delivery, s.last_profile(), &m.prefill, &m.decode)
        else {
            return;
        };
        let request_io = d.counters.delta();
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        let load = s.load_profile();
        let fresh = matches!(d.lifecycle, "fresh" | "calibrated");
        let open = fresh.then(|| {
            json!({
                "file_open_ms": ms(load.file_open), "read_ms": ms(load.read),
                "file_hash_ms": ms(load.file_hash), "page_hash_ms": ms(load.page_hash),
                "parse_ms": ms(load.parse), "pool_setup_ms": ms(load.pool_setup),
                "pool_creation_ms": ms(load.pool_creation),
                "retention_ms": ms(load.retention), "total_ms": ms(load.total),
                "bytes_read": load.bytes_read, "retained_bytes": load.retained_bytes,
                "retention_reason": load.retention_reason,
                "process_io": self.open_io,
            })
        });
        let budgets: Vec<_> = r
            .budgets
            .iter()
            .map(|b| {
                json!({
                    "prompt_offset": b.prompt_offset, "generated": b.generated,
                    "threads": b.threads, "batch": b.batch,
                })
            })
            .collect();
        let mixed = pre.accelerator_calls + dec.accelerator_calls != 0;
        let fallback = if pre.accelerator_failures + dec.accelerator_failures != 0 {
            Some("accelerator_failure")
        } else if self.requested_backend == "adreno" && !mixed {
            Some("no_accelerator_dispatch")
        } else if !r.resident_at_end && load.retention_reason != "stream" {
            Some("weights_not_resident")
        } else {
            None
        };
        let mut row = json!({
            "schema_version": 1, "lifecycle": d.lifecycle, "model_sha256": s.model_hash(),
            "output_sha256": d.hash.finalize().iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "requested_backend": self.requested_backend, "backend": if mixed {"mixed_adreno"} else {"cpu"},
            "fallback_reason": fallback, "prompt_tokens": m.prompt_tokens, "generated": m.generated,
            "ended": m.ended, "load_ms": if fresh {ms(self.load)} else {0.},
            "open": open, "ttft_ms": m.first_token.map(ms), "elapsed_ms": ms(m.elapsed),
            "first_visible_ms": d.first_visible.map(ms), "tokenization_ms": ms(r.tokenization),
            "admission_ms": ms(r.admission), "context_setup_ms": ms(r.context_setup),
            "sink_ms": ms(r.sink), "reload_ms": ms(r.reload),
            "requested_threads": self.threads, "allowed_cpus": r.allowed_cpus,
            "admitted_batch": r.admitted_batch, "prefill_batches": r.prefill_batches,
            "budgets": budgets, "final_threads": m.final_threads,
        });
        let isa = ml2_runtime::arm_isa::capabilities();
        row["arm_isa"] = json!({
            "requested": isa.requested, "neon": isa.neon, "dotprod": isa.dotprod,
            "i8mm": isa.i8mm, "fallback": isa.fallback,
        });
        let memory = json!({
            "resident_at_open": load.retained_bytes > 0, "resident_at_start": r.resident_at_start,
            "resident_at_end": r.resident_at_end, "weight_bytes_read": m.weight_bytes_read,
            "reload_bytes": r.reload_bytes, "streamed_bytes": m.weight_bytes_read - r.reload_bytes,
            "retained_bytes": m.retained_bytes, "workspace_bytes": m.workspace_bytes,
            "rss_kib": field(&status, "VmRSS:"), "process_peak_rss_kib": field(&status, "VmHWM:"),
            "request_io": request_io,
        });
        row.as_object_mut()
            .unwrap()
            .extend(memory.as_object().unwrap().clone());
        row["prefill"] = phase(pre, r.prefill_compute, &r.prefill_kernels);
        row["decode"] = phase(dec, r.decode_compute, &r.decode_kernels);
        eprintln!("ml2_profile={row}");
    }
}

pub struct Delivery {
    lifecycle: &'static str,
    counters: Counters,
    hash: Sha256,
    start: Instant,
    first_visible: Option<Duration>,
}
impl Delivery {
    pub fn piece(&mut self, bytes: &[u8]) {
        self.hash.update(bytes);
    }
    pub fn visible(&mut self) {
        self.first_visible
            .get_or_insert_with(|| self.start.elapsed());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn proc_fields_handle_missing_counters_and_process_names() {
        let c = Counters::parse(
            "1 (a ) b) R 1 2 3 4 5 6 7 8 9 10",
            "rchar: 500\nread_bytes: 21\n",
        );
        assert_eq!((c.minor, c.major, c.storage), (Some(7), Some(9), Some(21)));
        assert_eq!(Counters::parse("", "").storage, None);
        assert_eq!(field("VmHWM:\t 413 kB", "VmHWM:"), Some(413));
    }
}
