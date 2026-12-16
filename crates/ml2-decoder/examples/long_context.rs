//! Score a deterministic synthetic prompt. One invocation per variant so
//! process-wide kernel selectors and the RSS high-water mark start fresh.
use ml2_decoder::{CpuSettings, Model, Phases, PrefixIdentity, SessionLimits, StateMemory};
use std::{
    io::{self, Write},
    path::Path,
    sync::atomic::AtomicBool,
    time::Instant,
};

fn render(phase: Phases, memory: StateMemory, elapsed: u128) {
    print!(
        " elapsed_ns={elapsed} tokens={} attention_ns={} kv_ns={} convolution_ns={} visits={} packed_visits={} tiled_unpack_worker_ns={} activation_copy_bytes={} reused_rows={} new_rows={} kv_bytes={} convolution_bytes={} prefix_bytes={}",
        phase.math.tokens,
        phase.attention.as_nanos(),
        phase.kv.as_nanos(),
        phase.math.convolution.as_nanos(),
        phase.kv_page_visits,
        phase.packed_page_visits,
        phase.tiled_unpack.as_nanos(),
        phase.activation_copy_bytes,
        phase.scratch_reused_rows,
        phase.scratch_new_rows,
        memory.kv_bytes,
        memory.convolution_bytes,
        memory.prefix_bytes
    );
}

fn write_scores(scores: &[f32]) -> Result<(), String> {
    let peak = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("VmHWM:"))?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        });
    println!(" peak_kib={} vocab={}", peak.unwrap_or(0), scores.len());
    let mut output = io::BufWriter::new(io::stdout().lock());
    for value in scores {
        if !value.is_finite() {
            return Err("invalid logit".into());
        }
        output
            .write_all(&value.to_le_bytes())
            .map_err(|e| e.to_string())?;
    }
    output.flush().map_err(|e| e.to_string())
}

fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    let [_, path, positions, mode, budget] = args.as_slice() else {
        return Err("usage: long_context MODEL POSITIONS cold|reuse MAX_WORKSPACE_BYTES".into());
    };
    let positions = positions
        .parse::<usize>()
        .ok()
        .filter(|n| (2..=8192).contains(n))
        .ok_or("expected 2..8192 positions")?;
    let budget = budget.parse::<u64>().map_err(|e| e.to_string())?;
    let limits = SessionLimits {
        context: positions,
        batch: 32.min(positions - 1),
        reserve: 512 << 20,
    };
    let cpu = CpuSettings {
        threads: 4,
        ..CpuSettings::default()
    };
    let mut model = Model::open_for_session_with_limits(
        Path::new(path),
        1 << 20,
        cpu,
        limits,
        false,
        &AtomicBool::new(false),
    )?;
    model.enable_phase_timing();
    let mut batch = limits.batch;
    let workspace = loop {
        let cost = model.request_workspace(positions, batch)?;
        if cost <= budget {
            break cost;
        }
        if batch == 1 {
            return Err("even batch 1 exceeds workspace limit".into());
        }
        batch = batch.div_ceil(2);
    };
    let ids: Vec<_> = (0..positions)
        .map(|i| (32 + (i * 37) % 967) as i32)
        .collect();
    print!(
        "digest={} positions={positions} batch={batch} workspace_bytes={workspace} retained_bytes={}",
        model.model_sha256(),
        model.retained_bytes()
    );
    let mut ctx = model.open_request(positions, batch, 4, limits.reserve)?;
    let cut = (positions - 1) / batch * batch;
    let start = Instant::now();
    match mode.as_str() {
        "cold" => {
            for row in ids[..cut].chunks(batch) {
                ctx.append_prefix(row)?;
            }
            ctx.evaluate(&ids[cut..])?;
            ctx.logits()?;
            let elapsed = start.elapsed().as_nanos();
            render(ctx.take_profile().unwrap(), ctx.state_memory(), elapsed);
            write_scores(ctx.logits()?)
        }
        "reuse" => {
            let identity = PrefixIdentity {
                owner: 1,
                template: 1,
            };
            let extra = usize::try_from(budget - workspace)
                .unwrap_or(usize::MAX)
                .min(1 << 20);
            let mut prefix = ctx.prepare_prefix(identity, &ids[..cut], extra)?;
            let prepared = start.elapsed().as_nanos();
            let initial = prefix.take_profile().unwrap();
            // Score another suffix before replay to exercise actual rollback.
            let mut alternative = ids.clone();
            alternative[positions - 1] += 1;
            prefix.score(identity, &alternative)?;
            prefix.take_profile();
            let replay = Instant::now();
            let scores = prefix.score(identity, &ids)?.to_vec();
            let elapsed = replay.elapsed().as_nanos();
            print!(
                " prepare_ns={prepared} reused_tokens={} prepare_visits={}",
                initial.math.tokens, initial.kv_page_visits
            );
            render(
                prefix.take_profile().unwrap(),
                prefix.state_memory(),
                elapsed,
            );
            write_scores(&scores)
        }
        _ => Err("expected cold or reuse".into()),
    }
}
