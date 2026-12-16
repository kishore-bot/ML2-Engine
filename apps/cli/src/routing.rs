//! Optional per-session calibration. No candidate can write unverified probe output to stdout.
use ml2_runtime::{GpuPhases, Input, Session};
mod graph;
use graph::Graph;
use std::{
    env,
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

pub enum Route {
    Cpu,
    Adreno,
    Htp(Vec<u8>),
}
fn gpu_budget() -> Result<usize, String> {
    env::var("ML2_ADRENO_MIB")
        .map_or(Ok(128), |v| v.parse::<usize>())
        .map_err(|e| e.to_string())?
        .checked_mul(1 << 20)
        .ok_or_else(|| "Adreno budget overflow".into())
}
#[cfg(all(feature = "adreno", any(target_os = "linux", target_os = "android")))]
pub fn attach(session: &mut Session) -> Result<(), String> {
    let budget = gpu_budget()?;
    let mib = budget >> 20;
    let start = Instant::now();
    let name = ml2_adreno::attach(session, budget)?;
    eprintln!(
        "adreno_device={name:?} budget_mib={mib} init_ms={:.2}",
        start.elapsed().as_secs_f64() * 1000.
    );
    Ok(())
}
#[cfg(not(all(feature = "adreno", any(target_os = "linux", target_os = "android"))))]
pub fn attach(_: &mut Session) -> Result<(), String> {
    Err("Adreno feature unavailable".into())
}

fn parse_ids(raw: &[u8], limit: usize) -> Result<Vec<usize>, String> {
    if !raw.ends_with(b"\n") || raw.len() > limit * 12 + 1 {
        return Err("invalid HTP frame".into());
    }
    let ids = std::str::from_utf8(raw)
        .map_err(|_| "invalid HTP output")?
        .split_ascii_whitespace()
        .map(|v| {
            v.parse::<u32>()
                .map(|i| i as usize)
                .map_err(|_| "non-token output")
        })
        .collect::<Result<Vec<_>, _>>()?;
    if ids.len() > limit {
        return Err("HTP exceeded token limit".into());
    }
    Ok(ids)
}
#[derive(Debug, PartialEq)]
struct Signature {
    ids: Vec<usize>,
    ended: bool,
    scores: [u64; 2],
}
fn probe(
    s: &mut Session,
    input: Input<'_>,
    limit: usize,
    threads: usize,
    gpu: Option<GpuPhases>,
) -> Result<Signature, String> {
    let mut ids = Vec::new();
    let m = s
        .generate_ids(input, limit, &AtomicBool::new(false), |id, _| {
            ids.push(id);
            true
        })
        .map_err(|e| e.to_string())?;
    let (p, d) = (
        m.prefill.ok_or("missing prefill")?,
        m.decode.ok_or("missing decode")?,
    );
    if m.final_threads != threads
        || p.pool_threads != threads
        || d.pool_threads != threads
        || ids.len() < 2
    {
        return Err("short or throttled calibration".into());
    }
    if let Some(phases) = gpu {
        let active = match phases {
            GpuPhases::Both => p.accelerator_calls + d.accelerator_calls > 0,
            GpuPhases::Prefill => p.accelerator_calls > 0 && d.accelerator_calls == 0,
            GpuPhases::Decode => p.accelerator_calls == 0 && d.accelerator_calls > 0,
        };
        if !s.has_accelerator() || !active || p.accelerator_failures + d.accelerator_failures != 0 {
            return Err("Adreno did not execute the requested phases".into());
        }
    }
    Ok(Signature {
        ids,
        ended: m.ended,
        scores: [p.logits_hash, d.logits_hash],
    })
}
fn timed(mut check: impl FnMut() -> Result<(), String>) -> Result<Duration, String> {
    let mut samples = [Duration::ZERO; 3];
    for v in &mut samples {
        let start = Instant::now();
        check()?;
        *v = start.elapsed();
    }
    samples.sort_unstable();
    Ok(samples[1])
}
fn wins(candidate: Duration, current: Duration) -> bool {
    candidate.as_nanos() * 100 < current.as_nanos() * 97
}
fn render(s: &Session, ids: &[usize]) -> Result<Route, String> {
    let mut bytes = Vec::new();
    for &id in ids {
        bytes.extend_from_slice(s.visible_token(id).ok_or("invalid token")?);
    }
    Ok(Route::Htp(bytes))
}
pub fn select(
    s: &mut Session,
    input: Input<'_>,
    limit: usize,
    route: &str,
    threads: usize,
    stream: bool,
) -> Result<Route, String> {
    let prompt = s.prompt_ids(input, limit).map_err(|e| e.to_string())?;
    if route != "auto" {
        let h = Graph::load(s, prompt.len(), false, None)?;
        s.trim();
        let ids = h.run(s, &prompt, limit)?;
        return render(s, &ids);
    }
    // CPU-only decisions cannot authorize unverified accelerator output. A
    // cold auto request should never prefill a document repeatedly.
    let calibrate = env::var("ML2_CALIBRATE").as_deref() == Ok("1");
    if !calibrate && (s.measured_cpu_route() || prompt.len() > 64 || limit < 2) {
        eprintln!("selected=cpu reason=bounded_auto");
        return Ok(Route::Cpu);
    }
    let Some(room) = s
        .accelerator_headroom(prompt.len(), limit)
        .map_err(|e| e.to_string())?
    else {
        eprintln!("selected=cpu reason=resource_budget");
        return Ok(Route::Cpu);
    };
    let load_start = Instant::now();
    let htp = if (limit <= 8 || calibrate) && env::var_os("ML2_HTP_CONTEXT").is_some() {
        Graph::load(s, prompt.len(), true, Some(room))
            .map_err(|e| eprintln!("htp_skipped={e}"))
            .ok()
    } else {
        None
    };
    let htp_setup = load_start.elapsed();
    #[cfg(all(feature = "adreno", any(target_os = "android", target_os = "linux")))]
    let gpu = !stream
        && gpu_budget().is_ok_and(|bytes| bytes > 0 && bytes as u64 <= room)
        && env::var("ML2_REPACK_MIB").is_err()
        && env::var("ML2_GGML_REPACK").as_deref() != Ok("1")
        && ml2_adreno::available()
            .map_err(|e| eprintln!("adreno_skipped={e}"))
            .is_ok();
    #[cfg(not(all(feature = "adreno", any(target_os = "android", target_os = "linux"))))]
    let gpu = {
        let _ = (stream, room);
        false
    };
    if limit < 2 || (htp.is_none() && !gpu) {
        eprintln!("selected=cpu");
        return Ok(Route::Cpu);
    }
    // In auto mode the NPU can return only a verified continuation. When
    // the full request is longer than the probe, its suffix is unverified.
    let n = if calibrate && htp.is_some() {
        limit
    } else {
        limit.min(8)
    };
    s.enable_profiling();
    let result = (|| {
        let expected = probe(s, input, n, threads, None)?;
        let mut best = timed(|| {
            if probe(s, input, n, threads, None)? != expected {
                return Err("unstable CPU baseline".into());
            }
            Ok(())
        })?;
        eprintln!("cpu_probe={best:?}");
        let mut verified_htp = None;
        if let Some(h) = &htp
            && (n == limit || expected.ended)
        {
            let mut checked = None;
            let trial = timed(|| {
                let ids = h.run(s, &prompt, n)?;
                if ids != expected.ids || (ids.len() < n) != expected.ended {
                    return Err("HTP token mismatch".into());
                }
                checked = Some(ids);
                Ok(())
            });
            match trial {
                Ok(t) => {
                    let t = t + htp_setup;
                    eprintln!("htp_probe={t:?} setup={htp_setup:?}");
                    if wins(t, best) {
                        best = t;
                        verified_htp = checked;
                    }
                }
                Err(e) => eprintln!("htp_skipped={e}"),
            }
        }
        if gpu
            && s.accelerator_headroom(prompt.len(), limit)
                .map_err(|e| e.to_string())?
                .is_some_and(|free| free >= gpu_budget().unwrap_or(usize::MAX) as u64)
        {
            let start = Instant::now();
            match attach(s) {
                Ok(()) => {
                    let setup = start.elapsed();
                    let mut winner = None;
                    let choices = if calibrate {
                        &[GpuPhases::Both, GpuPhases::Prefill, GpuPhases::Decode][..]
                    } else {
                        &[GpuPhases::Both][..]
                    };
                    for &phase in choices {
                        if !s.has_accelerator() {
                            break;
                        }
                        s.set_gpu_phases(phase);
                        let trial = timed(|| {
                            if probe(s, input, n, threads, Some(phase))? != expected {
                                return Err("Adreno score mismatch".into());
                            }
                            Ok(())
                        });
                        match trial {
                            Ok(elapsed) => {
                                let total = elapsed + setup;
                                eprintln!(
                                    "adreno_phase={phase:?} elapsed={elapsed:?} setup={setup:?}"
                                );
                                if wins(total, best) {
                                    best = total;
                                    winner = Some(phase);
                                }
                            }
                            Err(e) => eprintln!("adreno_skipped={phase:?} reason={e}"),
                        }
                    }
                    if let Some(phase) = winner
                        && s.has_accelerator()
                        && s.check_native_budget().is_ok()
                    {
                        s.set_gpu_phases(phase);
                        eprintln!("selected=adreno phase={phase:?}");
                        return Ok(Route::Adreno);
                    }
                }
                Err(e) => eprintln!("adreno_skipped={e}"),
            }
            if s.has_accelerator() {
                s.trim();
            }
        }
        if let Some(ids) = verified_htp {
            // All probe tokens already matched. Reuse the verified result
            // only when the entire requested answer was covered.
            eprintln!("selected=htp");
            return render(s, &ids);
        }
        eprintln!("selected=cpu");
        Ok(Route::Cpu)
    })();
    if env::var("ML2_PROFILE").as_deref() != Ok("1") {
        s.disable_profiling();
    }
    match result {
        Ok(route) => Ok(route),
        Err(e) => {
            if s.has_accelerator() {
                s.trim();
            }
            s.check_native_budget().map_err(|e| e.to_string())?;
            eprintln!("selected=cpu reason={e}");
            Ok(Route::Cpu)
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn strict_threshold() {
        let cpu = Duration::from_millis(100);
        assert!(!wins(Duration::from_millis(97), cpu));
        assert!(wins(Duration::from_millis(96), cpu));
    }
    #[test]
    fn validate_wire_ids() {
        assert_eq!(parse_ids(b"3 5\n", 2).unwrap(), vec![3, 5]);
        for raw in [
            b"-1\n".as_slice(),
            b"9 8 7\n",
            b"x\n",
            b"9",
            b"4294967296\n",
        ] {
            assert!(parse_ids(raw, 2).is_err());
        }
    }
}
