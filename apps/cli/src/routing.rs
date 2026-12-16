//! Interactive auto uses qualified CPU profiles only. Native experiments are explicit.
use ml2_runtime::{Input, Session};
use std::{env, path::PathBuf, time::Instant};
mod cache;
mod graph;
pub use cache::Request;

pub struct Policy {
    pub backend: String,
    pub calibrate: bool,
    cache: Option<PathBuf>,
}

fn flag(name: &str) -> Result<bool, String> {
    match env::var(name).as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(env::VarError::NotPresent) => Ok(false),
        _ => Err(format!("{name} expects 0 or 1")),
    }
}

impl Policy {
    pub fn read() -> Result<Self, String> {
        let backend = match env::var("ML2_BACKEND") {
            Ok(b) if matches!(b.as_str(), "cpu" | "adreno" | "htp" | "hexagon" | "auto") => b,
            Err(env::VarError::NotPresent) => "cpu".into(),
            _ => return Err("ML2_BACKEND must be cpu, auto, adreno or htp".into()),
        };
        let gpu = flag("ML2_DISABLE_ADRENO")?;
        let htp = flag("ML2_DISABLE_HTP")?;
        let calibrate = flag("ML2_CALIBRATE")?;
        let cache = env::var_os("ML2_ROUTE_CACHE")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        if calibrate && (backend != "auto" || cache.is_none()) {
            return Err("ML2_CALIBRATE=1 requires ML2_BACKEND=auto and ML2_ROUTE_CACHE".into());
        }
        match backend.as_str() {
            "auto" => {
                if flag("ML2_TUNE")? {
                    return Err("auto requires offline tuning with ML2_CALIBRATE".into());
                }
                eprintln!(
                    "adreno_skipped={} htp_skipped={}",
                    if gpu { "disabled" } else { "no_qualified_gpu" },
                    if htp { "disabled" } else { "unqualified_graph" }
                );
            }
            "adreno" if gpu => return Err("Adreno disabled by ML2_DISABLE_ADRENO".into()),
            "htp" | "hexagon" if htp => return Err("HTP disabled by ML2_DISABLE_HTP".into()),
            "cpu" => eprintln!("selected=cpu reason=fixed"),
            _ => eprintln!("requested={backend} reason=explicit_experiment"),
        }
        Ok(Self {
            backend,
            calibrate,
            cache,
        })
    }

    pub fn auto(&self, s: &mut Session, request: Request<'_>) -> Result<(), String> {
        if let Some(dir) = &self.cache {
            match request.resolve(s, dir, self.calibrate) {
                Ok(()) => return Ok(()),
                Err(e) if self.calibrate => return Err(e),
                Err(e) => eprintln!("selected=cpu reason={e}"),
            }
        } else {
            eprintln!(
                "selected=cpu reason={}",
                if s.measured_cpu_route() {
                    "measured_cpu"
                } else {
                    "no_qualified_accelerator"
                }
            );
        }
        Ok(())
    }
}

#[cfg(all(feature = "adreno", any(target_os = "linux", target_os = "android")))]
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

pub fn htp(s: &mut Session, input: Input<'_>, limit: usize) -> Result<Vec<u8>, String> {
    let prompt = s.prompt_ids(input, limit).map_err(|e| e.to_string())?;
    let graph = graph::Graph::load(s, prompt.len())?;
    s.trim();
    let start = Instant::now();
    let ids = graph.run(s, &prompt, limit)?;
    let mut bytes = Vec::new();
    for id in ids {
        bytes.extend_from_slice(s.visible_token(id).ok_or("invalid token")?);
    }
    eprintln!(
        "selected=htp reason=explicit_experiment runner_ms={:.2}",
        start.elapsed().as_secs_f64() * 1000.
    );
    Ok(bytes)
}

/// The legacy explicit experiment must not publish a silent CPU retry.
pub fn verify_adreno(s: &Session, m: &ml2_runtime::Metrics) -> Result<(), String> {
    let p = m.prefill.as_ref().ok_or("missing Adreno prefill report")?;
    let d = m.decode.as_ref().ok_or("missing Adreno decode report")?;
    let ran = match env::var("ML2_ADRENO_PHASE").as_deref() {
        Ok("prefill") => p.accelerator_calls > 0 && d.accelerator_calls == 0,
        Ok("decode") => p.accelerator_calls == 0 && d.accelerator_calls > 0,
        _ => p.accelerator_calls + d.accelerator_calls > 0,
    };
    if !ran || !s.has_accelerator() || p.accelerator_failures + d.accelerator_failures != 0 {
        return Err("requested Adreno execution failed or had no dispatch".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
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
