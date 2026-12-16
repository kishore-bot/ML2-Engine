//! Offline CPU tuning records. A file never authorizes a native backend.
//! Keep one small record per exact workload. No text, token IDs or weights.
use ml2_runtime::{Config, Input, Kernels, Session};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    env, fs,
    io::{Read, Write},
    path::Path,
    sync::atomic::AtomicBool,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const MAX_AGE: u64 = 7 * 24 * 3600;
const MAX_BYTES: u64 = 4096;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Choice {
    split: bool,
    multi: bool,
}

// All stage costs are nanoseconds on the serial critical path. Overlapping
// work must be charged once. CPU trials measure execution wall time directly.
fn cost(row: &Value) -> Option<u64> {
    let compute = row["execution_ns"].as_u64().filter(|n| *n != 0)?;
    ["setup_ns", "transfer_ns", "sync_ns"]
        .iter()
        .try_fold(compute, |total, k| total.checked_add(row[*k].as_u64()?))
}

fn choose(profile: &Value, key: &str, now: u64) -> Result<Choice, &'static str> {
    if profile["schema"] != 1 || profile["key"] != key || profile["backend"] != "cpu" {
        return Err("profile_mismatch");
    }
    if profile["timestamp"]
        .as_u64()
        .and_then(|t| now.checked_sub(t))
        .is_none_or(|age| age > MAX_AGE)
    {
        return Err("stale_profile");
    }
    let rows = profile["trials"]
        .as_array()
        .filter(|a| a.len() == 4)
        .ok_or("invalid_trials")?;
    let mut best = None;
    let mut seen = [false; 4];
    for row in rows {
        let choice = Choice {
            split: row["split"].as_bool().ok_or("invalid_split")?,
            multi: row["multi"].as_bool().ok_or("invalid_multi")?,
        };
        let index = choice.split as usize * 2 + choice.multi as usize;
        if std::mem::replace(&mut seen[index], true) {
            return Err("duplicate_trial");
        }
        let total = cost(row).ok_or("invalid_timing")?;
        if best.is_none_or(|(t, _)| u128::from(total) * 100 < u128::from(t) * 97) {
            best = Some((total, choice));
        }
    }
    Ok(best.unwrap().1)
}

fn key(
    s: &Session,
    config: Config,
    kernels: Kernels,
    mode: &str,
    prompt: usize,
    limit: usize,
) -> Option<String> {
    let exe = fs::metadata(env::current_exe().ok()?).ok()?;
    let runtime = exe.modified().ok()?.duration_since(UNIX_EPOCH).ok()?;
    let os = fs::read_to_string("/proc/sys/kernel/osrelease").ok()?;
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let cpus = status
        .lines()
        .find(|s| s.starts_with("Cpus_allowed_list:"))?;
    let memory = fs::read_to_string("/proc/meminfo").ok()?;
    let total = memory.lines().find(|s| s.starts_with("MemTotal:"))?;
    let mut controls = std::collections::BTreeMap::new();
    for (name, value) in env::vars_os() {
        let Some(name) = name.to_str() else { continue };
        if name.starts_with("ML2_")
            && !name.starts_with("ML2_HTP_")
            && !name.starts_with("ML2_ADRENO_")
            && !matches!(
                name,
                "ML2_CALIBRATE"
                    | "ML2_DISABLE_HTP"
                    | "ML2_DISABLE_ADRENO"
                    | "ML2_PROFILE"
                    | "ML2_TRACE_IDS"
                    | "ML2_ROUTE_CACHE"
                    | "ML2_PROGRESS"
                    | "ML2_WARMUPS"
                    | "ML2_FORCE_IDS"
            )
        {
            controls.insert(name.to_owned(), value.into_string().ok()?);
        }
    }
    let identity = json!({
        "model": s.model_hash(), "platform": s.tuning_platform()?,
        "cpu": [env::consts::ARCH, env::consts::OS, cpus], "cpu_driver": os.trim(),
        "runtime": [env!("CARGO_PKG_VERSION"), exe.len(), runtime.as_secs(), runtime.subsec_nanos()],
        "precision": env::var("ML2_KV_BITS").unwrap_or_else(|_| "16".into()),
        "shape": [mode, prompt, limit, config.context, config.batch, config.threads],
        "memory": [total, config.reserve_bytes, config.tile_bytes, s.retained_bytes()],
        "kernels": [kernels.stream_weights,kernels.split_decode,kernels.multi_token],
        "controls": controls,
    });
    Some(
        Sha256::digest(identity.to_string())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
    )
}

fn read(path: &Path) -> Result<Value, &'static str> {
    let meta = fs::symlink_metadata(path).map_err(|_| "profile_miss")?;
    if !meta.is_file() || meta.len() > MAX_BYTES {
        return Err("invalid_profile");
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|f| f.take(MAX_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|_| "profile_read_error")?;
    if bytes.len() as u64 > MAX_BYTES {
        return Err("invalid_profile");
    }
    serde_json::from_slice(&bytes).map_err(|_| "invalid_profile")
}

fn save(path: &Path, record: &Value) -> std::io::Result<()> {
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut f = fs::File::create_new(&tmp)?;
    let result = (|| {
        writeln!(f, "{record}")?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

pub struct Request<'a> {
    pub input: Input<'a>,
    pub limit: usize,
    pub config: Config,
    pub kernels: Kernels,
    pub load: Duration,
}

impl Request<'_> {
    pub(super) fn resolve(
        &self,
        s: &mut Session,
        dir: &Path,
        calibrate: bool,
    ) -> Result<(), String> {
        let n = s
            .prompt_ids(self.input, self.limit)
            .map_err(|e| e.to_string())?
            .len();
        if env::var_os("ML2_SPLIT_DECODE").is_some() || env::var_os("ML2_MULTI_TOKEN").is_some() {
            return Err("explicit_cpu_kernels".into());
        }
        if !s
            .tuning_unrestricted(n, self.limit)
            .map_err(|e| e.to_string())?
        {
            return Err("thermal_memory_or_thread_limit".into());
        }
        let mode = match self.input {
            Input::Completion(_) => "complete",
            Input::Chat(_) => "chat",
        };
        let key = key(s, self.config, self.kernels, mode, n, self.limit)
            .ok_or("missing_platform_identity")?;
        let path = dir.join(format!("ml2-cpu-{key}.json"));
        let now = || {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .map_err(|_| "invalid_clock")
        };
        if calibrate {
            let calibration = s
                .calibrate(self.input, self.limit, &AtomicBool::new(false))
                .map_err(|e| e.to_string())?;
            if !s
                .tuning_unrestricted(n, self.limit)
                .map_err(|e| e.to_string())?
            {
                return Err("budget_changed".into());
            }
            let trials: Vec<_> = calibration
                .trials
                .iter()
                .map(|t| {
                    json!({
                        "split":t.settings.decode_split, "multi":t.settings.multi_token_kernel,
                        "setup_ns":self.load.as_nanos(), "execution_ns":t.elapsed.as_nanos(),
                        "transfer_ns":0, "sync_ns":0,
                    })
                })
                .collect();
            let profile =
                json!({"schema":1,"backend":"cpu","key":key,"timestamp":now()?,"trials":trials});
            let selected = choose(&profile, &key, now()?)?;
            fs::create_dir_all(dir)
                .and_then(|_| save(&path, &profile))
                .map_err(|e| e.to_string())?;
            eprintln!(
                "calibrated=cpu key={key} split={} multi={}",
                selected.split, selected.multi
            );
        } else {
            let selected = choose(&read(&path)?, &key, now()?)?;
            s.apply_cpu_profile(n, self.limit, selected.split, selected.multi)
                .map_err(|e| e.to_string())?;
            eprintln!(
                "selected=cpu reason=profile_hit key={key} split={} multi={}",
                selected.split, selected.multi
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn profile() -> Value {
        let rows: Vec<_> = (0..4)
            .map(|i| {
                json!({
                    "split":i>=2, "multi":i%2!=0, "execution_ns":([100,97,80,40][i]),
                    "transfer_ns":if i==3 {25} else {0}, "sync_ns":if i==3 {10} else {0},
                    "setup_ns":if i==3 {5} else {0}
                })
            })
            .collect();
        json!({"schema":1,"backend":"cpu","key":"k","timestamp":100,"trials":rows})
    }
    #[test]
    fn includes_all_costs_and_retains_baseline_on_small_wins() {
        let mut p = profile();
        assert_eq!(
            choose(&p, "k", 100).unwrap(),
            Choice {
                split: true,
                multi: false
            }
        );
        p["trials"][2]["execution_ns"] = json!(120);
        p["trials"][3]["transfer_ns"] = json!(50);
        assert_eq!(
            choose(&p, "k", 100).unwrap(),
            Choice {
                split: false,
                multi: false
            }
        );
        p["trials"][3]["setup_ns"] = json!(u64::MAX);
        assert!(choose(&p, "k", 100).is_err());
    }
    #[test]
    fn stale_corrupt_and_forged_records_never_select_hardware() {
        let mut p = profile();
        for (key, now) in [("k", 99), ("k", 101 + MAX_AGE), ("new", 100)] {
            assert!(choose(&p, key, now).is_err());
        }
        for backend in ["htp", "adreno", "unknown"] {
            p["backend"] = json!(backend);
            assert!(choose(&p, "k", 100).is_err());
        }
        p["backend"] = json!("cpu");
        p["trials"][1] = p["trials"][0].clone();
        assert!(choose(&p, "k", 100).is_err());
    }
}
