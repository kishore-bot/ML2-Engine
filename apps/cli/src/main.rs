mod frames;
mod profile;
mod routing;
mod summary;
use ml2_runtime::{Config, Input, Session};
use std::{
    env,
    io::{self, Write},
    sync::atomic::AtomicBool,
    time::Instant,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    if !(3..=6).contains(&args.len()) {
        return Err(
            "usage: ml2 MODEL.gguf complete|chat|summarize TEXT [TOKENS [THREADS [CONTEXT]]]"
                .into(),
        );
    }
    if args[2] == "@stdin" {
        use std::io::Read;
        let mut bytes = Vec::new();
        io::stdin().take(1_048_577).read_to_end(&mut bytes)?;
        if bytes.len() > 1_048_576 {
            return Err("input over 1 MiB".into());
        }
        args[2] = String::from_utf8(bytes)?;
    }
    let summary = args[1] == "summarize";
    let number = |i: usize| args.get(i).map(|s| s.parse::<usize>()).transpose();
    let limit = number(3)?.unwrap_or(if summary { 96 } else { 32 });
    let mut cfg = Config::default();
    if let Some(n) = number(4)? {
        cfg.threads = n;
    }
    if let Some(n) = number(5)? {
        cfg.context = n;
        cfg.batch = cfg.batch.min(n);
    }
    if let Ok(batch) = env::var("ML2_BATCH") {
        cfg.batch = batch.parse()?;
    }
    let phase_width = |key| -> Result<usize, Box<dyn std::error::Error>> {
        let n = match env::var(key) {
            Ok(value) => value.parse::<usize>()?,
            Err(env::VarError::NotPresent) => cfg.threads,
            Err(e) => return Err(e.into()),
        };
        if !(1..=cfg.threads).contains(&n) {
            return Err(format!("{key} must be within 1..={}", cfg.threads).into());
        }
        Ok(n)
    };
    let prefill_threads = phase_width("ML2_PREFILL_THREADS")?;
    let decode_threads = phase_width("ML2_DECODE_THREADS")?;
    for (key, options) in [
        ("ML2_SCHEDULE", &["dynamic", "static"][..]),
        ("ML2_PLACEMENT", &["os", "fast", "pinned"][..]),
        ("ML2_ARM_ISA", &["auto", "neon", "dotprod", "i8mm"][..]),
    ] {
        if let Some(value) = env::var_os(key)
            && !value.to_str().is_some_and(|v| options.contains(&v))
        {
            return Err(format!("{key} expects one of {options:?}").into());
        }
    }
    #[cfg(feature = "ablation")]
    eprintln!("ablation={}", ml2_runtime::selected_ablation()?);
    #[cfg(not(feature = "ablation"))]
    if env::var_os("ML2_DISABLE").is_some() {
        return Err("ML2_DISABLE requires a build with --features ablation".into());
    }
    let route = env::var("ML2_BACKEND").unwrap_or_else(|_| "cpu".into());
    let mut adreno = match env::var("ML2_BACKEND") {
        Err(env::VarError::NotPresent) => false,
        Ok(v) if v == "cpu" => false,
        Ok(v) if v == "adreno" => true,
        Ok(v) if matches!(v.as_str(), "auto" | "htp" | "hexagon") => false,
        _ => return Err("ML2_BACKEND must be cpu, auto, adreno or htp".into()),
    };
    #[cfg(not(all(feature = "adreno", any(target_os = "linux", target_os = "android"))))]
    if adreno {
        return Err("use a Linux or Android build with --features adreno".into());
    }
    let profiling = env::var("ML2_PROFILE").as_deref() == Ok("1");
    let before_open = profiling.then(profile::Counters::sample);
    let start = Instant::now();
    let auto = ml2_runtime::Kernels::for_host(cfg.threads);
    let enabled = |name: &str, default: bool| env::var(name).map_or(default, |s| s == "1");
    let kernels = ml2_runtime::Kernels {
        stream_weights: env::var("ML2_STREAM").as_deref() == Ok("1"),
        split_decode: enabled("ML2_SPLIT_DECODE", auto.split_decode),
        multi_token: enabled("ML2_MULTI_TOKEN", auto.multi_token),
    };
    if enabled("ML2_ARM_REFERENCE", false) && route != "cpu" {
        return Err("ARM reference arithmetic requires the fixed CPU backend".into());
    }
    if adreno && kernels.stream_weights {
        return Err("Adreno needs resident weights. Disable ML2_STREAM.".into());
    }
    let policy = match env::var("ML2_MEMORY_POLICY").as_deref() {
        Ok("capacity") | Err(env::VarError::NotPresent) => ml2_runtime::MemoryPolicy::Capacity,
        Ok("performance") => ml2_runtime::MemoryPolicy::Performance,
        Ok("auto") => ml2_runtime::MemoryPolicy::Automatic,
        _ => return Err("invalid ML2_MEMORY_POLICY".into()),
    };
    let alternatives = env::var_os("ML2_MODEL_ALTERNATIVES")
        .map(|p| env::split_paths(&p).collect::<Vec<_>>())
        .unwrap_or_default();
    let (mut session, chosen) = Session::open_candidates(
        std::path::Path::new(&args[0]),
        &alternatives,
        cfg,
        kernels,
        policy,
    )?;
    session.set_phase_threads(prefill_threads, decode_threads)?;
    if chosen != std::path::Path::new(&args[0]) {
        eprintln!("alternate_model_selected=true policy={policy:?}");
    }
    let load = start.elapsed();
    let recorder = profile::Recorder {
        threads: cfg.threads,
        load,
        requested_backend: route.clone(),
        enabled: profiling,
        open_io: before_open.map(|c| c.delta()),
    };
    eprintln!(
        "load_ms={:.2} sha256={}",
        load.as_secs_f64() * 1000.,
        session.model_hash()
    );
    #[cfg(target_arch = "aarch64")]
    {
        let (decode, gemm, cache, bytes) = session.arm_config();
        eprintln!(
            "arm_config decode={} gemm={} cache={} l1_bytes={}",
            u8::from(decode),
            u8::from(gemm),
            u8::from(cache),
            bytes.unwrap_or_default()
        );
    }
    session.set_ggml_repack(enabled("ML2_GGML_REPACK", false))?;
    if recorder.enabled {
        eprintln!(
            "cpu_arch={} requested_threads={} kernels={kernels:?}",
            env::consts::ARCH,
            cfg.threads
        );
        session.enable_profiling();
    }
    if let Ok(mib) = env::var("ML2_REPACK_MIB") {
        let bytes = mib
            .parse::<usize>()?
            .checked_mul(1 << 20)
            .ok_or("repack size overflow")?;
        if adreno && bytes != 0 {
            return Err("Adreno and CPU repacking use exclusive weight caches".into());
        }
        session.set_repack_budget(bytes);
    }
    if args[2] == "@frames" {
        if !matches!(args[1].as_str(), "complete" | "chat" | "summarize") || route != "cpu" {
            return Err("framed sessions require CPU and complete, chat or summarize".into());
        }
        return frames::run(
            &mut session,
            &args[1],
            limit,
            enabled("ML2_TUNE", false),
            &recorder,
        );
    }
    let formatted;
    let input = match args[1].as_str() {
        "summarize" if !args[2].trim().is_empty() => {
            formatted = summary::prompt(&args[2], session.model_hash());
            Input::Chat(&formatted)
        }
        #[cfg(feature = "ablation")]
        "stress" => Input::Completion(&args[2]),
        "complete" => Input::Completion(&args[2]),
        "chat" => Input::Chat(&args[2]),
        _ => return Err("expected complete, chat or a nonempty document for summarize".into()),
    };
    if enabled("ML2_REPLAY", false) {
        if route != "cpu" || !matches!(args[1].as_str(), "complete" | "chat") {
            return Err("replay needs CPU completion or chat".into());
        }
        let targets = env::var("ML2_FORCE_IDS").map_or(Ok(Vec::new()), |s| {
            s.split(',')
                .map(str::parse::<usize>)
                .collect::<Result<Vec<_>, _>>()
        })?;
        eprintln!("prompt_ids={:?}", session.prompt_ids(input, limit)?);
        eprintln!("stop_ids={:?}", session.stop_ids());
        eprintln!("bos={}", session.bos_id().map_or(-1, |id| id as i64));
        session.replay(
            input,
            limit,
            &targets,
            &AtomicBool::new(false),
            |item, _| {
                println!(
                    "{} {} {} {} {} {} {} {:016x}",
                    item.index,
                    item.best,
                    item.second,
                    item.score,
                    item.margin,
                    item.forced,
                    item.forced_score,
                    item.hash
                );
                true
            },
        )?;
        return Ok(());
    }
    if env::var("ML2_TUNE").as_deref() == Ok("1") {
        let report = session.calibrate(input, limit.min(8), &AtomicBool::new(false))?;
        eprintln!("calibration={report:?}");
    }
    #[cfg(feature = "ablation")]
    if args[1] == "stress" && route != "cpu" && route != "adreno" {
        return Err("stress requires a fixed CPU or Adreno route".into());
    }
    if route == "auto" || route == "htp" || route == "hexagon" {
        match routing::select(
            &mut session,
            input,
            limit,
            &route,
            cfg.threads,
            kernels.stream_weights,
        )? {
            routing::Route::Cpu => {}
            routing::Route::Adreno => adreno = true,
            routing::Route::Htp(bytes) => {
                let mut out = io::stdout().lock();
                if summary {
                    let (answer, kind) = summary::checked(&args[2], &bytes);
                    eprintln!("summary_mode={kind}");
                    out.write_all(answer.as_bytes())?;
                } else {
                    out.write_all(&bytes)?;
                }
                writeln!(out)?;
                return Ok(());
            }
        }
    } else if adreno {
        routing::attach(&mut session)?;
        use ml2_runtime::GpuPhases;
        session.set_gpu_phases(match env::var("ML2_ADRENO_PHASE").as_deref() {
            Ok("prefill") => GpuPhases::Prefill,
            Ok("decode") => GpuPhases::Decode,
            Ok("both") | Err(env::VarError::NotPresent) => GpuPhases::Both,
            _ => return Err("ML2_ADRENO_PHASE expects prefill, decode or both".into()),
        });
    }
    // Reuse only verified weights and session resources. Each request starts
    // with a fresh sequence. Keep stdout reserved for the final completion.
    let warmups = env::var("ML2_WARMUPS").map_or(Ok(0), |s| s.parse::<usize>())?;
    if warmups > 8 {
        return Err("ML2_WARMUPS must be in 0..=8".into());
    }
    let trim = enabled("ML2_TRIM_AFTER_WARMUP", false);
    if trim && (warmups == 0 || route != "cpu") {
        return Err("ML2_TRIM_AFTER_WARMUP needs a CPU session with warmups".into());
    }
    let mut lifecycle = if session.last_profile().is_some() {
        "calibrated"
    } else {
        "fresh"
    };
    for index in 0..warmups {
        let mut delivery = recorder.begin(lifecycle);
        let m = session.generate(input, limit, &AtomicBool::new(false), |piece| {
            if let Some(d) = &mut delivery {
                d.piece(piece);
            }
            true
        })?;
        recorder.emit(&session, &m, delivery);
        lifecycle = "reused";
        eprintln!(
            "warmup={} first={:?} elapsed={:?} generated={} read_bytes={}",
            index + 1,
            m.first_token,
            m.elapsed,
            m.generated,
            m.weight_bytes_read
        );
    }
    if trim {
        session.trim();
        lifecycle = "after_trim";
    }
    let trace_ids = enabled("ML2_TRACE_IDS", false);
    if trace_ids {
        eprintln!("prompt_ids={:?}", session.prompt_ids(input, limit)?);
    }
    let mut out = io::stdout().lock();
    let mut candidate = Vec::new();
    let mut failure = None;
    let mut delivery = recorder.begin(lifecycle);
    let mut emit = |piece: &[u8]| {
        if let Some(d) = &mut delivery {
            d.piece(piece);
        }
        if summary {
            candidate.extend_from_slice(piece);
            return true;
        }
        if let Err(e) = out.write_all(piece).and_then(|_| out.flush()) {
            failure = Some(e);
            return false;
        }
        if !piece.is_empty()
            && let Some(d) = &mut delivery
        {
            d.visible();
        }
        true
    };
    let cancel = AtomicBool::new(false);
    let mut produce = |session: &mut Session| {
        session.generate_ids(input, limit, &cancel, |id, piece| {
            if trace_ids {
                eprintln!("token_id={id}");
            }
            emit(piece)
        })
    };
    #[cfg(feature = "ablation")]
    let result = if args[1] == "stress" {
        eprintln!("benchmark_only=fixed_length_stop_ids_masked");
        session.stress(input, limit, &cancel, &mut emit)
    } else {
        produce(&mut session)
    };
    #[cfg(not(feature = "ablation"))]
    let result = produce(&mut session);
    if let Some(e) = failure {
        return Err(e.into());
    }
    let report = result?;
    if summary {
        let (answer, kind) = summary::checked(&args[2], &candidate);
        eprintln!("summary_mode={kind}");
        out.write_all(answer.as_bytes())?;
        out.flush()?;
        if !answer.is_empty()
            && let Some(d) = &mut delivery
        {
            d.visible();
        }
    }
    writeln!(out)?;
    if adreno {
        if let (Some(p), Some(d)) = (&report.prefill, &report.decode) {
            eprintln!(
                "adreno_calls={} adreno_failures={}",
                p.accelerator_calls + d.accelerator_calls,
                p.accelerator_failures + d.accelerator_failures
            );
        }
        eprintln!(
            "adreno_attached_after_request={}",
            session.has_accelerator()
        );
    }
    eprintln!("{report:?}");
    recorder.emit(&session, &report, delivery);
    eprintln!("repacked_bytes={}", session.repacked_bytes());
    Ok(())
}
