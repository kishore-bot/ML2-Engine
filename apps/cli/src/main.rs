mod bandwidth;
mod frames;
mod hardware;
mod profile;
mod routing;
use ml2_runtime::{Config, Grammar, Input, RequestOptions, Session, StopMatcher};
use std::{
    env,
    io::{self, Write},
    sync::atomic::AtomicBool,
    time::Instant,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args: Vec<_> = env::args().skip(1).collect();
    if args.first().is_some_and(|a| a == "bandwidth") {
        return bandwidth::run(&args[1..]);
    }
    if args.first().is_some_and(|a| a == "hardware") {
        if args.len() != 1 {
            return Err("usage: ml2 hardware".into());
        }
        return hardware::run();
    }
    if !(3..=6).contains(&args.len()) {
        return Err(
            "usage: ml2 hardware | ml2 MODEL.gguf complete|chat TEXT [TOKENS [THREADS [CONTEXT]]]"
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
    if !matches!(args[1].as_str(), "complete" | "chat")
        && !(cfg!(feature = "ablation") && args[1] == "stress")
    {
        return Err("expected complete or chat".into());
    }
    let number = |i: usize| args.get(i).map(|s| s.parse::<usize>()).transpose();
    let limit = number(3)?.unwrap_or(32);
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
        (
            "ML2_ARM_ISA",
            &["auto", "neon", "dotprod", "i8mm", "sve2", "sme2"][..],
        ),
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
    let routing = routing::Policy::read()?;
    let route = routing.backend.as_str();
    let request_options = parse_request_options(|key| env::var_os(key))?;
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
        requested_backend: route.to_owned(),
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
        session.set_repack_budget(bytes);
    }
    if args[2] == "@frames" {
        if !matches!(args[1].as_str(), "complete" | "chat") || route != "cpu" {
            return Err("framed sessions require CPU and complete or chat".into());
        }
        return frames::run(
            &mut session,
            &args[1],
            limit,
            enabled("ML2_TUNE", false),
            &recorder,
        );
    }
    let input = match args[1].as_str() {
        #[cfg(feature = "ablation")]
        "stress" => Input::Completion(&args[2]),
        "complete" => Input::Completion(&args[2]),
        "chat" => Input::Chat(&args[2]),
        _ => return Err("expected complete or chat".into()),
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
    if args[1] == "stress" && route != "cpu" {
        return Err("stress requires a fixed CPU route".into());
    }
    if route == "auto" {
        routing.auto(
            &mut session,
            routing::Request {
                input,
                limit,
                config: cfg,
                kernels,
                load,
            },
        )?;
        if routing.calibrate {
            return Ok(());
        }
    } else if matches!(route, "htp" | "hexagon") {
        let bytes = routing::htp(&mut session, input, limit)?;
        let mut out = io::stdout().lock();
        out.write_all(&bytes)?;
        writeln!(out)?;
        return Ok(());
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
    let mut failure = None;
    let mut published = false;
    let mut delivery = recorder.begin(lifecycle);
    let mut emit = |piece: &[u8]| {
        if let Some(d) = &mut delivery {
            d.piece(piece);
        }
        published |= !piece.is_empty();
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
        if let Some(options) = request_options.as_ref() {
            session.generate_with(input, limit, options, &cancel, |ev| {
                if trace_ids && ev.id != ml2_runtime::NO_TOKEN {
                    eprintln!("token_id={}", ev.id);
                }
                if options.logprobs
                    && let Some(lp) = ev.logprob
                {
                    eprintln!("logprob={}:{lp:.6}", ev.id);
                }
                emit(ev.piece)
            })
        } else {
            session.generate_ids(input, limit, &cancel, |id, piece| {
                if trace_ids {
                    eprintln!("token_id={id}");
                }
                emit(piece)
            })
        }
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
        eprintln!("interrupted=true reason=output_failed retry=false");
        return Err(e.into());
    }
    let report = result.inspect_err(|_| {
        if published {
            eprintln!("interrupted=true reason=generation_failed retry=false");
        }
    })?;
    writeln!(out)?;
    eprintln!("{report:?}");
    recorder.emit(&session, &report, delivery);
    eprintln!(
        "repacked_bytes={} in_place_repacked={} in_place_repacked_bytes={}",
        session.repacked_bytes(),
        session.in_place_repacked(),
        session.in_place_repacked_bytes()
    );
    Ok(())
}

fn parse_request_options(
    get: impl Fn(&str) -> Option<std::ffi::OsString>,
) -> Result<Option<RequestOptions>, Box<dyn std::error::Error>> {
    let parse_flag = |key: &str| -> Result<bool, Box<dyn std::error::Error>> {
        match get(key) {
            None => Ok(false),
            Some(v) => match v.to_str() {
                Some("0") => Ok(false),
                Some("1") => Ok(true),
                _ => Err(format!("{key} expects 0 or 1").into()),
            },
        }
    };
    let parse_val = |key: &str| -> Result<Option<String>, Box<dyn std::error::Error>> {
        match get(key) {
            None => Ok(None),
            Some(v) => v
                .into_string()
                .map(Some)
                .map_err(|_| format!("{key} must be valid UTF-8").into()),
        }
    };
    fn parse_typed<T: std::str::FromStr>(
        key: &str,
        raw: Option<String>,
    ) -> Result<Option<T>, Box<dyn std::error::Error>>
    where
        T::Err: std::fmt::Display,
    {
        match raw {
            None => Ok(None),
            Some(s) => s
                .parse::<T>()
                .map(Some)
                .map_err(|e| format!("{key} invalid value {s:?}: {e}").into()),
        }
    }

    let mut options = RequestOptions::default();
    let mut custom = false;

    if parse_flag("ML2_NO_SPECIAL")? {
        options.parse_special = false;
        custom = true;
    }
    if parse_flag("ML2_NO_BOS")? {
        options.add_bos = false;
        custom = true;
    }
    if parse_flag("ML2_NO_SPEC")? {
        options.no_spec = true;
        custom = true;
    }
    if parse_flag("ML2_LOGPROBS")? {
        options.logprobs = true;
        custom = true;
    }
    if let Some(path) = get("ML2_GRAMMAR") {
        let src = std::fs::read_to_string(&path).map_err(|e| {
            format!(
                "ML2_GRAMMAR failed to read {}: {e}",
                std::path::Path::new(&path).display()
            )
        })?;
        options.grammar =
            Some(Grammar::parse(&src).map_err(|e| format!("ML2_GRAMMAR invalid grammar: {e}"))?);
        custom = true;
    }
    if let Some(stop) = parse_val("ML2_STOP")? {
        options.stop_strings.push(stop);
        StopMatcher::new(options.stop_strings.clone())
            .map_err(|e| format!("ML2_STOP invalid stop string: {e}"))?;
        custom = true;
    }
    if let Some(v) = parse_typed::<f32>("ML2_TEMP", parse_val("ML2_TEMP")?)? {
        options.sampling.temperature = v;
        custom = true;
    }
    if let Some(v) = parse_typed::<usize>("ML2_TOP_K", parse_val("ML2_TOP_K")?)? {
        options.sampling.top_k = v;
        custom = true;
    }
    if let Some(v) = parse_typed::<f32>("ML2_TOP_P", parse_val("ML2_TOP_P")?)? {
        options.sampling.top_p = v;
        custom = true;
    }
    if let Some(v) = parse_typed::<f32>("ML2_MIN_P", parse_val("ML2_MIN_P")?)? {
        options.sampling.min_p = v;
        custom = true;
    }
    if let Some(v) = parse_typed::<f32>("ML2_REPEAT_PENALTY", parse_val("ML2_REPEAT_PENALTY")?)? {
        options.sampling.repeat_penalty = v;
        custom = true;
    }
    if let Some(v) = parse_typed::<usize>("ML2_REPEAT_LAST_N", parse_val("ML2_REPEAT_LAST_N")?)? {
        options.sampling.repeat_last_n = v;
        custom = true;
    }
    if let Some(v) = parse_typed::<u64>("ML2_SEED", parse_val("ML2_SEED")?)? {
        options.sampling.seed = v;
        custom = true;
    }

    if custom {
        options
            .sampling
            .validate()
            .map_err(|e| format!("invalid sampling options: {e}"))?;
        Ok(Some(options))
    } else {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::parse_request_options;
    use std::{collections::HashMap, ffi::OsString};

    fn from_map(
        pairs: &[(&str, &str)],
    ) -> Result<Option<ml2_runtime::RequestOptions>, Box<dyn std::error::Error>> {
        let map: HashMap<String, OsString> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), OsString::from(v)))
            .collect();
        parse_request_options(|key| map.get(key).cloned())
    }

    #[test]
    fn request_options_default_when_unset_or_zero_flags() {
        assert!(from_map(&[]).unwrap().is_none());
        assert!(
            from_map(&[
                ("ML2_NO_SPECIAL", "0"),
                ("ML2_NO_BOS", "0"),
                ("ML2_NO_SPEC", "0"),
                ("ML2_LOGPROBS", "0"),
            ])
            .unwrap()
            .is_none()
        );
    }

    #[test]
    fn request_options_parse_all_switches() {
        let dir = std::env::temp_dir().join(format!("ml2_cli_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let grammar_path = dir.join("yesno.gbnf");
        std::fs::write(&grammar_path, "root ::= \"yes\" | \"no\"\n").unwrap();

        let opts = from_map(&[
            ("ML2_NO_SPECIAL", "1"),
            ("ML2_NO_BOS", "1"),
            ("ML2_NO_SPEC", "1"),
            ("ML2_LOGPROBS", "1"),
            ("ML2_GRAMMAR", grammar_path.to_str().unwrap()),
            ("ML2_STOP", "END"),
            ("ML2_TEMP", "0.7"),
            ("ML2_TOP_K", "40"),
            ("ML2_TOP_P", "0.9"),
            ("ML2_MIN_P", "0.05"),
            ("ML2_REPEAT_PENALTY", "1.1"),
            ("ML2_REPEAT_LAST_N", "32"),
            ("ML2_SEED", "42"),
        ])
        .unwrap()
        .expect("expected custom options");

        let _ = std::fs::remove_file(&grammar_path);
        let _ = std::fs::remove_dir(&dir);

        assert!(!opts.parse_special);
        assert!(!opts.add_bos);
        assert!(opts.no_spec);
        assert!(opts.logprobs);
        assert!(opts.grammar.is_some());
        assert_eq!(opts.stop_strings, vec!["END"]);
        assert_eq!(opts.sampling.temperature, 0.7);
        assert_eq!(opts.sampling.top_k, 40);
        assert_eq!(opts.sampling.top_p, 0.9);
        assert_eq!(opts.sampling.min_p, 0.05);
        assert_eq!(opts.sampling.repeat_penalty, 1.1);
        assert_eq!(opts.sampling.repeat_last_n, 32);
        assert_eq!(opts.sampling.seed, 42);
    }

    #[test]
    fn request_options_reject_invalid_values() {
        for (key, value) in [
            ("ML2_NO_SPECIAL", "true"),
            ("ML2_NO_BOS", "2"),
            ("ML2_NO_SPEC", ""),
            ("ML2_LOGPROBS", "yes"),
            ("ML2_STOP", ""),
            ("ML2_GRAMMAR", "/nonexistent/ml2_missing.gbnf"),
            ("ML2_TEMP", "abc"),
            ("ML2_TEMP", "-0.1"),
            ("ML2_TOP_K", "-1"),
            ("ML2_TOP_P", "0"),
            ("ML2_TOP_P", "1.5"),
            ("ML2_MIN_P", "-0.1"),
            ("ML2_MIN_P", "1.1"),
            ("ML2_REPEAT_PENALTY", "0"),
            ("ML2_REPEAT_LAST_N", "nope"),
            ("ML2_SEED", "nope"),
        ] {
            let err = from_map(&[(key, value)]).unwrap_err();
            let msg = err.to_string();
            assert!(
                msg.contains(key) || msg.contains("sampling"),
                "unexpected error for {key}={value}: {msg}"
            );
        }
    }
}
