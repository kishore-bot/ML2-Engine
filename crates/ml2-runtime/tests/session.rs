use ml2_runtime::{Config, Error, Input, Session};
use std::sync::atomic::AtomicBool;

#[test]
fn invalid_configuration_precedes_io() {
    let cfg = Config {
        threads: 0,
        ..Config::default()
    };
    assert!(matches!(
        Session::open("missing.gguf", cfg),
        Err(Error::Invalid(_))
    ));
}

#[test]
fn cancellation_precedes_open() {
    let cancelled = AtomicBool::new(true);
    assert!(matches!(
        Session::open_cancellable(
            "missing.gguf",
            Config::default(),
            Default::default(),
            &cancelled
        ),
        Err(Error::Cancelled)
    ));
}

#[test]
#[ignore = "requires ML2_SMOL pointing to the verified SmolLM2 GGUF"]
fn cancel_trim_and_reuse() {
    let path = std::env::var_os("ML2_SMOL").unwrap();
    let cfg = Config {
        threads: 2,
        context: 256,
        ..Config::default()
    };
    let mut session = Session::open(path, cfg).unwrap();
    let prompt = || Input::Completion("The board voted to");
    let cancelled = AtomicBool::new(true);
    assert!(matches!(
        session.generate(prompt(), 8, &cancelled, |_| panic!()),
        Err(Error::Cancelled)
    ));
    let live = AtomicBool::new(false);
    assert!(matches!(
        session.generate(prompt(), 8, &live, |_| false),
        Err(Error::Cancelled)
    ));
    assert!(
        session
            .generate(prompt(), 255, &live, |_| panic!())
            .is_err()
    );
    for i in 0..3 {
        if i == 1 {
            session.enable_profiling();
        }
        if i == 2 {
            session.trim();
            assert_eq!(session.retained_bytes(), 0);
        }
        let mut bytes = Vec::new();
        let metrics = session
            .generate(prompt(), 8, &live, |b| {
                bytes.extend_from_slice(b);
                true
            })
            .unwrap();
        assert_eq!(bytes, b" approve the new policy, which includes a");
        assert_eq!(metrics.generated, 8);
        assert!(metrics.first_token.is_some());
        assert!(metrics.workspace_bytes > 0);
        if i == 0 {
            assert!(metrics.prefill.is_none() && metrics.decode.is_none());
        } else {
            let calls = |p: ml2_runtime::Phases| p.projection_calls.iter().sum::<usize>();
            let first = calls(metrics.prefill.unwrap());
            assert!(first > 0);
            assert_eq!(calls(metrics.decode.unwrap()), 7 * first);
        }
    }
}

#[test]
#[ignore = "requires ML2_LFM pointing to the verified LFM2.5 GGUF"]
fn chat_and_end_of_generation() {
    let mut session = Session::open(
        std::env::var_os("ML2_LFM").unwrap(),
        Config {
            threads: 4,
            context: 512,
            ..Config::default()
        },
    )
    .unwrap();
    let mut answer = Vec::new();
    let m = session
        .generate(
            Input::Chat("What is the capital of France?"),
            12,
            &AtomicBool::new(false),
            |p| {
                answer.extend_from_slice(p);
                true
            },
        )
        .unwrap();
    assert!(m.ended);
    assert!(String::from_utf8(answer).unwrap().contains("Paris"));
}

#[test]
#[ignore = "requires ML2_SMOL pointing to the verified SmolLM2 GGUF"]
fn split_and_tiled_greedy_match_full_logits_across_batches() {
    use ml2_decoder::{CpuSelection, Model};
    use ml2_runtime::{Kernels, sampling};

    let path = std::path::PathBuf::from(std::env::var_os("ML2_SMOL").unwrap());
    let prompt = "The board reviewed the financial report and the mayor requested another meeting. The board voted to";
    let mut cpu = CpuSelection::automatic().settings();
    cpu.threads = 2;
    cpu.decode_split = false;
    cpu.multi_token_kernel = false;
    let mut model = Model::open_for_session(&path, 1 << 20, cpu, 512 << 20, false).unwrap();
    model.enable_phase_timing();
    let vocab = model.request_vocabulary().unwrap();
    let ids = vocab.tokenize(prompt, 128).unwrap();
    let mut request = model.open_request(128, 1, 2, 512 << 20).unwrap();
    for id in ids {
        request.evaluate(&[id as i32]).unwrap();
    }
    let mut reference = Vec::new();
    let mut hashes = Vec::new();
    for i in 0..4 {
        let id = sampling::greedy(request.logits().unwrap()).unwrap();
        reference.extend_from_slice(vocab.piece(id).unwrap());
        if i == 0 || i == 3 {
            hashes.push(request.take_profile().unwrap().logits_hash);
        }
        if i != 3 {
            request.evaluate(&[id as i32]).unwrap();
        }
    }
    drop(request);
    drop(model);
    for stream_weights in [false, true] {
        let mut session = Session::open_with_kernels(
            &path,
            Config {
                threads: 2,
                context: 128,
                batch: 8,
                ..Config::default()
            },
            Kernels {
                multi_token: true,
                split_decode: true,
                stream_weights,
            },
        )
        .unwrap();
        session.enable_profiling();
        let mut output = Vec::new();
        let m = session
            .generate(Input::Completion(prompt), 4, &AtomicBool::new(false), |b| {
                output.extend_from_slice(b);
                true
            })
            .unwrap();
        assert_eq!(output, reference);
        assert_eq!(m.prefill.unwrap().logits_hash, hashes[0]);
        assert_eq!(m.decode.unwrap().logits_hash, hashes[1]);
        for phase in [m.prefill.unwrap(), m.decode.unwrap()] {
            assert!(phase.projection_bytes > 0);
            assert!(phase.workers.chunks >= phase.workers.jobs);
            if m.final_threads > 1 {
                assert!(phase.workers.jobs > 0);
            }
        }
        if stream_weights {
            assert!(m.weight_bytes_read > 0);
            assert!(m.retained_bytes <= 1 << 20);
        }
    }
}

#[test]
#[ignore = "requires ML2_SMOL"]
fn panel_budget_trim_stream() {
    let path = std::env::var_os("ML2_SMOL").unwrap();
    let cfg = Config {
        threads: 2,
        context: 256,
        batch: 4,
        ..Config::default()
    };
    let generate = |s: &mut Session| {
        let mut bytes = Vec::new();
        let m = s
            .generate(
                Input::Completion("The board voted to"),
                16,
                &AtomicBool::new(false),
                |b| {
                    bytes.extend_from_slice(b);
                    true
                },
            )
            .unwrap();
        (
            bytes,
            m.prefill.unwrap().logits_hash,
            m.decode.unwrap().logits_hash,
            m.decode.unwrap(),
        )
    };
    let mut s = Session::open(&path, cfg).unwrap();
    s.enable_profiling();
    let oracle = generate(&mut s);
    let verify = |s: &mut Session| {
        let (text, pre, dec, profile) = generate(s);
        assert_eq!(text, oracle.0);
        assert_eq!((pre, dec), (oracle.1, oracle.2));
        profile
    };
    s.set_repack_budget(8 << 20);
    assert!(verify(&mut s).panel_calls > 0);
    let bytes = s.repacked_bytes();
    assert!((1..=8 << 20).contains(&bytes));
    verify(&mut s);
    assert_eq!(s.repacked_bytes(), bytes);
    s.trim();
    assert_eq!(s.retained_bytes(), 0);
    drop(s);
    let mut s = Session::open_with_kernels(
        path,
        cfg,
        ml2_runtime::Kernels {
            stream_weights: true,
            ..ml2_runtime::Kernels::default()
        },
    )
    .unwrap();
    s.set_repack_budget(8 << 20);
    s.enable_profiling();
    assert_eq!(verify(&mut s).panel_calls, 0);
    assert_eq!(s.repacked_bytes(), 0);
}

#[test]
#[ignore = "requires ML2_SMOL"]
fn calibration_restores_session_and_profiling() {
    let mut s = Session::open(
        std::env::var_os("ML2_SMOL").unwrap(),
        Config {
            threads: 2,
            context: 256,
            ..Config::default()
        },
    )
    .unwrap();
    let prompt = || Input::Completion("The board voted to");
    assert!(matches!(
        s.calibrate(prompt(), 2, &AtomicBool::new(true)),
        Err(Error::Cancelled)
    ));
    let live = AtomicBool::new(false);
    let report = s.calibrate(prompt(), 2, &live).unwrap();
    assert_eq!(report.trials.len(), 4);
    assert_eq!(report.selected.threads, 2);
    let mut output = Vec::new();
    let metrics = s
        .generate(prompt(), 8, &live, |b| {
            output.extend_from_slice(b);
            true
        })
        .unwrap();
    assert!(metrics.prefill.is_none() && metrics.decode.is_none());
    assert_eq!(output, b" approve the new policy, which includes a");
}

#[test]
#[ignore = "requires ML2_SMOL"]
fn prefix_keeps_state_and_invalidates_logits() {
    use ml2_decoder::{CpuSelection, Model};
    let path = std::path::PathBuf::from(std::env::var_os("ML2_SMOL").unwrap());
    let mut cpu = CpuSelection::automatic().settings();
    cpu.threads = 2;
    cpu.multi_token_kernel = true;
    let mut model = Model::open_for_session(&path, 1 << 20, cpu, 512 << 20, false).unwrap();
    let ids = [504, 4411, 17845, 288, 25312, 260, 725, 2983];
    let score = |model: &mut Model, prefix: bool| {
        let mut request = model.open_request(16, 8, 2, 512 << 20).unwrap();
        request.evaluate(&ids[..2]).unwrap();
        assert!(!request.logits().unwrap().is_empty());
        if prefix {
            request.append_prefix(&ids[2..6]).unwrap();
            assert!(request.logits().is_err());
            assert!(request.greedy_token().is_err());
        } else {
            request.evaluate(&ids[2..6]).unwrap();
        }
        request.evaluate(&ids[6..]).unwrap();
        request
            .logits()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    let reference = score(&mut model, false);
    let actual = score(&mut model, true);
    assert_eq!(actual.len(), reference.len());
    assert!(actual == reference);
}

#[test]
#[ignore = "requires ML2_SMOL pointing to the verified SmolLM2 GGUF"]
fn ngram_speculation_matches_plain_greedy() {
    let path = std::env::var_os("ML2_SMOL").unwrap();
    let cfg = Config {
        threads: 2,
        context: 512,
        ..Config::default()
    };
    let mut session = Session::open(path, cfg).unwrap();
    let mut run = |prompt: &str, switch: Option<&str>| {
        // SAFETY: this is the only test in this binary that touches the variable
        // and it is ignored by default; run it alone.
        unsafe {
            match switch {
                Some(v) => std::env::set_var("ML2_SPEC_NGRAM", v),
                None => std::env::remove_var("ML2_SPEC_NGRAM"),
            }
        }
        let mut out = Vec::new();
        session
            .generate_ids(
                Input::Completion(prompt),
                96,
                &AtomicBool::new(false),
                |id, _| {
                    out.push(id);
                    true
                },
            )
            .unwrap();
        out
    };
    for prompt in [
        "one two three four one two three four one two three four one two three",
        "The board voted to approve the budget and then",
    ] {
        let plain = run(prompt, Some("0"));
        assert!(!plain.is_empty());
        for n in ["2", "4", "8"] {
            assert_eq!(run(prompt, Some(n)), plain, "n={n} prompt={prompt}");
        }
    }
    unsafe { std::env::remove_var("ML2_SPEC_NGRAM") };
}

/// A shared prompt start from a file gives the reply of a cold request. Also
/// prints the times, so it doubles as the measurement on a phone.
#[test]
#[ignore = "needs ML2_PREFIX_MODEL, a GGUF file"]
fn a_prepared_prefix_gives_the_reply_of_a_cold_request() {
    let model = std::env::var_os("ML2_PREFIX_MODEL").unwrap();
    let file = std::env::temp_dir().join(format!("ml2-prepared-{}.bin", std::process::id()));
    let system = "You are the assistant of a small library. Answer politely and in short \
        sentences. Give the shelf number when a book is available, and offer to reserve it when \
        it is not. Never invent a title. When a question is not about books, opening hours or \
        membership, say that you can only help with the library. The library opens at nine and \
        closes at six, and is closed on Sunday. Members may borrow six books for three weeks. "
        .repeat(2);
    let prompt = format!("{system}Question: When does the library open on Monday? Answer:");
    let live = AtomicBool::new(false);
    let open = || {
        let mut session = Session::open(&model, Config::default()).unwrap();
        session.set_prefix_reuse(true);
        session
    };
    let run = |session: &mut Session| {
        let mut out = Vec::new();
        let m = session
            .generate(Input::Completion(&prompt), 24, &live, |piece| {
                out.extend_from_slice(piece);
                true
            })
            .unwrap();
        (out, m.first_token.unwrap(), session.reused_tokens())
    };
    let cold = run(&mut open());
    assert_eq!(cold.2, 0);
    println!("cold first_token={:?}", cold.1);
    for (round, loaded) in [(0, false), (1, true), (2, true)] {
        let mut session = open();
        let start = std::time::Instant::now();
        let ready = session
            .prepare_prefix(Input::Completion(&system), &file, &live)
            .unwrap();
        let spent = start.elapsed();
        assert_eq!((ready.loaded, ready.stored), (loaded, !loaded));
        let warm = run(&mut session);
        println!(
            "round {round} loaded={} tokens={} prepare={spent:?} first_token={:?} file={}",
            ready.loaded,
            ready.tokens,
            warm.1,
            std::fs::metadata(&file).unwrap().len()
        );
        assert_eq!(warm.0, cold.0);
        assert!(ready.tokens > 0 && warm.2 == ready.tokens);
    }
    std::fs::remove_file(&file).unwrap();
}
