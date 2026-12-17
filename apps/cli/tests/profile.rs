//! Exercise the public CLI and its stderr contract in isolated processes.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::process::Command;

fn cli() -> Command {
    let binary = env!("CARGO_BIN_EXE_ml2");
    // Cargo runs the test binary under QEMU, but its children need the same
    // runner on hosts without a system-wide ARM binfmt registration.
    #[cfg(all(target_arch = "aarch64", target_os = "linux", target_env = "musl"))]
    if let Ok(runner) = std::env::var("CARGO_TARGET_AARCH64_UNKNOWN_LINUX_MUSL_RUNNER") {
        let mut parts = runner.split_whitespace();
        let mut command = Command::new(parts.next().expect("empty ARM test runner"));
        command.args(parts).arg(binary);
        return command;
    }
    Command::new(binary)
}

fn run(model: &str, mode: &str, limit: &str) -> (Vec<u8>, Vec<Value>, Vec<u32>) {
    scheduled(model, mode, limit, "dynamic", "4", "4")
}

fn scheduled(
    model: &str,
    mode: &str,
    limit: &str,
    schedule: &str,
    prefill: &str,
    decode: &str,
) -> (Vec<u8>, Vec<Value>, Vec<u32>) {
    let output = cli()
        .args([model, "complete", "The board voted to", limit, "4", "1024"])
        .env("ML2_BACKEND", "cpu")
        .env("ML2_BATCH", "32")
        .env("ML2_PLACEMENT", "os")
        .env("ML2_SCHEDULE", schedule)
        .env("ML2_PREFILL_THREADS", prefill)
        .env("ML2_DECODE_THREADS", decode)
        .env("ML2_SPLIT_DECODE", "1")
        .env("ML2_TUNE", "0")
        .env("ML2_TRACE_IDS", "1")
        .env("ML2_PROFILE", if mode == "off" { "0" } else { "1" })
        .env("ML2_WARMUPS", if mode == "resident" { "2" } else { "0" })
        .env(
            "ML2_TRIM_AFTER_WARMUP",
            if mode == "resident" { "1" } else { "0" },
        )
        .env("ML2_STREAM", if mode == "stream" { "1" } else { "0" })
        .env(
            "ML2_DEFER_RETENTION",
            if mode == "reload" { "1" } else { "0" },
        )
        .output()
        .unwrap();
    let log = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{log}");
    assert_eq!(
        log.lines().filter(|s| s.starts_with("Metrics {")).count(),
        1
    );
    let rows = log
        .lines()
        .filter_map(|line| line.strip_prefix("ml2_profile="))
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let ids = log
        .lines()
        .filter_map(|line| line.strip_prefix("token_id="))
        .map(|s| s.parse().unwrap())
        .collect();
    (output.stdout, rows, ids)
}

#[test]
fn adreno_rejects_inference_before_loading_or_publishing() {
    let output = cli()
        .args(["missing.gguf", "complete", "hello"])
        .env("ML2_BACKEND", "adreno")
        .env("ML2_DISABLE_ADRENO", "0")
        .env("ML2_CALIBRATE", "0")
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("Adreno inference unavailable"));
}

#[test]
fn phase_overrides_cannot_exceed_the_session_budget() {
    for (key, value) in [
        ("ML2_PREFILL_THREADS", "0"),
        ("ML2_DECODE_THREADS", "5"),
        ("ML2_SCHEDULE", "invalid"),
        ("ML2_PLACEMENT", "invalid"),
        ("ML2_ARM_ISA", "invalid"),
    ] {
        let out = cli()
            .args(["missing.gguf", "complete", "abc", "1", "4"])
            .env(key, value)
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8(out.stderr).unwrap().contains(key));
    }
}

#[test]
#[ignore = "requires ML2_SMOL and four available threads"]
fn scheduling_keeps_all_scores_and_labels_the_q8_head() {
    let model = std::env::var("ML2_SMOL").unwrap();
    let (expected, baseline, expected_ids) = run(&model, "fresh", "4");
    for (schedule, prefill, decode) in [
        ("dynamic", "1", "4"),
        ("static", "4", "2"),
        ("static", "3", "1"),
    ] {
        let (output, records, ids) = scheduled(&model, "resident", "4", schedule, prefill, decode);
        assert_eq!(ids, expected_ids);
        assert_eq!(output, expected);
        assert_eq!(records.len(), 3);
        for r in records {
            for (phase, width) in [("prefill", prefill), ("decode", decode)] {
                let p = &r[phase];
                assert_eq!(p["pool_threads"], width.parse::<usize>().unwrap());
                assert_eq!(p["workers"]["capacity"], 4);
                assert_eq!(p["workers"]["rebuilds"], 0);
                assert_eq!(p["schedule"], schedule);
                assert_eq!(p["logits_hash"], baseline[0][phase]["logits_hash"]);
                if schedule == "static" && width != "1" {
                    assert!(p["workers"]["static_jobs"].as_u64().unwrap() > 0);
                }
                check_dispatch(p);
                let rows: u64 = p["kernels"]
                    .as_object()
                    .unwrap()
                    .values()
                    .filter(|k| k["operation"] == "head")
                    .map(|k| {
                        assert_eq!(k["format"], "Q8_0");
                        k["rows"].as_u64().unwrap() * k["calls"].as_u64().unwrap()
                    })
                    .sum();
                assert_eq!(rows, if phase == "prefill" { 49152 } else { 3 * 49152 });
            }
            assert_eq!(r["decode"]["workers"]["width_changes"], 1);
        }
    }
}

// Cross-check the sum of all caller and peer dispatches against the
// decoder's independent projection count. A missing peer loses MACs.
fn check_dispatch(phase: &Value) {
    let macs: u64 = phase["kernels"]
        .as_object()
        .unwrap()
        .values()
        .map(|k| {
            let (bytes, elements) = match k["format"].as_str().unwrap() {
                "Q4_K" => (144, 256),
                "Q6_K" => (210, 256),
                "Q5_0" => (22, 32),
                "Q8_0" => (34, 32),
                other => panic!("unexpected format {other}"),
            };
            let n = |field: &str| k[field].as_u64().unwrap();
            assert_eq!(n("row_bytes") % bytes, 0);
            n("calls") * n("rows") * n("tokens") * (n("row_bytes") / bytes) * elements
        })
        .sum();
    assert!(macs > 0);
    assert_eq!(phase["projection_macs"], macs);
}

#[test]
#[ignore = "requires ML2_SMOL and sufficient RAM for resident weights"]
fn profile_preserves_output_and_separates_reuse_trim_and_streaming() {
    let model = std::env::var("ML2_SMOL").unwrap();
    let (reference, quiet, ids) = run(&model, "off", "4");
    assert!(quiet.is_empty());
    let bytes = std::fs::metadata(&model).unwrap().len();
    let hash = Sha256::digest(reference.strip_suffix(b"\n").unwrap())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let (output, rows, resident_ids) = run(&model, "resident", "4");
    assert_eq!(ids, resident_ids);
    assert_eq!(reference, output);
    assert_eq!(rows.len(), 3);
    for (r, label) in rows.iter().zip(["fresh", "reused", "after_trim"]) {
        assert_eq!(r["lifecycle"], label);
        assert_eq!(r["schema_version"], 1);
        assert_eq!(r["backend"], "cpu");
        assert_eq!(r["output_sha256"], hash);
        assert_eq!(r["streamed_bytes"], 0);
        assert_eq!(
            r["reload_bytes"],
            if label == "after_trim" { bytes } else { 0 }
        );
        assert_eq!(r["resident_at_end"], true);
        assert_eq!(r["first_visible_ms"].is_number(), label == "after_trim");
        for phase in ["prefill", "decode"] {
            assert_eq!(r[phase]["logits_hash"], rows[0][phase]["logits_hash"]);
            check_dispatch(&r[phase]);
            assert!(r[phase]["compute_ms"].as_f64().unwrap() > 0.);
        }
    }
    assert_eq!(rows[0]["open"]["bytes_read"], bytes);
    assert_eq!(rows[1]["load_ms"], 0.);
    assert!(rows[1]["open"].is_null());
    let (streamed, trace, stream_ids) = run(&model, "stream", "4");
    assert_eq!(ids, stream_ids);
    assert_eq!(reference, streamed);
    assert_eq!(trace[0]["reload_bytes"], 0);
    assert!(trace[0]["streamed_bytes"].as_u64().unwrap() > 0);
    assert_eq!(trace[0]["resident_at_end"], false);
}

#[test]
#[ignore = "requires ML2_QWEN (1.7B) and sufficient RAM for resident weights"]
fn qwen_verified_residency_matches_deferred_scores() {
    let model = std::env::var("ML2_QWEN").unwrap();
    let (a, old, ids) = run(&model, "reload", "12");
    let (b, current, trimmed_ids) = run(&model, "resident", "12");
    let (c, fresh, fresh_ids) = run(&model, "fresh", "12");
    assert_eq!(ids.len(), 12);
    assert_eq!(ids, fresh_ids);
    assert_eq!(ids, trimmed_ids);
    assert_eq!(a, b);
    assert_eq!(a, c);
    assert_eq!(fresh[0]["weight_bytes_read"], 0);
    assert_eq!(old[0]["reload_bytes"], 1_107_409_472_u64);
    assert_eq!(current[0]["open"]["bytes_read"], 1_107_409_472_u64);
    assert_eq!(current[0]["weight_bytes_read"], 0);
    assert_eq!(current[1]["weight_bytes_read"], 0);
    assert_eq!(current[2]["reload_bytes"], 1_107_409_472_u64);
    for row in current.iter().chain(&fresh) {
        for phase in ["prefill", "decode"] {
            check_dispatch(&row[phase]);
            assert_eq!(old[0][phase]["logits_hash"], row[phase]["logits_hash"]);
        }
    }
}
