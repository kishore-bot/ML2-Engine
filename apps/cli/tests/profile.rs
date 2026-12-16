//! Exercise the public CLI and its stderr contract in isolated processes.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::process::Command;

fn run(model: &str, mode: &str, limit: &str) -> (Vec<u8>, Vec<Value>, Vec<u32>) {
    let output = Command::new(env!("CARGO_BIN_EXE_ml2"))
        .args([model, "complete", "The board voted to", limit, "4", "1024"])
        .env("ML2_BACKEND", "cpu")
        .env("ML2_BATCH", "32")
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
