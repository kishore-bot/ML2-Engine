//! Confirm that diagnostics stay off the normal summary pipe.
use std::io::Write;
use std::process::{Command, Stdio};

#[test]
#[ignore = "requires ML2_SMOL"]
fn framed_audit_is_opt_in_and_preserves_checked_answers() {
    let model = std::env::var_os("ML2_SMOL").unwrap();
    let docs = ["Café repairs start on 4 June.", "No tickets are available."];
    let run = |audit: bool| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_ml2"));
        cmd.arg(&model)
            .args(["summarize", "@frames", "3", "2", "512"])
            .env("ML2_BACKEND", "cpu")
            .env_remove("ML2_SUMMARY_AUDIT")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if audit {
            cmd.env("ML2_SUMMARY_AUDIT", "1");
        }
        let mut child = cmd.spawn().unwrap();
        let mut input = child.stdin.take().unwrap();
        for doc in docs {
            input.write_all(&(doc.len() as u32).to_le_bytes()).unwrap();
            input.write_all(doc.as_bytes()).unwrap();
        }
        drop(input);
        let output = child.wait_with_output().unwrap();
        let log = String::from_utf8(output.stderr).unwrap();
        assert!(output.status.success(), "{log}");
        let traces: Vec<serde_json::Value> = log
            .lines()
            .filter_map(|s| s.strip_prefix("ml2_summary_audit="))
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        (output.stdout, traces)
    };
    let (plain, quiet) = run(false);
    assert!(quiet.is_empty());
    let (audited, traces) = run(true);
    assert_eq!(plain, audited);
    assert_eq!(traces.len(), docs.len());
    let mut bytes = audited.as_slice();
    for (i, r) in traces.iter().enumerate() {
        let n = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        let answer = std::str::from_utf8(&bytes[4..4 + n]).unwrap();
        bytes = &bytes[4 + n..];
        assert_eq!(r["index"], i);
        assert_eq!(r["mode"], "source_extract");
        assert_eq!(r["extract"], docs[i]);
        assert_eq!(answer, docs[i]);
        assert_eq!(r["extract_spans"][0][1], docs[i].len());
        assert!(r["delivered_ms"].as_f64().unwrap() >= r["raw_ready_ms"].as_f64().unwrap());
    }
    assert!(bytes.is_empty());
}
