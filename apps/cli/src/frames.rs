//! Local pipe protocol for callers without a Rust Session handle.
//! Little-endian u32 byte lengths, followed by exactly that many bytes.
use ml2_runtime::{Input, Session};
use sha2::{Digest, Sha256};
use std::{
    io::{self, Read, Write},
    sync::atomic::AtomicBool,
    time::Instant,
};

fn read_frame(reader: &mut impl Read) -> io::Result<Option<String>> {
    let mut len = [0; 4];
    if reader.read(&mut len[..1])? == 0 {
        return Ok(None);
    }
    reader.read_exact(&mut len[1..])?;
    let n = u32::from_le_bytes(len) as usize;
    if !(1..=1 << 20).contains(&n) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid request length",
        ));
    }
    let mut buf = vec![0; n];
    reader.read_exact(&mut buf)?;
    String::from_utf8(buf)
        .map(Some)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}
pub fn run(
    s: &mut Session,
    mode: &str,
    limit: usize,
    tune: bool,
    recorder: &super::profile::Recorder,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut stdin = io::stdin().lock();
    let mut out = io::stdout().lock();
    let cancel = AtomicBool::new(false);
    let mut first = true;
    // Only the explicit evaluation mode may expose rejected model output.
    let audit = mode == "summarize" && std::env::var("ML2_SUMMARY_AUDIT").as_deref() == Ok("1");
    let mut index = 0usize;
    while let Some(text) = read_frame(&mut stdin)? {
        let start = audit.then(Instant::now);
        let formatted;
        let input = match mode {
            "chat" => Input::Chat(&text),
            "complete" => Input::Completion(&text),
            "summarize" if !text.trim().is_empty() => {
                formatted = super::summary::prompt(&text, s.model_hash());
                Input::Chat(&formatted)
            }
            _ => return Err("invalid framed mode or blank document".into()),
        };
        let calibrated = first && tune && limit >= 2 && s.prompt_ids(input, limit)?.len() <= 64;
        if calibrated {
            eprintln!(
                "calibration={:?}",
                s.calibrate(input, limit.min(8), &cancel)?
            );
        }
        let mut delivery = recorder.begin(if calibrated {
            "calibrated"
        } else if first {
            "fresh"
        } else {
            "reused"
        });
        first = false;
        let mut buffer = Vec::new();
        let metrics = s.generate(input, limit, &cancel, |piece| {
            if let Some(d) = &mut delivery {
                d.piece(piece);
            }
            buffer.extend_from_slice(piece);
            true
        })?;
        let raw_ready = start.map(|t| t.elapsed());
        let review = (mode == "summarize").then(|| super::summary::inspect(&text, &buffer));
        let answer = if let Some(review) = &review {
            eprintln!("summary_mode={}", review.mode);
            review.answer().as_bytes()
        } else {
            &buffer
        };
        let n = u32::try_from(answer.len())?;
        out.write_all(&n.to_le_bytes())?;
        out.write_all(answer)?;
        out.flush()?;
        let flushed = start.map(|t| t.elapsed());
        if n > 0
            && let Some(d) = &mut delivery
        {
            d.visible();
        }
        if let (Some(review), Some(raw), Some(flush)) = (review, raw_ready, flushed) {
            let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
            let record = serde_json::json!({
                "version": 1, "index": index, "model_sha256": s.model_hash(),
                "source_sha256": hex(&Sha256::digest(text.as_bytes())),
                "raw": String::from_utf8_lossy(&buffer),
                "invalid_utf8_hex": std::str::from_utf8(&buffer).is_err().then(|| hex(&buffer)),
                "proposed": review.proposed, "extract": review.extract,
                "extract_spans": review.evidence, "mode": review.mode,
                "prompt_tokens": metrics.prompt_tokens, "generated": metrics.generated,
                "ended": metrics.ended, "threads": metrics.final_threads,
                "first_token_ms": metrics.first_token.map(|v| v.as_secs_f64()*1000.),
                "raw_ready_ms": raw.as_secs_f64()*1000., "delivered_ms": flush.as_secs_f64()*1000.,
            });
            eprintln!("ml2_summary_audit={record}");
            index += 1;
        }
        recorder.emit(s, &metrics, delivery);
        eprintln!("{metrics:?}");
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn truncated_frames_do_not_become_prompts() {
        for raw in [
            b"".as_slice(),
            b"\x01",
            b"\0\0\0\0",
            b"\x01\0\0\0",
            b"\x01\0\0\0\xff",
            b"\xff\xff\xff\xff",
        ] {
            if raw.is_empty() {
                assert!(read_frame(&mut &raw[..]).unwrap().is_none());
            } else {
                assert!(read_frame(&mut &raw[..]).is_err());
            }
        }
        let mut stream = &b"\x02\0\0\0hi\x01\0\0\0a"[..];
        assert_eq!(read_frame(&mut stream).unwrap().unwrap(), "hi");
        assert_eq!(read_frame(&mut stream).unwrap().unwrap(), "a");
    }
}
