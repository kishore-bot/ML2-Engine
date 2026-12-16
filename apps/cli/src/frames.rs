//! Local pipe protocol for callers without a Rust Session handle.
//! Little-endian u32 byte lengths, followed by exactly that many bytes.
use ml2_runtime::{Input, Session};
use std::{
    io::{self, Read, Write},
    sync::atomic::AtomicBool,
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
    while let Some(text) = read_frame(&mut stdin)? {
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
        if mode == "summarize" {
            let (answer, kind) = super::summary::checked(&text, &buffer);
            eprintln!("summary_mode={kind}");
            buffer = answer.into_bytes();
        }
        let n = u32::try_from(buffer.len())?;
        out.write_all(&n.to_le_bytes())?;
        out.write_all(&buffer)?;
        out.flush()?;
        if n > 0
            && let Some(d) = &mut delivery
        {
            d.visible();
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
