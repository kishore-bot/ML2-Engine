//! Explicit, bounded SmolLM2-135M GPU experiment. No automatic backend routing.
use crate::Tokenizer;
use ml_tensor::{gguf::Header, quant};
use ml2_compute::smol::{CONTEXT, Model, VOCAB};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path, time::Instant};
const BYTES: usize = 105454432;
const DIGEST: &str = "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d";

pub fn generate(path: &Path, text: &str, limit: usize, verify: bool) -> Result<Vec<u8>, String> {
    if !cfg!(all(target_os = "android", target_arch = "aarch64")) {
        return Err("requires Android ARM64".into());
    }
    // Upload briefly overlaps two ~515 MiB arenas. Leave additional room
    // for the OS and fail closed when the phone cannot report availability.
    let mem = std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
    let free = mem
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse::<usize>().ok())
        .ok_or("missing available memory")?;
    if free < 1536 * 1024 {
        return Err("insufficient available memory for FP32 GPU experiment".into());
    }
    let start = Instant::now();
    let file = File::open(path).map_err(|e| e.to_string())?;
    if file.metadata().map_err(|e| e.to_string())?.len() != BYTES as u64 {
        return Err("expected SmolLM2 135M Q4_K_M".into());
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(BYTES + 1)
        .map_err(|_| "GGUF allocation failed")?;
    file.take((BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() != BYTES
        || Sha256::digest(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
            != DIGEST
    {
        return Err("unverified checkpoint".into());
    }
    let header = Header::parse(&bytes)?;
    let spans = header.index(bytes.len())?;
    let tokenizer = Tokenizer::load(&header)?;
    let prompt = tokenizer.encode_part(text, true)?;
    if tokenizer.size() != VOCAB
        || limit == 0
        || prompt.is_empty()
        || prompt.len() > CONTEXT
        || limit > CONTEXT + 1 - prompt.len()
    {
        return Err(format!(
            "prompt plus generated input positions must fit {CONTEXT} tokens"
        ));
    }
    let mut model = Model::load(|name, cols, dst| {
        let s = spans
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        if cols != s.cols || dst.len() != s.rows * s.cols {
            return Err(format!("unexpected shape {name}"));
        }
        quant::decode(s.kind, &bytes[s.start..s.start + s.rows * s.stride], dst)?;
        Ok(())
    })?;
    drop(bytes);
    let load = start.elapsed();
    let arena = model.bytes();
    let gpu_start = Instant::now();
    let (run, device) = if verify {
        let run = model.adreno_traced(&prompt, limit)?;
        let device = gpu_start.elapsed();
        let cpu = model.reference(&prompt, limit)?;
        let error = run.verify(&cpu)?;
        eprintln!(
            "verified=true layer_vectors={} logit_vectors={} worst_relative_l2={error:e}",
            run.layers.len(),
            run.logits.len()
        );
        (run, device)
    } else {
        let run = model.adreno(&prompt, limit)?;
        (run, gpu_start.elapsed())
    };
    eprintln!(
        "backend=kgsl fallback=false arena_bytes={arena} prompt_tokens={} tokens={:?} dispatches={} load_ms={:.2} device_ms={:.2} forward_ms={:.2} first_forward_ms={:.2}",
        prompt.len(),
        run.tokens,
        run.dispatches,
        load.as_secs_f64() * 1000.,
        device.as_secs_f64() * 1000.,
        run.elapsed.as_secs_f64() * 1000.,
        run.first.as_secs_f64() * 1000.
    );
    let mut output = Vec::new();
    for id in run.tokens {
        if let Some(piece) = tokenizer.visible_piece(id) {
            output.extend_from_slice(piece)
        }
    }
    Ok(output)
}
