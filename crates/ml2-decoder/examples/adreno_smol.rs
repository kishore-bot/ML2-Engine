//! Direct KGSL only. Run under the device thermal watchdog.
use std::{
    io::{self, Write},
    path::Path,
};
fn main() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [path, prompt, tokens, mode] = args.as_slice() else {
        return Err("usage: adreno_smol MODEL PROMPT TOKENS --verify|--gpu".into());
    };
    let verify = match mode.as_str() {
        "--verify" => true,
        "--gpu" => false,
        _ => return Err("choose --verify or --gpu".into()),
    };
    let result = ml2_decoder::adreno::generate(
        Path::new(path),
        prompt,
        tokens.parse().map_err(|_| "invalid token count")?,
        verify,
    )?;
    io::stdout().write_all(&result).map_err(|e| e.to_string())
}
