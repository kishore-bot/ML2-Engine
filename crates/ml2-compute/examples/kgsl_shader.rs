//! Explicit Adreno A7xx and A8xx shell diagnostics. Never invoked automatically.
use ml2_compute::device::{ShaderCheck, check_shader};
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [name] = args.as_slice() else {
        return ExitCode::FAILURE;
    };
    let op = match name.as_str() {
        "vector" => ShaderCheck::Vector,
        "vector-tail" => ShaderCheck::VectorTail,
        "vector-groups" => ShaderCheck::VectorGroups,
        "residual" => ShaderCheck::Residual,
        "tail" => ShaderCheck::Tail,
        "gate" => ShaderCheck::Gate,
        "matvec" => ShaderCheck::MatVec,
        "rms" => ShaderCheck::RmsNorm,
        "softmax" => ShaderCheck::Softmax,
        "attention" => ShaderCheck::Attention,
        _ => return ExitCode::FAILURE,
    };
    match check_shader(op) {
        Ok(s) => {
            println!(
                "shader={name} verified=true chip_id={:#010x} timestamp={} fallback=false model_dispatches=0",
                s.chip_id, s.timestamp
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!(
                "shader={name} verified=false stage={:?} errno={} fallback=false model_dispatches=0",
                e.stage, e.errno
            );
            ExitCode::FAILURE
        }
    }
}
