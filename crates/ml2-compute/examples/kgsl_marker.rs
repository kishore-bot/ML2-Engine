//! Standalone opt-in KGSL diagnostic. Never runs during inference.
use ml2_compute::device::{check_submission, probe};
use std::process::ExitCode;

fn main() -> ExitCode {
    if !std::env::args_os().skip(1).eq(["--submit-marker"]) {
        eprintln!("usage: kgsl_marker --submit-marker");
        return ExitCode::FAILURE;
    }
    eprintln!("probe={:?}", probe());
    match check_submission() {
        Ok(s) => {
            println!(
                "marker_verified=true chip_id={:#010x} timestamp={} shader_dispatches=0 model_dispatches=0 fallback=false",
                s.chip_id, s.timestamp
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!(
                "marker_verified=false stage={:?} errno={} shader_dispatches=0 model_dispatches=0 fallback=false",
                e.stage, e.errno
            );
            ExitCode::FAILURE
        }
    }
}
