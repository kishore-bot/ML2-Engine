//! Run CPU checks, export offline shader bytes, or probe with no fallback.
use ml2_compute::{
    device,
    kernel::{
        Kernel, Target,
        a8xx::{ElementwiseF32, Inference},
    },
    simulator::{Arguments, CpuSimulator, Launch},
};
use std::{fs::File, io::Write, process::ExitCode};

fn main() -> ExitCode {
    let kernel = Kernel::vector_add();
    let mut args = std::env::args_os().skip(1);
    let mode = args.next();
    let target = match (
        mode.as_deref().and_then(|s| s.to_str()),
        args.next(),
        args.next(),
    ) {
        (
            Some(
                op @ ("emit-a8xx" | "emit-residual-f32" | "emit-gate-f32" | "emit-matvec-f32"
                | "emit-rms-f32" | "emit-softmax-f32"),
            ),
            Some(path),
            None,
        ) => {
            let encoded = match op {
                "emit-residual-f32" => Ok(ElementwiseF32::ResidualAdd.emit_a8xx()),
                "emit-gate-f32" => Ok(ElementwiseF32::GateProduct.emit_a8xx()),
                "emit-matvec-f32" | "emit-rms-f32" | "emit-softmax-f32" => {
                    let kernel = match op {
                        "emit-matvec-f32" => Inference::MatVec { scale: 0.5 },
                        "emit-rms-f32" => Inference::RmsNorm { epsilon: 1e-5 },
                        _ => Inference::Softmax,
                    };
                    let weights = (op != "emit-softmax-f32").then_some(128..144);
                    let dispatch = kernel
                        .emit_a8xx(4, 4, 64..128, weights, 192..256)
                        .expect("fixed four-column diagnostic layout");
                    Ok(dispatch.image)
                }
                _ => kernel.emit_a8xx(),
            };
            let image = match encoded {
                Ok(image) => image,
                Err(e) => {
                    eprintln!("A8xx encoding failed: {e:?}");
                    return ExitCode::FAILURE;
                }
            };
            if let Err(e) =
                File::create_new(path).and_then(|mut file| file.write_all(image.bytes()))
            {
                eprintln!("Cannot create shader file: {e}");
                return ExitCode::FAILURE;
            }
            println!(
                "target=a8xx offline=true instructions={} bytes={} executed=false device_dispatches=0",
                image.instruction_count(),
                image.bytes().len()
            );
            return ExitCode::SUCCESS;
        }
        (Some("cpu-simulator"), None, None) => Target::CpuSimulator,
        (Some("adreno"), None, None) => {
            eprintln!(
                "requested=adreno fallback=false probe={:?}",
                device::probe()
            );
            Target::Adreno
        }
        _ => {
            eprintln!(
                "usage: vector_add cpu-simulator|adreno|emit-a8xx <new-file>|emit-{{residual,gate,matvec,rms,softmax}}-f32 <new-file>"
            );
            return ExitCode::from(2);
        }
    };
    let program = match kernel.compile(target) {
        Ok(program) if target == Target::CpuSimulator => program,
        result => {
            eprintln!("executed=false device_dispatches=0 target={target:?} result={result:?}");
            return ExitCode::FAILURE;
        }
    };
    let mut runtime = CpuSimulator::new(1 << 20);
    let mut stream = runtime.stream();
    for n in [1usize, 63, 64, 65, 128, 1025] {
        let left = runtime.allocate(n).unwrap();
        let right = runtime.allocate(n).unwrap();
        let output = runtime.allocate(n + 2).unwrap();
        let sentinel = 0x5a5a5a5a;
        let a: Vec<_> = (0..n).map(|i| i32::MAX - i as i32).collect();
        let b: Vec<_> = (0..n).map(|i| (i as i32) * 3 - 7).collect();
        left.write(&a).unwrap();
        right.write(&b).unwrap();
        for _ in 0..3 {
            let mut data = vec![sentinel; n + 2];
            output.write(&data).unwrap();
            let args = Arguments {
                left: left.clone(),
                right: right.clone(),
                output: output.view(1, n).unwrap(),
            };
            let event = runtime
                .submit(
                    &mut stream,
                    &program,
                    Launch {
                        length: n as u32,
                        group_size: 64,
                    },
                    args,
                    &[],
                )
                .unwrap();
            runtime.wait(&event).unwrap();
            output.read(&mut data).unwrap();
            assert_eq!((data[0], data[n + 1]), (sentinel, sentinel));
            for i in 0..n {
                let expected = a[i].wrapping_add(b[i]);
                assert_eq!(
                    kernel.interpret(i as u32, n as u32, &a, &b),
                    Ok(Some(expected))
                );
                assert_eq!(data[i + 1], expected);
            }
        }
        println!(
            "backend=cpu-simulator device_dispatches=0 lanes={n} group_size=64 repeats=3 guards=ok"
        );
    }
    assert_eq!(runtime.allocated_bytes(), 0);
    ExitCode::SUCCESS
}
