//! `ml2 bandwidth`: sustained streaming-read bandwidth by core set, thread count and prefetch distance.
use ml2_hardware::{affinity, topology};
use std::{
    fmt::Write as _,
    hint::black_box,
    sync::Barrier,
    thread,
    time::{Duration, Instant},
};

const LINE: usize = 64;
const PREFETCH: [usize; 5] = [0, 256, 512, 1024, 2048];

#[derive(Debug, PartialEq)]
pub struct Options {
    pub mib: usize,
    pub seconds: f64,
    pub json: bool,
}

pub fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut o = Options {
        mib: 512,
        seconds: 2.0,
        json: false,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().ok_or(format!("{name} needs a value"));
        match a.as_str() {
            "--json" => o.json = true,
            "--mib" => {
                o.mib = value("--mib")?.parse().map_err(|_| "bad --mib")?;
                if !(1..=1 << 20).contains(&o.mib) {
                    return Err("--mib must be 1..1048576".into());
                }
            }
            "--seconds" => {
                o.seconds = value("--seconds")?.parse().map_err(|_| "bad --seconds")?;
                if !(o.seconds.is_finite() && o.seconds > 0.0 && o.seconds <= 600.0) {
                    return Err("--seconds must be in (0, 600]".into());
                }
            }
            other => {
                return Err(format!(
                    "unknown argument {other}\nusage: ml2 bandwidth [--mib 512] [--seconds 2] [--json]"
                ));
            }
        }
    }
    Ok(o)
}

/// Split `total` bytes (a multiple of 64) into `weights.len()` contiguous (start, len)
/// slices proportional to the weights; every boundary is cache-line aligned.
pub fn partition(total: usize, weights: &[f64]) -> Vec<(usize, usize)> {
    let sum: f64 = weights.iter().sum();
    let mut out = Vec::with_capacity(weights.len());
    let (mut start, mut cum) = (0usize, 0.0f64);
    for (i, w) in weights.iter().enumerate() {
        cum += w;
        let end = if i + 1 == weights.len() {
            total
        } else {
            let e = ((total as f64 * cum / sum) as usize / LINE * LINE).min(total);
            e.max(start)
        };
        out.push((start, end - start));
        start = end;
    }
    out
}

/// Read every byte of whole 64 B lines, returning a checksum so the loads stay live.
#[cfg(target_arch = "aarch64")]
fn read_pass(buf: &[u8], prefetch: usize) -> u64 {
    use std::arch::asm;
    if buf.len() < LINE {
        return 0;
    }
    let (mut p, mut n, out): (*const u8, usize, u64);
    p = buf.as_ptr();
    n = buf.len() / LINE;
    macro_rules! kernel {
        ($pf:literal) => {
            // SAFETY: reads exactly n*64 bytes starting at p, inside `buf`. Prefetch never faults.
            unsafe {
                asm!(
                    "movi v4.16b, #0", "movi v5.16b, #0", "movi v6.16b, #0", "movi v7.16b, #0",
                    "2:",
                    $pf,
                    "ldp q0, q1, [{p}]",
                    "ldp q2, q3, [{p}, #32]",
                    "eor v4.16b, v4.16b, v0.16b",
                    "eor v5.16b, v5.16b, v1.16b",
                    "eor v6.16b, v6.16b, v2.16b",
                    "eor v7.16b, v7.16b, v3.16b",
                    "add {p}, {p}, #64",
                    "subs {n}, {n}, #1",
                    "b.ne 2b",
                    "eor v4.16b, v4.16b, v5.16b",
                    "eor v6.16b, v6.16b, v7.16b",
                    "eor v4.16b, v4.16b, v6.16b",
                    "umov {o}, v4.d[0]",
                    p = inout(reg) p,
                    n = inout(reg) n,
                    o = out(reg) out,
                    d = in(reg) prefetch,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    options(nostack, readonly),
                )
            }
        };
    }
    match prefetch {
        0 => kernel!("// no prefetch {d}"),
        1..=512 => kernel!("prfm pldl1strm, [{p}, {d}]"),
        _ => kernel!("prfm pldl2strm, [{p}, {d}]"),
    }
    let _ = (p, n);
    out
}

/// Portable stand-in used on hosts: same traffic pattern, no prefetch.
#[cfg(not(target_arch = "aarch64"))]
fn read_pass(buf: &[u8], _prefetch: usize) -> u64 {
    fallback_pass(buf)
}

#[cfg(any(test, not(target_arch = "aarch64")))]
pub fn fallback_pass(buf: &[u8]) -> u64 {
    buf.as_chunks::<8>()
        .0
        .iter()
        .fold(0u64, |a, c| a ^ u64::from_ne_bytes(*c))
}

#[repr(align(64))]
#[derive(Clone, Copy)]
struct Line([u8; LINE]);

struct Buffer(Vec<Line>);
impl Buffer {
    fn new(bytes: usize) -> Self {
        let mut v = vec![Line([0; LINE]); bytes / LINE];
        for (i, l) in v.iter_mut().enumerate() {
            l.0 = [(i as u8) | 1; LINE]; // write every page so it is resident
        }
        Buffer(v)
    }
    fn bytes(&self) -> &[u8] {
        // SAFETY: Line is plain bytes with no padding (size 64, align 64).
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast(), self.0.len() * LINE) }
    }
}

/// Run one pinned thread per cpu over its slice for `dur`; returns bytes per second.
fn measure(
    buf: &[u8],
    cpus: &[u32],
    slices: &[(usize, usize)],
    pf: usize,
    dur: Duration,
) -> Result<f64, String> {
    let barrier = Barrier::new(cpus.len());
    let results: Vec<Result<(u64, Duration), String>> = thread::scope(|s| {
        let handles: Vec<_> = cpus
            .iter()
            .zip(slices)
            .map(|(&cpu, &(start, len))| {
                let barrier = &barrier;
                let slice = &buf[start..start + len];
                s.spawn(move || {
                    let pinned = affinity::restrict_current(&[cpu]);
                    barrier.wait(); // always reach the barrier, even if pinning failed
                    pinned?;
                    let t0 = Instant::now();
                    let (mut bytes, mut acc) = (0u64, 0u64);
                    // Check the clock once per 4 MiB so timing stays off the hot loop.
                    let chunk = (4usize << 20).min(slice.len().max(LINE)) / LINE * LINE;
                    while t0.elapsed() < dur {
                        for c in slice.chunks(chunk) {
                            acc ^= read_pass(c, pf);
                            bytes += c.len() as u64;
                        }
                    }
                    black_box(acc);
                    Ok((bytes, t0.elapsed()))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or(Err("thread panicked".into())))
            .collect()
    });
    let (mut bytes, mut longest) = (0u64, Duration::ZERO);
    for r in results {
        let (b, d) = r?;
        bytes += b;
        longest = longest.max(d);
    }
    Ok(bytes as f64 / longest.as_secs_f64())
}

struct Row {
    cores: &'static str,
    threads: usize,
    prefetch: usize,
    gbps: f64,
}

fn core_sets() -> Vec<(&'static str, Vec<u32>)> {
    let eligible = affinity::eligible_cpus();
    let khz = topology::eligible_max_khz();
    let mut fast = topology::fast_cpus(&khz);
    fast.retain(|c| eligible.contains(c));
    let little: Vec<u32> = eligible
        .iter()
        .copied()
        .filter(|c| !fast.contains(c))
        .collect();
    let mut all = fast.clone();
    all.extend(&little);
    if fast.is_empty() || little.is_empty() {
        return vec![("all", eligible)];
    }
    vec![("fast", fast), ("little", little), ("all", all)]
}

pub fn run(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let o = parse_args(args)?;
    let sets = core_sets();
    if sets.iter().all(|(_, c)| c.is_empty()) {
        return Err("no pinnable cores found".into());
    }
    let buffer = Buffer::new(o.mib << 20);
    let buf = buffer.bytes();
    let dur = Duration::from_secs_f64(o.seconds);
    let mut rows: Vec<Row> = Vec::new();
    for (name, cpus) in &sets {
        for threads in 1..=cpus.len().min(8) {
            let used = &cpus[..threads];
            let slices = partition(buf.len(), &vec![1.0; threads]);
            for &pf in &PREFETCH {
                match measure(buf, used, &slices, pf, dur) {
                    Ok(bps) => rows.push(Row {
                        cores: name,
                        threads,
                        prefetch: pf,
                        gbps: bps / 1e9,
                    }),
                    Err(e) => eprintln!("skip {name} x{threads} pf{pf}: {e}"),
                }
            }
        }
    }
    // Weighted: every eligible core, slice proportional to its own single-thread speed.
    if let Some((_, all)) = sets.last().filter(|(n, c)| *n == "all" && c.len() > 1) {
        let best_pf = rows
            .iter()
            .filter(|r| r.cores == "all" && r.threads == 1)
            .max_by(|a, b| a.gbps.total_cmp(&b.gbps))
            .map_or(512, |r| r.prefetch);
        let probe = Duration::from_secs_f64((o.seconds / 4.0).max(0.2));
        let all = &all[..all.len().min(8)];
        let speeds: Result<Vec<f64>, String> = all
            .iter()
            .map(|&c| measure(buf, &[c], &[(0, buf.len())], best_pf, probe))
            .collect();
        match speeds {
            Ok(w) => match measure(buf, all, &partition(buf.len(), &w), best_pf, dur) {
                Ok(bps) => rows.push(Row {
                    cores: "weighted",
                    threads: all.len(),
                    prefetch: best_pf,
                    gbps: bps / 1e9,
                }),
                Err(e) => eprintln!("skip weighted: {e}"),
            },
            Err(e) => eprintln!("skip weighted: {e}"),
        }
    }
    println!("{}", if o.json { json(&rows) } else { table(&rows) });
    Ok(())
}

fn json(rows: &[Row]) -> String {
    let items: Vec<_> = rows
        .iter()
        .map(|r| {
            serde_json::json!({"cores": r.cores, "threads": r.threads, "prefetch": r.prefetch, "gbps": (r.gbps * 1000.0).round() / 1000.0})
        })
        .collect();
    serde_json::Value::Array(items).to_string()
}

fn table(rows: &[Row]) -> String {
    let mut s = format!("{:<9}{:>8}", "cores", "threads");
    for p in PREFETCH {
        let _ = write!(s, "{:>10}", format!("pf{p}"));
    }
    s.push_str("   (GB/s)\n");
    let mut keys: Vec<(&str, usize)> = Vec::new();
    for r in rows {
        if !keys.contains(&(r.cores, r.threads)) {
            keys.push((r.cores, r.threads));
        }
    }
    for (c, t) in keys {
        let _ = write!(s, "{c:<9}{t:>8}");
        for p in PREFETCH {
            match rows
                .iter()
                .find(|r| r.cores == c && r.threads == t && r.prefetch == p)
            {
                Some(r) => {
                    let _ = write!(s, "{:>10.2}", r.gbps);
                }
                None => {
                    let _ = write!(s, "{:>10}", "-");
                }
            }
        }
        s.push('\n');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_defaults_and_flags() {
        assert_eq!(
            parse_args(&[]).unwrap(),
            Options {
                mib: 512,
                seconds: 2.0,
                json: false
            }
        );
        let o = parse_args(&v(&["--mib", "64", "--seconds", "0.5", "--json"])).unwrap();
        assert_eq!(
            o,
            Options {
                mib: 64,
                seconds: 0.5,
                json: true
            }
        );
    }

    #[test]
    fn rejects_bad_args() {
        for bad in [
            &["--mib"][..],
            &["--mib", "0"],
            &["--seconds", "-1"],
            &["--seconds", "nan"],
            &["--x"],
            &["--mib", "abc"],
        ] {
            assert!(parse_args(&v(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn partition_sums_and_aligns() {
        let total = 64 * 1000;
        for w in [
            vec![1.0; 8],
            vec![3.0, 1.0, 1.0, 0.5],
            vec![9.0, 1.0],
            vec![1.0],
        ] {
            let p = partition(total, &w);
            assert_eq!(p.len(), w.len());
            assert_eq!(p.iter().map(|s| s.1).sum::<usize>(), total);
            let mut next = 0;
            for (s, l) in p {
                assert_eq!(s, next);
                assert_eq!(s % LINE, 0);
                assert_eq!(l % LINE, 0);
                next = s + l;
            }
        }
        let p = partition(total, &[3.0, 1.0]);
        assert_eq!(p[0].1, 64 * 750);
    }

    #[test]
    fn kernel_checksums() {
        let b = Buffer::new(4096);
        let bytes = b.bytes();
        assert_eq!(bytes.len(), 4096);
        assert_eq!(read_pass(bytes, 0), read_pass(bytes, 256));
        assert_eq!(fallback_pass(&[0u8; 64]), 0);
        let mut one = [0u8; 64];
        one[0] = 7;
        assert_eq!(
            fallback_pass(&one),
            u64::from_ne_bytes([7, 0, 0, 0, 0, 0, 0, 0])
        );
        assert_eq!(read_pass(&[], 0), 0);
    }
}
