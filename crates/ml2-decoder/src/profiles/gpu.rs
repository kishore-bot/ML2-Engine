//! Part of the Q4_0, Q8_0, Q4_K and Q6_K rows of a generated token on the GPU.
//!
//! Replies are limited by how fast the CPU reads the weights, and the GPU has
//! its own path to memory. It takes the last rows of each large matrix. Its
//! kernel gives the bits of the CPU kernels, which the first token it computes
//! has to show row by row. After any error or difference the CPU does it all.
use super::stream::{Placed, PlacedToken};
use ml_tensor::gguf::{Kind, Span};
use ml_tensor::quant::{HeadActivation, HeadScreen, PackedK};
use ml2_compute::device::{Activation, RowFormat, RowGpu, RowPart, ShaderCheck, check_shader};
use std::time::{Duration, Instant};

/// Percent of the rows that the GPU can take. `Choice` times them on the device.
pub(super) const SHARES: &[usize] = &[35, 60, 80];
/// Where a device begins on which the GPU is known to help. On SM7675 55 and 60
/// are 5% faster than 70 with Q4_0, and 60 and 70 are equal with Q8_0.
pub(super) const FIRST_SHARE: usize = 60;
/// The same for the first pass over the output matrix. There 75 to 97 are
/// within 1% of each other, and 55 is 2% slower.
pub(super) const HEAD_SHARES: &[usize] = &[45, 85];
pub(super) const FIRST_HEAD_SHARE: usize = 85;

/// Whether ML2 may try other settings during replies. `ML2_ADAPT=0` keeps the
/// first guess of each, for comparisons.
pub(super) fn adapt() -> bool {
    std::env::var_os("ML2_ADAPT").is_none_or(|v| v != "0")
}

fn parse_shares(raw: &str) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    let mut prev = 0;
    for part in raw.split(',') {
        let v: usize = part.trim().parse().ok()?;
        if !(1..=99).contains(&v) || v <= prev {
            return None;
        }
        out.push(v);
        prev = v;
    }
    (!out.is_empty()).then_some(out)
}

fn env_shares(var: &str, default: &'static [usize]) -> &'static [usize] {
    match std::env::var(var) {
        Ok(raw) => match parse_shares(&raw) {
            Some(v) => Box::leak(v.into_boxed_slice()),
            None => default,
        },
        Err(_) => default,
    }
}

/// Layer GPU row-share candidates (override with `ML2_GPU_SHARES=35,70,85`).
pub(super) fn layer_shares() -> &'static [usize] {
    static SHARES_CELL: std::sync::OnceLock<&'static [usize]> = std::sync::OnceLock::new();
    SHARES_CELL.get_or_init(|| env_shares("ML2_GPU_SHARES", SHARES))
}

/// Output-head screen GPU row-share candidates (`ML2_HEAD_GPU_SHARES=45,85,95`).
pub(super) fn head_shares() -> &'static [usize] {
    static HEAD_CELL: std::sync::OnceLock<&'static [usize]> = std::sync::OnceLock::new();
    HEAD_CELL.get_or_init(|| env_shares("ML2_HEAD_GPU_SHARES", HEAD_SHARES))
}
/// Rows of each matrix that the CPU also computes on an untested chip, in every
/// job. The kernels of the CPU work on groups of this size.
const SAMPLE: usize = 8;
/// Bytes of a job from which sharing it pays.
const JOB_BYTES: usize = 2 << 20;
/// Bytes in these formats of a model from which the GPU is opened.
const MODEL_BYTES: usize = 64 << 20;

/// The layout of a repacked matrix, if the GPU has a program for it.
fn format(kind: Kind) -> Option<RowFormat> {
    match kind {
        Kind::Q4_0 => Some(RowFormat::Q4_0),
        Kind::Q8_0 => Some(RowFormat::Q8),
        Kind::Q4K => Some(RowFormat::Q4K),
        Kind::Q6K => Some(RowFormat::Q6K),
        _ => None,
    }
}

fn small<'a>((values, scale): (&'a [u8; 32], f32)) -> Activation<'a> {
    Activation::Small { values, scale }
}

fn wide(x: &PackedK) -> impl ExactSizeIterator<Item = Activation<'_>> {
    let block = |(values, scale, sums, halves)| Activation::K {
        values,
        scale,
        sums,
        halves,
    };
    x.activation().map(block)
}

/// Start a token on `device`, which learns its jobs again for another share.
/// False if another session has the GPU.
fn begin(device: &mut RowGpu, known: &mut usize, share: usize) -> bool {
    if *known != share {
        device.relearn();
        *known = share;
    }
    device.start()
}

/// First of the `SAMPLE` rows of `count` to look at, others in every turn.
fn sample(turn: usize, count: usize) -> usize {
    turn % (count / SAMPLE) * SAMPLE
}

pub(super) struct Gpu {
    device: RowGpu,
    /// Percent of the rows in this token, and in the jobs that `device` knows.
    share: usize,
    known: usize,
    /// Another session has the GPU during this token.
    busy: bool,
    started: Instant,
    /// A generated token runs. Prompt batches stay with the CPU, which
    /// computes them faster.
    token: bool,
    /// A whole token gave the bits of the CPU.
    checked: bool,
    /// Jobs since then on an untested chip.
    turn: usize,
    wrong: bool,
}

/// False with `ML2_BACKEND=cpu` or `ML2_DISABLE_ADRENO=1`.
pub(super) fn allowed() -> bool {
    let is = |name, value: &str| std::env::var_os(name).is_some_and(|v| v == value);
    !is("ML2_BACKEND", "cpu") && !is("ML2_DISABLE_ADRENO", "1")
}

impl Gpu {
    /// `weights` holds the matrices `spans` in their repacked form. None where
    /// no usable GPU exists, and where the user turned it off.
    pub(super) fn open(weights: &[u8], spans: &[Span]) -> Option<Self> {
        let bytes: usize = spans
            .iter()
            .filter(|s| format(s.kind).is_some())
            .map(|s| s.rows * s.stride)
            .sum();
        if bytes < MODEL_BYTES || !allowed() {
            return None;
        }
        Some(Self {
            device: RowGpu::open(weights).ok()?,
            share: 0,
            known: 0,
            busy: false,
            started: Instant::now(),
            token: false,
            checked: false,
            turn: 0,
            wrong: false,
        })
    }

    /// Whether this token brings programs to an untested chip that have not yet
    /// given a right result there.
    pub(super) fn risky(&self) -> bool {
        self.share > 0 && !self.checked && !self.device.tested()
    }

    /// Run one tiny job of 64 additions, before the first long one.
    pub(super) fn probe(&mut self) {
        if check_shader(ShaderCheck::Vector).is_err() {
            self.device.stop();
        }
    }

    /// Whether the GPU gave a wrong result.
    pub(super) fn wrong(&self) -> bool {
        self.wrong
    }

    /// Whether the GPU was measured to help on this chip.
    pub(super) fn tested(&self) -> bool {
        self.device.tested()
    }

    /// A generated token begins, with `share` percent of the rows for the GPU.
    pub(super) fn start(&mut self, share: usize) {
        self.token = true;
        self.started = Instant::now();
        self.busy = share > 0 && !begin(&mut self.device, &mut self.known, share);
        self.share = if self.busy { 0 } else { share };
    }

    /// The time of the token that `start` began. None if another session had
    /// the GPU.
    pub(super) fn end(&mut self) -> Option<Duration> {
        self.token = false;
        self.checked |= self.device.end();
        (!self.busy).then(|| self.started.elapsed())
    }

    pub(super) fn usable(&self) -> bool {
        self.device.usable()
    }

    pub(super) fn runs(&self) -> bool {
        self.token
    }

    /// Start the job of `spans`, which share the activation `x`. Returns the
    /// rows of each matrix that stay with the CPU.
    pub(super) fn begin<const N: usize>(
        &mut self,
        spans: [Span; N],
        x: &PlacedToken,
    ) -> Option<[usize; N]> {
        if !self.takes(&spans) {
            return None;
        }
        let share = self.share;
        let formats = spans.map(|s| format(s.kind).unwrap_or(RowFormat::Q8));
        let cut = std::array::from_fn(|i| {
            let (rows, group) = (spans[i].rows, formats[i].group_rows());
            rows - rows * share / 100 / group * group
        });
        let part = |i: usize| RowPart {
            format: formats[i],
            offset: (spans[i].start + cut[i] * spans[i].stride) as u64,
            rows: (spans[i].rows - cut[i]) as u32,
            cols: spans[i].cols as u32,
        };
        let parts: [RowPart; N] = std::array::from_fn(part);
        let started = if matches!(formats[0], RowFormat::Q4_0 | RowFormat::Q8) {
            self.device.begin(&parts, x.q8()?.blocks().map(small))
        } else {
            self.device.begin(&parts, wide(x.k()?))
        };
        started.then_some(cut)
    }

    /// Whether a job of these matrices is worth starting.
    pub(super) fn takes(&self, spans: &[Span]) -> bool {
        let bytes: usize = spans.iter().map(|s| s.rows * s.stride).sum();
        let wanted = self.token && self.share > 0;
        wanted && bytes >= JOB_BYTES && spans.iter().all(|s| format(s.kind).is_some())
    }

    /// Scores of the rows from `cut` on, matrix after matrix. None if the CPU
    /// has to compute them.
    pub(super) fn finish<const N: usize>(
        &mut self,
        matrices: &[Placed<'_>; N],
        rows: [usize; N],
        cut: [usize; N],
        x: &PlacedToken,
    ) -> Option<&[f32]> {
        if !self.checked || !self.device.tested() {
            let turn = self.checked.then_some(self.turn);
            self.turn += 1;
            let scores = self.device.finish()?;
            let mut same = true;
            let mut at = 0;
            for i in 0..N {
                let count = rows[i] - cut[i];
                let (first, some) = turn.map_or((0, count), |t| (sample(t, count), SAMPLE));
                let part = &scores[at + first..][..some];
                let compare = |j: usize, v: f32| same &= v.to_bits() == part[j].to_bits();
                same &= matrices[i]
                    .dot_one(x, cut[i] + first, some, compare)
                    .is_ok();
                at += count;
            }
            if !same {
                self.wrong = true;
                self.device.stop();
                return None;
            }
            return Some(self.device.scores(at));
        }
        self.device.finish()
    }
}

/// Part of the first pass over a Q8_0 or Q6_K output matrix on the GPU. A session of
/// its own, because the word is chosen after the layers have let the GPU go.
pub(super) struct HeadGpu {
    device: RowGpu,
    /// As in `Gpu`.
    share: usize,
    known: usize,
    busy: bool,
    format: RowFormat,
    /// One pass gave the bits of the CPU.
    checked: bool,
    /// Passes so far.
    turn: usize,
    wrong: bool,
}

impl HeadGpu {
    /// `screen` must not change while this value is in use.
    pub(super) fn open(screen: &HeadScreen) -> Option<Self> {
        let (kind, groups) = screen.groups();
        Some(Self {
            device: RowGpu::open(groups).ok()?,
            share: 0,
            known: 0,
            busy: false,
            format: match kind {
                Kind::Q8_0 => RowFormat::Q8Top,
                Kind::Q6K => RowFormat::Q6Top,
                _ => return None,
            },
            checked: false,
            turn: 0,
            wrong: false,
        })
    }

    /// As in `Gpu`.
    pub(super) fn risky(&self) -> bool {
        self.share > 0 && !self.checked && !self.device.tested()
    }

    pub(super) fn wrong(&self) -> bool {
        self.wrong
    }

    /// A pass begins, with `share` percent of the rows for the GPU.
    pub(super) fn start(&mut self, share: usize) {
        self.busy = share > 0 && !begin(&mut self.device, &mut self.known, share);
        self.share = if self.busy { 0 } else { share };
    }

    /// The pass is over, complete or not. False if another session had the GPU.
    pub(super) fn end(&mut self) -> bool {
        self.device.end();
        !self.busy
    }

    pub(super) fn usable(&self) -> bool {
        self.device.usable()
    }

    /// As in `Gpu`.
    pub(super) fn tested(&self) -> bool {
        self.device.tested()
    }

    /// Start the estimates of the last rows. Returns the rows that stay with
    /// the CPU, all of them without a GPU.
    pub(super) fn begin(&mut self, rows: usize, cols: usize, x: &HeadActivation) -> usize {
        let format = self.format;
        let group = format.group_rows();
        let part = rows * self.share / 100 / group * group;
        let cut = rows - part;
        let bytes = cols / format.block_cols() * format.block_bytes();
        if part * bytes < JOB_BYTES || !cut.is_multiple_of(HeadScreen::ROWS) {
            return rows;
        }
        let part = RowPart {
            format,
            offset: (cut * bytes) as u64,
            rows: part as u32,
            cols: cols as u32,
        };
        let started = match x {
            HeadActivation::K(x) => self.device.begin(&[part], wide(x)),
            HeadActivation::Eight(_) => self.device.begin(&[part], x.blocks().map(small)),
        };
        if started { cut } else { rows }
    }

    /// Write the estimates that `begin` started. `cpu` computes those from a
    /// row on if the GPU could not, and for the comparisons.
    pub(super) fn finish(
        &mut self,
        out: &mut [f32],
        mut cpu: impl FnMut(usize, &mut [f32]) -> Result<(), String>,
    ) -> Result<(), String> {
        let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits();
        let sampled = !self.device.tested();
        self.turn += 1;
        match self.device.finish() {
            Some(scores) if self.checked => {
                out.copy_from_slice(scores);
                if sampled {
                    let first = sample(self.turn, out.len());
                    let mut own = [0.; SAMPLE];
                    cpu(first, &mut own)?;
                    if !own.iter().zip(&out[first..]).all(same) {
                        self.wrong = true;
                        self.device.stop();
                        cpu(0, out)?;
                    }
                }
            }
            Some(scores) => {
                cpu(0, out)?;
                self.checked = out.iter().zip(scores).all(same);
                if !self.checked {
                    self.wrong = true;
                    self.device.stop();
                }
            }
            None => cpu(0, out)?,
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::parse_shares;

    #[test]
    fn parse_shares_accepts_strictly_ascending_percents() {
        assert_eq!(parse_shares("35,70,85"), Some(vec![35, 70, 85]));
        assert_eq!(parse_shares(" 80 "), Some(vec![80]));
        assert_eq!(parse_shares(""), None);
        assert_eq!(parse_shares("0,70"), None);
        assert_eq!(parse_shares("70,100"), None);
        assert_eq!(parse_shares("80,70"), None);
        assert_eq!(parse_shares("70,70"), None);
        assert_eq!(parse_shares("bad"), None);
    }
}
