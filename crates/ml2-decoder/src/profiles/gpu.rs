//! Part of the Q8_0, Q4_K and Q6_K rows of a generated token on the GPU.
//!
//! Replies are limited by how fast the CPU reads the weights, and the GPU has
//! its own path to memory. It takes the last rows of each large matrix. Its
//! kernel gives the bits of the CPU kernels, which the first token it computes
//! has to show row by row. After any error or difference the CPU does it all.
use super::stream::{Placed, PlacedToken};
use ml_tensor::gguf::{Kind, Span};
use ml_tensor::quant::{HeadActivation, HeadScreen, PackedK};
use ml2_compute::device::{Activation, RowFormat, RowGpu, RowPart};
use std::time::{Duration, Instant};

/// Percent of the rows that the GPU takes. Measured on SM7675: 60 to 80 are
/// within 2% of the best. Other chips try all of these.
const SHARES: &[usize] = &[70, 35, 0];
/// The same for the first pass over the output matrix. There 75 to 97 are
/// within 1% of each other, and 55 is 2% slower.
const HEAD_SHARES: &[usize] = &[85, 45, 0];
/// Tokens after a change of the share until the GPU runs as planned, and the
/// tokens that are timed then.
const SETTLE: usize = 4;
const TIMED: usize = 9;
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

/// The percent of the rows that the GPU takes. Where that was not measured it
/// tries a list of them on the first tokens and keeps the fastest.
struct Share {
    now: usize,
    /// Not tried yet, from `now` on. Empty on a tested chip.
    left: &'static [usize],
    times: Vec<Duration>,
    best: (Duration, usize),
}

impl Share {
    fn new(list: &'static [usize], tested: bool) -> Self {
        Self {
            now: list[0],
            left: if tested { &[] } else { list },
            times: Vec::new(),
            best: (Duration::MAX, 0),
        }
    }

    /// One token took this long. The GPU has to save 5%, because the times of
    /// a warm phone vary and a wrong choice stays until the next load.
    fn record(&mut self, time: Duration) {
        if self.left.is_empty() {
            return;
        }
        self.times.push(time);
        if self.times.len() < SETTLE + TIMED {
            return;
        }
        let timed = &mut self.times[SETTLE..];
        timed.sort_unstable();
        let mut middle = timed[TIMED / 2];
        if self.now == 0 {
            middle = middle * 19 / 20;
        }
        self.best = self.best.min((middle, self.now));
        self.times.clear();
        self.left = &self.left[1..];
        self.now = self.left.first().copied().unwrap_or(self.best.1);
    }
}

/// First of the `SAMPLE` rows of `count` to look at, others in every turn.
fn sample(turn: usize, count: usize) -> usize {
    turn % (count / SAMPLE) * SAMPLE
}

pub(super) struct Gpu {
    device: RowGpu,
    share: Share,
    started: Instant,
    /// A generated token runs. Prompt batches stay with the CPU, which
    /// computes them faster.
    token: bool,
    /// A whole token gave the bits of the CPU.
    checked: bool,
    /// Jobs since then on an untested chip.
    turn: usize,
}

impl Gpu {
    /// `weights` holds the matrices `spans` in their repacked form. None where
    /// no usable GPU exists, and with `ML2_BACKEND=cpu`.
    pub(super) fn open(weights: &[u8], spans: &[Span]) -> Option<Self> {
        let bytes: usize = spans
            .iter()
            .filter(|s| format(s.kind).is_some())
            .map(|s| s.rows * s.stride)
            .sum();
        if bytes < MODEL_BYTES || std::env::var_os("ML2_BACKEND").is_some_and(|v| v == "cpu") {
            return None;
        }
        let device = RowGpu::open(weights).ok()?;
        Some(Self {
            share: Share::new(SHARES, device.tested()),
            started: Instant::now(),
            device,
            token: false,
            checked: false,
            turn: 0,
        })
    }

    pub(super) fn start(&mut self) {
        self.token = true;
        self.started = Instant::now();
        if self.share.now > 0 {
            self.device.start();
        }
    }

    pub(super) fn end(&mut self) {
        if std::mem::take(&mut self.token) {
            let checked = self.checked;
            self.checked |= self.device.end();
            if checked {
                self.share.record(self.started.elapsed());
            }
        }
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
        let share = self.share.now;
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
        let started = if formats[0] == RowFormat::Q8 {
            self.device.begin(&parts, x.q8()?.blocks().map(small))
        } else {
            self.device.begin(&parts, wide(x.k()?))
        };
        started.then_some(cut)
    }

    /// Whether a job of these matrices is worth starting.
    pub(super) fn takes(&self, spans: &[Span]) -> bool {
        let bytes: usize = spans.iter().map(|s| s.rows * s.stride).sum();
        let wanted = self.token && self.share.now > 0;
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
    share: Share,
    format: RowFormat,
    /// One pass gave the bits of the CPU.
    checked: bool,
    /// Passes so far.
    turn: usize,
}

impl HeadGpu {
    /// `screen` must not change while this value is in use.
    pub(super) fn open(screen: &HeadScreen) -> Option<Self> {
        let (kind, groups) = screen.groups();
        let device = RowGpu::open(groups).ok()?;
        Some(Self {
            share: Share::new(HEAD_SHARES, device.tested()),
            device,
            format: match kind {
                Kind::Q8_0 => RowFormat::Q8Top,
                Kind::Q6K => RowFormat::Q6Top,
                _ => return None,
            },
            checked: false,
            turn: 0,
        })
    }

    /// Start the estimates of the last rows. Returns the rows that stay with
    /// the CPU, all of them without a GPU.
    pub(super) fn begin(&mut self, rows: usize, cols: usize, x: &HeadActivation) -> usize {
        let format = self.format;
        let group = format.group_rows();
        let part = rows * self.share.now / 100 / group * group;
        let cut = rows - part;
        let bytes = cols / format.block_cols() * format.block_bytes();
        if part * bytes < JOB_BYTES || !cut.is_multiple_of(HeadScreen::ROWS) {
            return rows;
        }
        self.device.start();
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
                        self.device.stop();
                        cpu(0, out)?;
                    }
                }
            }
            Some(scores) => {
                cpu(0, out)?;
                self.checked = out.iter().zip(scores).all(same);
                if !self.checked {
                    self.device.stop();
                }
            }
            None => cpu(0, out)?,
        }
        self.device.end();
        Ok(())
    }

    /// A whole choice of a word took this long.
    pub(super) fn record(&mut self, time: Duration) {
        if self.checked {
            self.share.record(time);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_untested_chip_keeps_the_fastest_share() {
        let run = |tested, cost: fn(usize) -> u64| {
            let mut share = Share::new(SHARES, tested);
            for i in 0..100 {
                // The first tokens after a change and a rare slow one do not count.
                let slow = i % (SETTLE + TIMED) < SETTLE || i % 7 == 0;
                let time = cost(share.now) + if slow { 1000 } else { 0 };
                share.record(Duration::from_micros(time));
            }
            share.now
        };
        assert_eq!(run(false, |s| 200 - s as u64), 70);
        assert_eq!(run(false, |s| 100 + s.abs_diff(35) as u64), 35);
        assert_eq!(run(false, |s| 100 + s as u64), 0);
        assert_eq!(run(false, |s| 1000 - s as u64 / 35), 0);
        assert_eq!(run(true, |s| 100 + s as u64), 70);
        for turn in 0..40 {
            assert!(sample(turn, 64) + SAMPLE <= 64);
        }
    }
}
