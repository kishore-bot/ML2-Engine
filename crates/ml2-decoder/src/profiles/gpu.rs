//! Part of the Q8_0 rows of a generated token on the GPU.
//!
//! Replies are limited by how fast the CPU reads the weights, and the GPU has
//! its own path to memory. It takes the last rows of each large matrix. Its
//! kernel gives the bits of the CPU kernels, which the first token it computes
//! has to show row by row. After any error or difference the CPU does it all.
use super::stream::{Placed, PlacedToken};
use ml_tensor::gguf::{Kind, Span};
use ml_tensor::quant::{HeadActivation, HeadScreen, Q8Tokens, Ref32};
use ml2_compute::device::{RowFormat, RowGpu, RowPart};

/// Percent of the rows that the GPU takes. Measured on SM7675: 60 to 80 are
/// within 2% of the best.
const SHARE: usize = 70;
/// The same for the first pass over the output matrix. There 75 to 97 are
/// within 1% of each other, and 55 is 2% slower.
const HEAD_SHARE: usize = 85;
/// Bytes of a job from which sharing it pays.
const JOB_BYTES: usize = 2 << 20;
/// Q8_0 bytes of a model from which the GPU is opened.
const MODEL_BYTES: usize = 64 << 20;
/// Rows of one GPU work group.
const GROUP: usize = 64;

pub(super) struct Gpu {
    device: RowGpu,
    /// A generated token runs. Prompt batches stay with the CPU, which
    /// computes them faster.
    token: bool,
    /// A whole token gave the bits of the CPU.
    checked: bool,
}

impl Gpu {
    /// `weights` holds the matrices `spans` in their repacked form. None where
    /// no tested GPU exists, and with `ML2_BACKEND=cpu`.
    pub(super) fn open(weights: &[u8], spans: &[Span]) -> Option<Self> {
        let bytes: usize = spans
            .iter()
            .filter(|s| s.kind == Kind::Q8_0)
            .map(|s| s.rows * s.stride)
            .sum();
        if bytes < MODEL_BYTES || std::env::var_os("ML2_BACKEND").is_some_and(|v| v == "cpu") {
            return None;
        }
        let device = RowGpu::open(weights, RowFormat::Q8).ok()?;
        Some(Self {
            device,
            token: false,
            checked: false,
        })
    }

    pub(super) fn start(&mut self) {
        self.token = true;
        self.device.start();
    }

    pub(super) fn end(&mut self) {
        if std::mem::take(&mut self.token) {
            self.checked |= self.device.end();
        }
    }

    /// Start the job of `spans`, which share the activation `x`. Returns the
    /// rows of each matrix that stay with the CPU.
    pub(super) fn begin<const N: usize>(
        &mut self,
        spans: [Span; N],
        x: &Q8Tokens,
    ) -> Option<[usize; N]> {
        let bytes: usize = spans.iter().map(|s| s.rows * s.stride).sum();
        if !self.token || bytes < JOB_BYTES || spans.iter().any(|s| s.kind != Kind::Q8_0) {
            return None;
        }
        let cut = spans.map(|s| s.rows - s.rows * SHARE / 100 / GROUP * GROUP);
        let part = |i: usize| RowPart {
            offset: (spans[i].start + cut[i] * spans[i].stride) as u64,
            rows: (spans[i].rows - cut[i]) as u32,
            cols: spans[i].cols as u32,
        };
        let parts: [RowPart; N] = std::array::from_fn(part);
        self.device.begin(&parts, x.blocks()).then_some(cut)
    }

    /// Scores of the rows from `cut` on, matrix after matrix. None if the CPU
    /// has to compute them.
    pub(super) fn finish<const N: usize>(
        &mut self,
        matrices: [Ref32<'_>; N],
        rows: [usize; N],
        cut: [usize; N],
        x: &Q8Tokens,
    ) -> Option<&[f32]> {
        if !self.checked {
            let scores = self.device.finish()?;
            let mut same = true;
            let mut at = 0;
            for i in 0..N {
                let count = rows[i] - cut[i];
                let part = &scores[at..at + count];
                let compare = |j: usize, v: f32| same &= v.to_bits() == part[j].to_bits();
                same &= matrices[i].dot_one(x, cut[i], count, compare).is_ok();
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

/// Part of the first pass over a Q8_0 output matrix on the GPU. A session of
/// its own, because the word is chosen after the layers have let the GPU go.
pub(super) struct HeadGpu {
    device: RowGpu,
    /// One pass gave the bits of the CPU.
    checked: bool,
}

impl HeadGpu {
    /// `screen` must not change while this value is in use.
    pub(super) fn open(screen: &HeadScreen) -> Option<Self> {
        let device = RowGpu::open(screen.q8_groups()?, RowFormat::Q8Top).ok()?;
        Some(Self {
            device,
            checked: false,
        })
    }

    /// Start the estimates of the last rows. Returns the rows that stay with
    /// the CPU, all of them without a GPU.
    pub(super) fn begin(&mut self, rows: usize, cols: usize, x: &HeadActivation) -> usize {
        let part = rows * HEAD_SHARE / 100 / GROUP * GROUP;
        let cut = rows - part;
        let bytes = cols / 32 * RowFormat::Q8Top.block_bytes();
        if part * bytes < JOB_BYTES || !cut.is_multiple_of(HeadScreen::ROWS) {
            return rows;
        }
        self.device.start();
        let part = RowPart {
            offset: (cut * bytes) as u64,
            rows: part as u32,
            cols: cols as u32,
        };
        if self.device.begin(&[part], x.blocks()) {
            cut
        } else {
            rows
        }
    }

    /// Write the estimates that `begin` started. `cpu` computes them if the
    /// GPU could not, and for the comparison of the first pass.
    pub(super) fn finish(
        &mut self,
        out: &mut [f32],
        cpu: impl FnOnce(&mut [f32]) -> Result<(), String>,
    ) -> Result<(), String> {
        match self.device.finish() {
            Some(scores) if self.checked => out.copy_from_slice(scores),
            Some(scores) => {
                cpu(out)?;
                let same = |(a, b): (&f32, &f32)| a.to_bits() == b.to_bits();
                self.checked = out.iter().zip(scores).all(same);
                if !self.checked {
                    self.device.stop();
                }
            }
            None => cpu(out)?,
        }
        self.device.end();
        Ok(())
    }
}

/// The matrices and the activation, if all are Q8_0 or Q4_0.
pub(super) fn small<'a, 'b, const N: usize>(
    matrices: &[Placed<'a>; N],
    x: &'b PlacedToken,
) -> Option<([Ref32<'a>; N], &'b Q8Tokens)> {
    let found: Vec<Ref32<'a>> = matrices
        .iter()
        .filter_map(|m| match m {
            Placed::Small(m) => Some(*m),
            _ => None,
        })
        .collect();
    Some((found.try_into().ok()?, x.q8()?))
}
