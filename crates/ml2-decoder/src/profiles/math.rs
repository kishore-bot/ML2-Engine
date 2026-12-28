//! Logical model work. Count once per operation, never per worker.
//! MACs describe the equivalent dense math, not retired instructions.
//! These wall-clock intervals overlap the legacy format and packing counters.
use super::{Span, phases::kind_index};
use std::time::Duration;

#[derive(Clone, Copy, Debug, Default)]
pub struct MathProfile {
    pub batches: u64,
    pub tokens: u64,
    pub embedding: Duration,
    pub normalization: Duration,
    pub qkv: Duration,
    pub attention_output: Duration,
    pub convolution: Duration,
    pub feed_forward: Duration,
    pub projection_macs: u64,
    pub format_macs: [u64; 15],
    pub attention_scores: u64,
    pub attention_macs: u64,
    pub skipped_scores: u64,
    pub skipped_macs: u64,
    pub skipped_query_rows: u64,
    pub skipped_ffn_rows: u64,
    pub kv_rows: u64,
}
impl MathProfile {
    pub(super) fn projection(&mut self, span: Span, n: usize) {
        let work = span.cols as u64 * span.rows as u64 * n as u64;
        self.projection_macs += work;
        self.format_macs[kind_index(span.kind)] += work;
    }

    pub(super) fn attention(
        &mut self,
        visible: usize,
        batch: usize,
        evaluated: usize,
        heads: usize,
        d: usize,
    ) {
        // Query rows are always a suffix. Their causal lengths are
        // visible-evaluated+1 through visible, including a preceding prefix.
        let scores = |n: usize| n as u64 * (2 * visible + 1 - n) as u64 / 2 * heads as u64;
        let actual = scores(evaluated);
        let skipped = scores(batch) - actual;
        self.attention_scores += actual;
        self.attention_macs += actual * 2 * d as u64;
        self.skipped_scores += skipped;
        self.skipped_macs += skipped * 2 * d as u64;
        self.kv_rows += batch as u64;
        self.skipped_query_rows += (batch - evaluated) as u64;
    }
    pub(super) fn skip(&mut self, span: Span, n: usize) {
        self.skipped_macs += span.cols as u64 * span.rows as u64 * n as u64;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn three_batches_include_prefix_without_duplicate_work() {
        let mut p = MathProfile::default();
        p.attention(4, 4, 0, 9, 64);
        p.attention(7, 3, 1, 9, 64);
        p.attention(8, 1, 1, 9, 64);
        assert_eq!(p.kv_rows, 8);
        assert_eq!(p.skipped_query_rows, 6);
        assert_eq!(p.attention_scores, (7 + 8) * 9);
        assert_eq!(p.skipped_scores, 21 * 9);
        assert_eq!(p.attention_macs + p.skipped_macs, 36 * 9 * 128);
    }
    #[test]
    fn full_window_counts_exceed_u32() {
        let mut p = MathProfile::default();
        for _ in 0..30 {
            for n in (128..=7168).step_by(128) {
                p.attention(n, 128, 128, 9, 64);
            }
        }
        assert_eq!(p.attention_scores, 6_937_297_920);
        assert_eq!(p.attention_macs, 887_974_133_760);
    }
    #[test]
    fn projection_records_every_gguf_kind() {
        use ml_tensor::gguf::Kind;
        let all = [
            Kind::F32,
            Kind::F16,
            Kind::Q4_0,
            Kind::Q5_0,
            Kind::Q8_0,
            Kind::Q4K,
            Kind::Q5K,
            Kind::Q6K,
            Kind::IQ4XS,
            Kind::IQ4NL,
            Kind::Q4_1,
            Kind::Q5_1,
            Kind::Q2K,
            Kind::Q3K,
            Kind::BF16,
        ];
        let mut p = MathProfile::default();
        for (i, kind) in all.into_iter().enumerate() {
            assert_eq!(kind_index(kind), i);
            let span = Span {
                start: 0,
                rows: 4,
                cols: 8,
                stride: 8,
                kind,
            };
            p.projection(span, i + 1);
            assert_eq!(p.format_macs[i], 32 * (i + 1) as u64);
        }
        assert_eq!(p.projection_macs, 32 * (15 * 16 / 2));
    }
}
