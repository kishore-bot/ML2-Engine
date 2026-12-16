//! Opt-in diagnostics for locating the first different activation.
use super::{Reader, Result, Span};
pub(super) fn row(layer: usize, stage: &str, values: &[f32]) -> Result<()> {
    if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
        return Err("invalid traced activation".into());
    }
    let mut hash = 0xcbf29ce484222325u64;
    let mut sum = 0.;
    let mut peak = 0f32;
    for &v in values {
        hash = (hash ^ u64::from(v.to_bits())).wrapping_mul(0x100000001b3);
        sum += f64::from(v) * f64::from(v);
        peak = peak.max(v.abs());
    }
    let rms = (sum / values.len() as f64).sqrt();
    eprintln!(
        "layer={layer} stage={stage} hash={hash:016x} n={} peak={peak} rms={rms}",
        values.len()
    );
    Ok(())
}
fn reference_dot(weights: &[f32], input: &[f32]) -> f64 {
    weights
        .iter()
        .zip(input)
        .map(|(&a, &b)| f64::from(a) * f64::from(b))
        .sum()
}
/// Re-read only the selected output row. This deliberately avoids the packed
/// activation and SIMD reductions, retaining the model's quantized weights.
pub(super) fn head(reader: &mut Reader, emb: Span, x: &[f32], best: (f32, usize)) -> Result<()> {
    let mut scalar = 0.;
    reader.rows(emb, best.1, 1, |_, w| scalar = reference_dot(w, x))?;
    let delta = f64::from(best.0) - scalar;
    eprintln!(
        "head_id={} packed={} scalar64={scalar} delta={delta}",
        best.1, best.0
    );
    Ok(())
}
#[test]
fn scalar_does_not_round_products_to_f32() {
    assert_eq!(
        reference_dot(&[16777216., 1., -16777216.], &[1., 1., 1.]),
        1.
    );
}
