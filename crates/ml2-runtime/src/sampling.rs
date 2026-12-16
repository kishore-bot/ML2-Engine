use crate::Error;

// A single pass with no temporary score vector. Keep the lowest ID on ties.
/// Reference greedy sampler for callers using full logits.
pub fn greedy(scores: &[f32]) -> Result<usize, Error> {
    greedy_unmasked(scores, |_| true)
}

pub(crate) fn greedy_unmasked(
    scores: &[f32],
    allowed: impl Fn(usize) -> bool,
) -> Result<usize, Error> {
    let mut best = None;
    let mut value = f32::NEG_INFINITY;
    for (id, &score) in scores.iter().enumerate() {
        if score.is_nan() || score == f32::INFINITY {
            return Err(Error::InvalidLogits);
        }
        if score > value && allowed(id) {
            best = Some(id);
            value = score;
        }
    }
    best.ok_or(Error::InvalidLogits)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ties_and_masked_tokens() {
        assert_eq!(greedy_unmasked(&[3., 2., 2.], |id| id != 0).unwrap(), 1);
        assert!(greedy_unmasked(&[1.], |_| false).is_err());
        assert!(greedy_unmasked(&[f32::NAN, 1.], |id| id != 0).is_err());
        assert_eq!(greedy(&[f32::NEG_INFINITY, 1., 1.]).unwrap(), 1);
        for invalid in [
            &[][..],
            &[f32::NEG_INFINITY],
            &[0., f32::NAN],
            &[f32::INFINITY],
        ] {
            assert!(greedy(invalid).is_err());
        }
    }
}
