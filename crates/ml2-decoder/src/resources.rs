//! Admission reserves extra space before copying a full model into RAM.
pub(crate) const WEIGHT_HEADROOM: u64 = 768 << 20;
pub(crate) use ml2_policy::available_memory;
