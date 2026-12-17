//! Isolated compute experiments. No automatic inference routing.
#![deny(unsafe_code)]

pub mod device;
pub mod kernel;
pub mod simulator;
#[cfg(feature = "smol")]
pub mod smol;
