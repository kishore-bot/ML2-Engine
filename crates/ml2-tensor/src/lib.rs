//! Quantized weights, GGUF indexing and CPU kernels.
pub use ml2_hardware::{affinity, cpu_settings, hints, snapdragon, topology};
pub mod arm_isa;
pub mod cpu;
pub mod dispatch;
pub mod gguf;
pub mod q8;
pub mod quant;
