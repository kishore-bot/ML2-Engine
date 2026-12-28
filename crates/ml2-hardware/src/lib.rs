//! Process-visible CPU topology, execution settings and thermal status.
pub mod affinity;
pub mod condition;
pub mod cpu_settings;
pub mod hints;
pub mod memory;
pub mod plan;
pub mod platforms;
pub mod thermal;
pub mod topology;

/// A conservative starting width for a pool. Call at setup, outside token loops.
pub fn recommend_threads() -> usize {
    cpu_settings::CpuSelection::automatic().settings().threads
}
pub mod snapdragon;
