use ml2_compute::device;
use ml2_hardware::{
    cpu_settings::{CpuHardware, CpuSelection},
    memory, snapdragon, topology,
};
use serde_json::json;
use std::io::{self, Write};

pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    let model = snapdragon::soc_model();
    let platform = model.as_deref().and_then(snapdragon::platform);
    let cpu = CpuHardware::detect();
    let settings = CpuSelection::automatic_for(&cpu).settings();
    let gpu = device::probe();
    let identity = gpu.identity.as_ref();
    let info = identity.and_then(|id| id.info.as_ref().ok());
    let ram = ml2_policy::system_memory();
    #[cfg(target_arch = "aarch64")]
    let (neon, i8mm) = (
        std::arch::is_aarch64_feature_detected!("neon"),
        std::arch::is_aarch64_feature_detected!("i8mm"),
    );
    #[cfg(not(target_arch = "aarch64"))]
    let (neon, i8mm) = (false, false);
    let report = json!({
        "schema_version": 1,
        "soc_model": model,
        "snapdragon": platform.map(|part| json!({
            "series": part.series,
            "platform": part.platform,
            "nominal_adreno": part.adreno,
        })),
        "cpu": {
            "architecture": std::env::consts::ARCH,
            "eligible_cpus": cpu.eligible,
            "max_khz_by_cpu": cpu.max_khz,
            "common_l1_bytes": topology::common_l1_bytes(&cpu.eligible),
            "available_parallelism": cpu.available,
            "automatic_threads": settings.threads,
            "automatic_placement": settings.core_set.name(),
            "neon": neon,
            "dotprod": cpu.dotprod,
            "i8mm": i8mm,
        },
        "gpu": {
            "kgsl_access": gpu.access.name(),
            "os_error": gpu.os_error,
            "model_label": gpu.model_label,
            "device_id": info.map(|info| info.device_id),
            "chip_id": info.map(|info| format!("0x{:08x}", info.chip_id)),
            "kgsl_version": identity.and_then(|id| id.compatibility.as_ref().ok()),
            "device_info_error": identity.and_then(|id| id.info.as_ref().err()),
            "kgsl_version_error": identity.and_then(|id| id.compatibility.as_ref().err()),
            "q8_rows_identity_matches": identity.is_some_and(device::Identity::matches_q8_rows),
        },
        "memory": {
            "total_bytes": ram.total_bytes,
            "available_bytes": ram.available_bytes,
            "page_bytes": memory::page_size(),
        },
    });
    let mut out = io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, &report)?;
    writeln!(out)?;
    Ok(())
}
