use ml2_compute::device::{self, vendors, vulkan};
use ml2_hardware::{
    cpu_settings::{CpuHardware, CpuSelection},
    memory, platforms, snapdragon, topology,
};
use serde_json::json;
use std::io::{self, Write};

pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    let model = snapdragon::soc_model();
    let platform = model.as_deref().and_then(snapdragon::platform);
    let soc_platform = model.as_deref().and_then(platforms::identify);
    let vendor_probes: Vec<_> = vendors::probe_all()
        .into_iter()
        .map(|p| {
            json!({
                "vendor": p.vendor.name(),
                "vulkan_vendor_id": format!("0x{:04x}", p.vendor.vendor_id()),
                "device_node": p.device_node,
                "status": p.status.name(),
                "model_label": p.model_label,
                "os_error": p.os_error,
                "direct_ioctl_supported": p.direct_ioctl_supported,
                "recommended_backend": p.recommended_backend,
                "note": p.note,
            })
        })
        .collect();
    let vulkan_report = match vulkan::probe_devices() {
        vulkan::VulkanStatus::Unavailable => json!({ "status": "unavailable", "devices": [] }),
        vulkan::VulkanStatus::NoComputeDevice => {
            json!({ "status": "no_compute_device", "devices": [] })
        }
        vulkan::VulkanStatus::Ready(devs) => json!({
            "status": "ready",
            "devices": devs.into_iter().map(|d| json!({
                "vendor": d.vendor().name(),
                "vendor_id": format!("0x{:04x}", d.vendor_id),
                "device_id": format!("0x{:04x}", d.device_id),
                "api_version": format!(
                    "{}.{}.{}",
                    (d.api_version >> 22) & 0x7f,
                    (d.api_version >> 12) & 0x3ff,
                    d.api_version & 0xfff
                ),
                "device_name": d.device_name,
                "compute_queue_family": d.compute_queue_family,
                "max_workgroup_size_x": d.max_workgroup_size_x,
                "max_storage_buffer_range": d.max_storage_buffer_range,
            })).collect::<Vec<_>>(),
        }),
    };
    let cpu = CpuHardware::detect();
    let settings = CpuSelection::automatic_for(&cpu).settings();
    let gpu = device::probe();
    let identity = gpu.identity.as_ref();
    let info = identity.and_then(|id| id.info.as_ref().ok());
    let ram = ml2_policy::system_memory();
    let detected = ml2_runtime::arm_isa::detect_hardware();
    let experimental_isa = ml2_runtime::arm_isa::capabilities().experimental_isa;
    let report = json!({
        "schema_version": 1,
        "soc_model": model,
        "snapdragon": platform.map(|part| json!({
            "series": part.series,
            "platform": part.platform,
            "nominal_adreno": part.adreno,
        })),
        "platform": soc_platform.map(|part| json!({
            "vendor": part.vendor.name(),
            "name": part.name,
            "gpu_arch": part.gpu_arch.name(),
            "gpu_name": part.gpu_name,
            "vulkan_vendor_id": format!("0x{:04x}", part.gpu_arch.vulkan_vendor_id()),
            "recommended_backend": part.gpu_arch.recommended_backend(),
        })),
        "gpu_vendors": vendor_probes,
        "vulkan": vulkan_report,
        "cpu": {
            "architecture": std::env::consts::ARCH,
            "eligible_cpus": cpu.eligible,
            "max_khz_by_cpu": cpu.max_khz,
            "common_l1_bytes": topology::common_l1_bytes(&cpu.eligible),
            "available_parallelism": cpu.available,
            "automatic_threads": settings.threads,
            "automatic_placement": settings.core_set.name(),
            "neon": detected.neon,
            "dotprod": cpu.dotprod,
            "i8mm": detected.i8mm,
            "fp16": detected.fp16,
            "bf16": detected.bf16,
            "sve": detected.sve,
            "sve2": detected.sve2,
            "sme": detected.sme,
            "sme2": detected.sme2,
            "sve_vl_bytes": detected.sve_vl_bytes,
            "experimental_isa": experimental_isa,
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
