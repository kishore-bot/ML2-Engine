//! Cross-vendor Vulkan 1.1+ compute loader and row-dispatch validation backend.
//!
//! All `unsafe` FFI is strictly isolated inside the private `loader` submodule
//! (matching `device::kgsl` discipline). Shader validation, dispatch planning,
//! and bounds/aliasing checks are 100% safe Rust.

use std::{fmt, fs, io::Read, path::Path};

use super::vendors::GpuVendor;

/// Environment variable naming a directory holding compiled SPIR-V row shaders.
pub const VK_SHADER_DIR_ENV: &str = "ML2_VK_SHADER_DIR";

/// SPIR-V binary magic number (little-endian word 0).
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Maximum accepted SPIR-V binary size in bytes (1 MiB).
pub const MAX_SPIRV_BYTES: usize = 1 << 20;

/// Minimum SPIR-V header size in 32-bit words.
const MIN_SPIRV_WORDS: usize = 5;

/// Fixed workgroup size along X for row-wise mat-vec dispatches.
pub const ROW_GROUP_SIZE_X: u32 = 64;

/// Discovered Vulkan physical device with a compute-capable queue family.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanDeviceInfo {
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: u32,
    pub device_name: String,
    pub compute_queue_family: u32,
    pub max_workgroup_size_x: u32,
    pub max_storage_buffer_range: u64,
}

impl VulkanDeviceInfo {
    /// Classify the physical device vendor from its Vulkan `vendorID`.
    pub const fn vendor(&self) -> GpuVendor {
        GpuVendor::from_vendor_id(self.vendor_id)
    }
}

/// Result of probing for Vulkan 1.1+ compute devices via `libvulkan.so`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VulkanStatus {
    Unavailable,
    NoComputeDevice,
    Ready(Vec<VulkanDeviceInfo>),
}

/// Probe Vulkan physical devices via dynamic `dlopen` of `libvulkan.so.1` / `libvulkan.so`.
///
/// Returns [`VulkanStatus::Unavailable`] cleanly when no Vulkan loader exists
/// or `vkCreateInstance` fails.
pub fn probe_devices() -> VulkanStatus {
    #[cfg(any(target_os = "android", target_os = "linux"))]
    {
        loader::probe_devices()
    }
    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    {
        VulkanStatus::Unavailable
    }
}

/// Quantized weight row format supported by the Vulkan compute backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VkRowFormat {
    Q4_0,
    Q8_0,
    Q4K,
    Q6K,
}

impl VkRowFormat {
    /// All supported formats in canonical bundle order.
    pub const ALL: [Self; 4] = [Self::Q4_0, Self::Q8_0, Self::Q4K, Self::Q6K];

    /// Columns per quantization block.
    pub const fn block_cols(self) -> usize {
        match self {
            Self::Q4_0 | Self::Q8_0 => 32,
            Self::Q4K | Self::Q6K => 256,
        }
    }

    /// Bytes per quantization block of one row.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }

    /// Expected SPIR-V shader filename inside a shader bundle directory.
    pub const fn shader_name(self) -> &'static str {
        match self {
            Self::Q4_0 => "rows_q4_0.spv",
            Self::Q8_0 => "rows_q8_0.spv",
            Self::Q4K => "rows_q4_k.spv",
            Self::Q6K => "rows_q6_k.spv",
        }
    }

    /// Validate that `(rows, cols)` is non-empty and block-aligned for this format.
    pub fn validate_shape(self, rows: u32, cols: u32) -> Result<(), &'static str> {
        if rows == 0 {
            return Err("rows must be non-zero");
        }
        if cols == 0 {
            return Err("cols must be non-zero");
        }
        if !(cols as usize).is_multiple_of(self.block_cols()) {
            return Err("cols must be a multiple of block_cols");
        }
        Ok(())
    }
}

/// Validated SPIR-V compute shader module stored as aligned little-endian words.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpirvShader {
    pub format: VkRowFormat,
    pub words: Vec<u32>,
}

impl SpirvShader {
    /// Parse and validate a SPIR-V binary blob for `format`.
    pub fn from_bytes(format: VkRowFormat, bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.is_empty() {
            return Err("SPIR-V binary is empty");
        }
        if bytes.len() > MAX_SPIRV_BYTES {
            return Err("SPIR-V binary exceeds maximum size");
        }
        let (chunks, remainder) = bytes.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err("SPIR-V binary length must be 4-byte aligned");
        }
        let words: Vec<u32> = chunks.iter().copied().map(u32::from_le_bytes).collect();
        if words.len() < MIN_SPIRV_WORDS {
            return Err("SPIR-V binary is truncated");
        }
        if words[0] != SPIRV_MAGIC {
            return Err("invalid SPIR-V magic number");
        }
        Ok(Self { format, words })
    }
}

/// Validated bundle containing SPIR-V shaders for all four [`VkRowFormat`] variants.
#[derive(Debug, Clone)]
pub struct ShaderBundle {
    pub q4_0: SpirvShader,
    pub q8_0: SpirvShader,
    pub q4_k: SpirvShader,
    pub q6_k: SpirvShader,
}

impl ShaderBundle {
    /// Load and validate all four row shaders from `dir`.
    pub fn load_dir(dir: &Path) -> Result<Self, String> {
        fn load_one(dir: &Path, format: VkRowFormat) -> Result<SpirvShader, String> {
            let path = dir.join(format.shader_name());
            let file = fs::File::open(&path)
                .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
            let mut bytes = Vec::new();
            file.take((MAX_SPIRV_BYTES as u64) + 1)
                .read_to_end(&mut bytes)
                .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            SpirvShader::from_bytes(format, &bytes)
                .map_err(|e| format!("invalid shader {}: {e}", path.display()))
        }

        Ok(Self {
            q4_0: load_one(dir, VkRowFormat::Q4_0)?,
            q8_0: load_one(dir, VkRowFormat::Q8_0)?,
            q4_k: load_one(dir, VkRowFormat::Q4K)?,
            q6_k: load_one(dir, VkRowFormat::Q6K)?,
        })
    }

    /// Load and validate shaders from the directory named by `ML2_VK_SHADER_DIR`.
    pub fn load_from_env() -> Result<Self, String> {
        let dir = std::env::var_os(VK_SHADER_DIR_ENV)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| format!("{VK_SHADER_DIR_ENV} is not set"))?;
        Self::load_dir(Path::new(&dir))
    }

    /// Retrieve the validated shader for `format`.
    pub const fn get(&self, format: VkRowFormat) -> &SpirvShader {
        match format {
            VkRowFormat::Q4_0 => &self.q4_0,
            VkRowFormat::Q8_0 => &self.q8_0,
            VkRowFormat::Q4K => &self.q4_k,
            VkRowFormat::Q6K => &self.q6_k,
        }
    }
}

/// Push constants matching the row-dispatch SPIR-V ABI (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowPushConstants {
    pub rows: u32,
    pub blocks: u32,
    pub weight_offset_words: u32,
    pub output_offset: u32,
}

const _: () = assert!(size_of::<RowPushConstants>() == 16);

/// Validated dispatch geometry and byte requirements for one row-matvec call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispatchPlan {
    pub format: VkRowFormat,
    pub group_size_x: u32,
    pub group_count_x: u32,
    pub blocks_per_row: u32,
    pub weight_bytes: u64,
    pub input_elems: u64,
    pub output_elems: u64,
    pub push_constants: RowPushConstants,
}

/// Compute an overflow-safe dispatch plan for `(format, rows, cols)`.
pub fn plan_dispatch(
    format: VkRowFormat,
    rows: u32,
    cols: u32,
    max_workgroup_count_x: u32,
) -> Result<DispatchPlan, &'static str> {
    format.validate_shape(rows, cols)?;
    if max_workgroup_count_x == 0 {
        return Err("max_workgroup_count_x must be non-zero");
    }
    let group_size_x = ROW_GROUP_SIZE_X;
    let group_count_x = rows.div_ceil(group_size_x);
    if group_count_x > max_workgroup_count_x {
        return Err("dispatch exceeds max_workgroup_count_x");
    }
    let blocks_per_row = cols / (format.block_cols() as u32);
    let row_bytes = (blocks_per_row as u64)
        .checked_mul(format.block_bytes() as u64)
        .ok_or("row byte size overflow")?;
    let weight_bytes = (rows as u64)
        .checked_mul(row_bytes)
        .ok_or("weight byte size overflow")?;
    let input_elems = cols as u64;
    let output_elems = rows as u64;
    Ok(DispatchPlan {
        format,
        group_size_x,
        group_count_x,
        blocks_per_row,
        weight_bytes,
        input_elems,
        output_elems,
        push_constants: RowPushConstants {
            rows,
            blocks: blocks_per_row,
            weight_offset_words: 0,
            output_offset: 0,
        },
    })
}

/// Opaque handle identifying a buffer owned by a [`ComputeBackend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferHandle(pub u64);

/// Abstract compute execution backend for row-wise quantized matrix-vector ops.
pub trait ComputeBackend {
    type Error: fmt::Display;

    fn max_workgroup_count_x(&self) -> u32;
    fn max_storage_buffer_range(&self) -> u64;
    fn buffer_size_bytes(&self, buffer: BufferHandle) -> Option<u64>;
    fn dispatch_rows(
        &mut self,
        plan: &DispatchPlan,
        weights: BufferHandle,
        input: BufferHandle,
        output: BufferHandle,
    ) -> Result<(), Self::Error>;
}

/// Safe dispatch wrapper enforcing shape, workgroup, bounds, range, and aliasing checks.
pub struct VulkanRowEngine<B: ComputeBackend> {
    backend: B,
}

impl<B: ComputeBackend> VulkanRowEngine<B> {
    pub const fn new(backend: B) -> Self {
        Self { backend }
    }

    pub const fn backend(&self) -> &B {
        &self.backend
    }

    pub const fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    pub fn into_backend(self) -> B {
        self.backend
    }

    /// Validate all invariants and dispatch a row-wise quantized mat-vec job.
    #[allow(clippy::too_many_arguments)]
    pub fn run_rows(
        &mut self,
        format: VkRowFormat,
        rows: u32,
        cols: u32,
        weights: BufferHandle,
        weight_offset_words: u32,
        input: BufferHandle,
        output: BufferHandle,
        output_offset: u32,
    ) -> Result<DispatchPlan, String> {
        if output == weights {
            return Err("output buffer must not alias weights buffer".to_owned());
        }
        if output == input {
            return Err("output buffer must not alias input buffer".to_owned());
        }

        let mut plan = plan_dispatch(format, rows, cols, self.backend.max_workgroup_count_x())
            .map_err(str::to_owned)?;
        plan.push_constants.weight_offset_words = weight_offset_words;
        plan.push_constants.output_offset = output_offset;

        let weight_offset_bytes = (weight_offset_words as u64)
            .checked_mul(4)
            .ok_or_else(|| "weight offset overflow".to_owned())?;
        let weight_end = weight_offset_bytes
            .checked_add(plan.weight_bytes)
            .ok_or_else(|| "weight range overflow".to_owned())?;
        let input_bytes = plan
            .input_elems
            .checked_mul(4)
            .ok_or_else(|| "input size overflow".to_owned())?;
        let output_offset_bytes = (output_offset as u64)
            .checked_mul(4)
            .ok_or_else(|| "output offset overflow".to_owned())?;
        let output_bytes = plan
            .output_elems
            .checked_mul(4)
            .ok_or_else(|| "output size overflow".to_owned())?;
        let output_end = output_offset_bytes
            .checked_add(output_bytes)
            .ok_or_else(|| "output range overflow".to_owned())?;

        let max_range = self.backend.max_storage_buffer_range();
        if weight_end > max_range {
            return Err("weights range exceeds max_storage_buffer_range".to_owned());
        }
        if input_bytes > max_range {
            return Err("input range exceeds max_storage_buffer_range".to_owned());
        }
        if output_end > max_range {
            return Err("output range exceeds max_storage_buffer_range".to_owned());
        }

        let weight_cap = self
            .backend
            .buffer_size_bytes(weights)
            .ok_or_else(|| "unknown weights buffer".to_owned())?;
        if weight_end > weight_cap {
            return Err("weights buffer too small".to_owned());
        }
        let input_cap = self
            .backend
            .buffer_size_bytes(input)
            .ok_or_else(|| "unknown input buffer".to_owned())?;
        if input_bytes > input_cap {
            return Err("input buffer too small".to_owned());
        }
        let output_cap = self
            .backend
            .buffer_size_bytes(output)
            .ok_or_else(|| "unknown output buffer".to_owned())?;
        if output_end > output_cap {
            return Err("output buffer too small".to_owned());
        }

        self.backend
            .dispatch_rows(&plan, weights, input, output)
            .map_err(|e| e.to_string())?;
        Ok(plan)
    }
}

#[cfg(any(target_os = "android", target_os = "linux"))]
#[allow(unsafe_code)]
mod loader {
    use std::{
        ffi::{CStr, c_char, c_int, c_void},
        mem::{offset_of, transmute},
        ptr,
    };

    use super::{VulkanDeviceInfo, VulkanStatus};

    const RTLD_LAZY: c_int = 0x1;
    const RTLD_LOCAL: c_int = 0x0;

    type VkBool32 = u32;
    type VkDeviceSize = u64;
    type VkFlags = u32;
    type VkResult = i32;
    type VkStructureType = u32;
    type VkQueueFlags = VkFlags;
    type VkSampleCountFlags = VkFlags;
    type VkInstance = *mut c_void;
    type VkPhysicalDevice = *mut c_void;

    const VK_SUCCESS: VkResult = 0;
    const VK_INCOMPLETE: VkResult = 5;
    const VK_STRUCTURE_TYPE_APPLICATION_INFO: VkStructureType = 0;
    const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: VkStructureType = 1;
    const VK_QUEUE_GRAPHICS_BIT: VkQueueFlags = 0x0000_0001;
    const VK_QUEUE_COMPUTE_BIT: VkQueueFlags = 0x0000_0002;
    const VK_API_VERSION_1_1: u32 = (1 << 22) | (1 << 12);
    const VK_MAX_PHYSICAL_DEVICE_NAME_SIZE: usize = 256;
    const VK_UUID_SIZE: usize = 16;
    const MAX_ENUM_COUNT: usize = 64;

    #[repr(C)]
    struct VkApplicationInfo {
        s_type: VkStructureType,
        p_next: *const c_void,
        p_application_name: *const c_char,
        application_version: u32,
        p_engine_name: *const c_char,
        engine_version: u32,
        api_version: u32,
    }

    #[repr(C)]
    struct VkInstanceCreateInfo {
        s_type: VkStructureType,
        p_next: *const c_void,
        flags: VkFlags,
        p_application_info: *const VkApplicationInfo,
        enabled_layer_count: u32,
        pp_enabled_layer_names: *const *const c_char,
        enabled_extension_count: u32,
        pp_enabled_extension_names: *const *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkExtent3D {
        width: u32,
        height: u32,
        depth: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct VkQueueFamilyProperties {
        queue_flags: VkQueueFlags,
        queue_count: u32,
        timestamp_valid_bits: u32,
        min_image_transfer_granularity: VkExtent3D,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkPhysicalDeviceLimits {
        max_image_dimension_1d: u32,
        max_image_dimension_2d: u32,
        max_image_dimension_3d: u32,
        max_image_dimension_cube: u32,
        max_image_array_layers: u32,
        max_texel_buffer_elements: u32,
        max_uniform_buffer_range: u32,
        max_storage_buffer_range: u32,
        max_push_constants_size: u32,
        max_memory_allocation_count: u32,
        max_sampler_allocation_count: u32,
        buffer_image_granularity: VkDeviceSize,
        sparse_address_space_size: VkDeviceSize,
        max_bound_descriptor_sets: u32,
        max_per_stage_descriptor_samplers: u32,
        max_per_stage_descriptor_uniform_buffers: u32,
        max_per_stage_descriptor_storage_buffers: u32,
        max_per_stage_descriptor_sampled_images: u32,
        max_per_stage_descriptor_storage_images: u32,
        max_per_stage_descriptor_input_attachments: u32,
        max_per_stage_resources: u32,
        max_descriptor_set_samplers: u32,
        max_descriptor_set_uniform_buffers: u32,
        max_descriptor_set_uniform_buffers_dynamic: u32,
        max_descriptor_set_storage_buffers: u32,
        max_descriptor_set_storage_buffers_dynamic: u32,
        max_descriptor_set_sampled_images: u32,
        max_descriptor_set_storage_images: u32,
        max_descriptor_set_input_attachments: u32,
        max_vertex_input_attributes: u32,
        max_vertex_input_bindings: u32,
        max_vertex_input_attribute_offset: u32,
        max_vertex_input_binding_stride: u32,
        max_vertex_output_components: u32,
        max_tessellation_generation_level: u32,
        max_tessellation_patch_size: u32,
        max_tessellation_control_per_vertex_input_components: u32,
        max_tessellation_control_per_vertex_output_components: u32,
        max_tessellation_control_per_patch_output_components: u32,
        max_tessellation_control_total_output_components: u32,
        max_tessellation_evaluation_input_components: u32,
        max_tessellation_evaluation_output_components: u32,
        max_geometry_shader_invocations: u32,
        max_geometry_input_components: u32,
        max_geometry_output_components: u32,
        max_geometry_output_vertices: u32,
        max_geometry_total_output_components: u32,
        max_fragment_input_components: u32,
        max_fragment_output_attachments: u32,
        max_fragment_dual_src_attachments: u32,
        max_fragment_combined_output_resources: u32,
        max_compute_shared_memory_size: u32,
        max_compute_work_group_count: [u32; 3],
        max_compute_work_group_invocations: u32,
        max_compute_work_group_size: [u32; 3],
        sub_pixel_precision_bits: u32,
        sub_texel_precision_bits: u32,
        mipmap_precision_bits: u32,
        max_draw_indexed_index_value: u32,
        max_draw_indirect_count: u32,
        max_sampler_lod_bias: f32,
        max_sampler_anisotropy: f32,
        max_viewports: u32,
        max_viewport_dimensions: [u32; 2],
        viewport_bounds_range: [f32; 2],
        viewport_sub_pixel_bits: u32,
        min_memory_map_alignment: usize,
        min_texel_buffer_offset_alignment: VkDeviceSize,
        min_uniform_buffer_offset_alignment: VkDeviceSize,
        min_storage_buffer_offset_alignment: VkDeviceSize,
        min_texel_offset: i32,
        max_texel_offset: u32,
        min_texel_gather_offset: i32,
        max_texel_gather_offset: u32,
        min_interpolation_offset: f32,
        max_interpolation_offset: f32,
        sub_pixel_interpolation_offset_bits: u32,
        max_framebuffer_width: u32,
        max_framebuffer_height: u32,
        max_framebuffer_layers: u32,
        framebuffer_color_sample_counts: VkSampleCountFlags,
        framebuffer_depth_sample_counts: VkSampleCountFlags,
        framebuffer_stencil_sample_counts: VkSampleCountFlags,
        framebuffer_no_attachments_sample_counts: VkSampleCountFlags,
        max_color_attachments: u32,
        sampled_image_color_sample_counts: VkSampleCountFlags,
        sampled_image_integer_sample_counts: VkSampleCountFlags,
        sampled_image_depth_sample_counts: VkSampleCountFlags,
        sampled_image_stencil_sample_counts: VkSampleCountFlags,
        storage_image_sample_counts: VkSampleCountFlags,
        max_sample_mask_words: u32,
        timestamp_compute_and_graphics: VkBool32,
        timestamp_period: f32,
        max_clip_distances: u32,
        max_cull_distances: u32,
        max_combined_clip_and_cull_distances: u32,
        discrete_queue_priorities: u32,
        point_size_range: [f32; 2],
        line_width_range: [f32; 2],
        point_size_granularity: f32,
        line_width_granularity: f32,
        strict_lines: VkBool32,
        standard_sample_locations: VkBool32,
        optimal_buffer_copy_offset_alignment: VkDeviceSize,
        optimal_buffer_copy_row_pitch_alignment: VkDeviceSize,
        non_coherent_atom_size: VkDeviceSize,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkPhysicalDeviceSparseProperties {
        residency_standard_2d_block_shape: VkBool32,
        residency_standard_2d_multisample_block_shape: VkBool32,
        residency_standard_3d_block_shape: VkBool32,
        residency_aligned_mip_size: VkBool32,
        residency_non_resident_strict: VkBool32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct VkPhysicalDeviceProperties {
        api_version: u32,
        driver_version: u32,
        vendor_id: u32,
        device_id: u32,
        device_type: u32,
        device_name: [u8; VK_MAX_PHYSICAL_DEVICE_NAME_SIZE],
        pipeline_cache_uuid: [u8; VK_UUID_SIZE],
        limits: VkPhysicalDeviceLimits,
        sparse_properties: VkPhysicalDeviceSparseProperties,
    }

    // Verify Vulkan 1.1 LP64 ABI layout at compile time.
    #[cfg(target_pointer_width = "64")]
    const _: () = {
        assert!(size_of::<VkApplicationInfo>() == 48);
        assert!(size_of::<VkInstanceCreateInfo>() == 64);
        assert!(size_of::<VkExtent3D>() == 12);
        assert!(size_of::<VkQueueFamilyProperties>() == 24);
        assert!(size_of::<VkPhysicalDeviceLimits>() == 504);
        assert!(size_of::<VkPhysicalDeviceSparseProperties>() == 20);
        assert!(size_of::<VkPhysicalDeviceProperties>() == 824);
        assert!(offset_of!(VkPhysicalDeviceProperties, vendor_id) == 8);
        assert!(offset_of!(VkPhysicalDeviceProperties, device_id) == 12);
        assert!(offset_of!(VkPhysicalDeviceProperties, device_name) == 20);
        assert!(offset_of!(VkPhysicalDeviceProperties, limits) == 296);
        assert!(offset_of!(VkPhysicalDeviceLimits, max_storage_buffer_range) == 28);
        assert!(offset_of!(VkPhysicalDeviceLimits, max_compute_work_group_count) == 220);
        assert!(offset_of!(VkPhysicalDeviceLimits, max_compute_work_group_size) == 236);
        assert!(offset_of!(VkPhysicalDeviceLimits, min_memory_map_alignment) == 304);
        assert!(offset_of!(VkPhysicalDeviceLimits, min_storage_buffer_offset_alignment) == 328);
        assert!(offset_of!(VkPhysicalDeviceLimits, non_coherent_atom_size) == 496);
        assert!(offset_of!(VkPhysicalDeviceProperties, sparse_properties) == 800);
    };

    type PfnVkVoidFunction = Option<unsafe extern "system" fn()>;
    type PfnVkGetInstanceProcAddr =
        unsafe extern "system" fn(instance: VkInstance, p_name: *const c_char) -> PfnVkVoidFunction;
    type PfnVkCreateInstance = unsafe extern "system" fn(
        p_create_info: *const VkInstanceCreateInfo,
        p_allocator: *const c_void,
        p_instance: *mut VkInstance,
    ) -> VkResult;
    type PfnVkDestroyInstance =
        unsafe extern "system" fn(instance: VkInstance, p_allocator: *const c_void);
    type PfnVkEnumeratePhysicalDevices = unsafe extern "system" fn(
        instance: VkInstance,
        p_physical_device_count: *mut u32,
        p_physical_devices: *mut VkPhysicalDevice,
    ) -> VkResult;
    type PfnVkGetPhysicalDeviceProperties = unsafe extern "system" fn(
        physical_device: VkPhysicalDevice,
        p_properties: *mut VkPhysicalDeviceProperties,
    );
    type PfnVkGetPhysicalDeviceQueueFamilyProperties = unsafe extern "system" fn(
        physical_device: VkPhysicalDevice,
        p_queue_family_property_count: *mut u32,
        p_queue_family_properties: *mut VkQueueFamilyProperties,
    );

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    struct DynamicLib {
        handle: *mut c_void,
    }

    impl DynamicLib {
        fn open_vulkan() -> Option<Self> {
            for name in [c"libvulkan.so.1", c"libvulkan.so"] {
                // SAFETY: `name` is a static NUL-terminated string and flags are standard POSIX values.
                let handle = unsafe { dlopen(name.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
                if !handle.is_null() {
                    return Some(Self { handle });
                }
            }
            None
        }

        fn symbol(&self, name: &CStr) -> *mut c_void {
            // SAFETY: `self.handle` is a live handle returned by `dlopen`, and `name` is NUL-terminated.
            unsafe { dlsym(self.handle, name.as_ptr()) }
        }
    }

    impl Drop for DynamicLib {
        fn drop(&mut self) {
            // SAFETY: `self.handle` was returned by `dlopen` and is closed exactly once on drop.
            // `InstanceGuard` is always declared after `DynamicLib` so it drops before `dlclose`.
            unsafe {
                let _ = dlclose(self.handle);
            }
        }
    }

    struct InstanceGuard {
        instance: VkInstance,
        destroy: PfnVkDestroyInstance,
    }

    impl Drop for InstanceGuard {
        fn drop(&mut self) {
            // SAFETY: `self.instance` was created with a null allocator and is destroyed once
            // while the Vulkan loader library is still mapped.
            unsafe { (self.destroy)(self.instance, ptr::null()) };
        }
    }

    fn load_instance_fn(
        get_proc: PfnVkGetInstanceProcAddr,
        instance: VkInstance,
        name: &CStr,
    ) -> Option<unsafe extern "system" fn()> {
        // SAFETY: `get_proc` is the loader's `vkGetInstanceProcAddr`, `name` is NUL-terminated.
        unsafe { get_proc(instance, name.as_ptr()) }
    }

    fn sanitize_device_name(raw: &[u8; VK_MAX_PHYSICAL_DEVICE_NAME_SIZE]) -> String {
        let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
        std::str::from_utf8(&raw[..end])
            .ok()
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.bytes().all(|b| b == b' ' || b.is_ascii_graphic()))
            .unwrap_or("unknown")
            .to_owned()
    }

    fn pick_compute_queue_family(families: &[VkQueueFamilyProperties]) -> Option<u32> {
        let mut fallback = None;
        for (idx, fam) in families.iter().enumerate() {
            if fam.queue_count == 0 || (fam.queue_flags & VK_QUEUE_COMPUTE_BIT) == 0 {
                continue;
            }
            let idx_u32 = u32::try_from(idx).ok()?;
            if (fam.queue_flags & VK_QUEUE_GRAPHICS_BIT) == 0 {
                return Some(idx_u32);
            }
            if fallback.is_none() {
                fallback = Some(idx_u32);
            }
        }
        fallback
    }

    pub(super) fn probe_devices() -> VulkanStatus {
        let Some(lib) = DynamicLib::open_vulkan() else {
            return VulkanStatus::Unavailable;
        };

        let get_proc_sym = lib.symbol(c"vkGetInstanceProcAddr");
        if get_proc_sym.is_null() {
            return VulkanStatus::Unavailable;
        }
        // SAFETY: Vulkan loader guarantees `vkGetInstanceProcAddr` matches `PFN_vkGetInstanceProcAddr`.
        let get_proc: PfnVkGetInstanceProcAddr = unsafe { transmute(get_proc_sym) };

        let Some(create_sym) = load_instance_fn(get_proc, ptr::null_mut(), c"vkCreateInstance")
        else {
            return VulkanStatus::Unavailable;
        };
        // SAFETY: Loaded from Vulkan loader under exact canonical name `vkCreateInstance`.
        let create_instance: PfnVkCreateInstance = unsafe { transmute(create_sym) };

        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: c"ml2-compute".as_ptr(),
            application_version: 1,
            p_engine_name: c"ml2-engine".as_ptr(),
            engine_version: 1,
            api_version: VK_API_VERSION_1_1,
        };
        let create_info = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
        };

        let mut instance: VkInstance = ptr::null_mut();
        // SAFETY: `create_info` and `app_info` remain valid for the duration of the call,
        // and `instance` is a valid writable pointer.
        let rc = unsafe { create_instance(&create_info, ptr::null(), &mut instance) };
        if rc != VK_SUCCESS || instance.is_null() {
            return VulkanStatus::Unavailable;
        }

        let Some(destroy_sym) = load_instance_fn(get_proc, instance, c"vkDestroyInstance") else {
            return VulkanStatus::Unavailable;
        };
        // SAFETY: Loaded from `vkGetInstanceProcAddr` for exact canonical name `vkDestroyInstance`.
        let destroy_instance: PfnVkDestroyInstance = unsafe { transmute(destroy_sym) };
        // Declared after `lib` so `instance` is destroyed before `dlclose`.
        let guard = InstanceGuard {
            instance,
            destroy: destroy_instance,
        };

        let (Some(enum_sym), Some(props_sym), Some(queue_sym)) = (
            load_instance_fn(get_proc, guard.instance, c"vkEnumeratePhysicalDevices"),
            load_instance_fn(get_proc, guard.instance, c"vkGetPhysicalDeviceProperties"),
            load_instance_fn(
                get_proc,
                guard.instance,
                c"vkGetPhysicalDeviceQueueFamilyProperties",
            ),
        ) else {
            return VulkanStatus::Unavailable;
        };
        // SAFETY: Each symbol was queried from `vkGetInstanceProcAddr` on the live instance
        // using its exact Vulkan 1.1 function name.
        let enum_devices: PfnVkEnumeratePhysicalDevices = unsafe { transmute(enum_sym) };
        let get_props: PfnVkGetPhysicalDeviceProperties = unsafe { transmute(props_sym) };
        let get_queues: PfnVkGetPhysicalDeviceQueueFamilyProperties =
            unsafe { transmute(queue_sym) };

        let mut count: u32 = 0;
        // SAFETY: Passing null output pointer queries the physical device count per Vulkan spec.
        let rc = unsafe { enum_devices(guard.instance, &mut count, ptr::null_mut()) };
        if rc != VK_SUCCESS || count == 0 {
            return VulkanStatus::NoComputeDevice;
        }
        let capped = (count as usize).min(MAX_ENUM_COUNT);
        let mut count_capped = capped as u32;
        let mut phys_devices: Vec<VkPhysicalDevice> = vec![ptr::null_mut(); capped];
        // SAFETY: `phys_devices` has capacity and length `count_capped`.
        let rc =
            unsafe { enum_devices(guard.instance, &mut count_capped, phys_devices.as_mut_ptr()) };
        if rc != VK_SUCCESS && rc != VK_INCOMPLETE {
            return VulkanStatus::Unavailable;
        }
        phys_devices.truncate((count_capped as usize).min(capped));

        let mut devices = Vec::new();
        for phys in phys_devices {
            if phys.is_null() {
                continue;
            }
            let mut qcount: u32 = 0;
            // SAFETY: Passing null output pointer queries queue family count per Vulkan spec.
            unsafe { get_queues(phys, &mut qcount, ptr::null_mut()) };
            if qcount == 0 {
                continue;
            }
            let qcap = (qcount as usize).min(MAX_ENUM_COUNT);
            let mut qcount_capped = qcap as u32;
            let mut families = vec![VkQueueFamilyProperties::default(); qcap];
            // SAFETY: `families` has length `qcount_capped` and element layout matches LP64 Vulkan 1.1.
            unsafe { get_queues(phys, &mut qcount_capped, families.as_mut_ptr()) };
            families.truncate((qcount_capped as usize).min(qcap));

            let Some(compute_queue_family) = pick_compute_queue_family(&families) else {
                continue;
            };

            // SAFETY: `VkPhysicalDeviceProperties` is a plain C struct of integers/floats/byte arrays;
            // all-zero bit pattern is valid before Vulkan fills it.
            let mut props: VkPhysicalDeviceProperties = unsafe { std::mem::zeroed() };
            // SAFETY: `phys` is a valid physical device handle and `props` matches LP64 Vulkan 1.1 layout.
            unsafe { get_props(phys, &mut props) };

            devices.push(VulkanDeviceInfo {
                vendor_id: props.vendor_id,
                device_id: props.device_id,
                api_version: props.api_version,
                device_name: sanitize_device_name(&props.device_name),
                compute_queue_family,
                max_workgroup_size_x: props.limits.max_compute_work_group_size[0],
                max_storage_buffer_range: u64::from(props.limits.max_storage_buffer_range),
            });
        }

        if devices.is_empty() {
            VulkanStatus::NoComputeDevice
        } else {
            VulkanStatus::Ready(devices)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn valid_spv_bytes(extra_words: &[u32]) -> Vec<u8> {
        let mut words = vec![SPIRV_MAGIC, 0x0001_0000, 0, 1, 0];
        words.extend_from_slice(extra_words);
        let mut bytes = Vec::with_capacity(words.len() * 4);
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }

    #[derive(Default)]
    struct MockBackend {
        max_wg_x: u32,
        max_range: u64,
        buffers: HashMap<BufferHandle, u64>,
        dispatches: Vec<(DispatchPlan, BufferHandle, BufferHandle, BufferHandle)>,
    }

    impl ComputeBackend for MockBackend {
        type Error = &'static str;

        fn max_workgroup_count_x(&self) -> u32 {
            self.max_wg_x
        }

        fn max_storage_buffer_range(&self) -> u64 {
            self.max_range
        }

        fn buffer_size_bytes(&self, buffer: BufferHandle) -> Option<u64> {
            self.buffers.get(&buffer).copied()
        }

        fn dispatch_rows(
            &mut self,
            plan: &DispatchPlan,
            weights: BufferHandle,
            input: BufferHandle,
            output: BufferHandle,
        ) -> Result<(), Self::Error> {
            self.dispatches.push((*plan, weights, input, output));
            Ok(())
        }
    }

    #[test]
    fn spirv_shader_validation_rules() {
        let ok = valid_spv_bytes(&[0x1234_5678]);
        let parsed = SpirvShader::from_bytes(VkRowFormat::Q4_0, &ok).unwrap();
        assert_eq!(parsed.format, VkRowFormat::Q4_0);
        assert_eq!(parsed.words.len(), 6);
        assert_eq!(parsed.words[0], SPIRV_MAGIC);
        assert_eq!(parsed.words[5], 0x1234_5678);

        assert!(SpirvShader::from_bytes(VkRowFormat::Q4_0, &[]).is_err());
        assert!(SpirvShader::from_bytes(VkRowFormat::Q8_0, &[0; 3]).is_err());
        assert!(SpirvShader::from_bytes(VkRowFormat::Q4K, &[0; 16]).is_err());

        let mut bad_magic = ok.clone();
        bad_magic[0..4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        assert!(SpirvShader::from_bytes(VkRowFormat::Q6K, &bad_magic).is_err());

        let mut too_big = vec![0u8; MAX_SPIRV_BYTES + 4];
        too_big[0..4].copy_from_slice(&SPIRV_MAGIC.to_le_bytes());
        assert!(SpirvShader::from_bytes(VkRowFormat::Q4_0, &too_big).is_err());
    }

    #[test]
    fn row_format_metadata_and_shape_validation() {
        assert_eq!(VkRowFormat::Q4_0.block_cols(), 32);
        assert_eq!(VkRowFormat::Q4_0.block_bytes(), 18);
        assert_eq!(VkRowFormat::Q4_0.shader_name(), "rows_q4_0.spv");

        assert_eq!(VkRowFormat::Q8_0.block_cols(), 32);
        assert_eq!(VkRowFormat::Q8_0.block_bytes(), 34);
        assert_eq!(VkRowFormat::Q8_0.shader_name(), "rows_q8_0.spv");

        assert_eq!(VkRowFormat::Q4K.block_cols(), 256);
        assert_eq!(VkRowFormat::Q4K.block_bytes(), 144);
        assert_eq!(VkRowFormat::Q4K.shader_name(), "rows_q4_k.spv");

        assert_eq!(VkRowFormat::Q6K.block_cols(), 256);
        assert_eq!(VkRowFormat::Q6K.block_bytes(), 210);
        assert_eq!(VkRowFormat::Q6K.shader_name(), "rows_q6_k.spv");

        assert!(VkRowFormat::Q4_0.validate_shape(1, 32).is_ok());
        assert!(VkRowFormat::Q4_0.validate_shape(0, 32).is_err());
        assert!(VkRowFormat::Q4_0.validate_shape(1, 0).is_err());
        assert!(VkRowFormat::Q4_0.validate_shape(1, 31).is_err());

        assert!(VkRowFormat::Q8_0.validate_shape(4, 64).is_ok());
        assert!(VkRowFormat::Q8_0.validate_shape(4, 48).is_err());

        assert!(VkRowFormat::Q4K.validate_shape(8, 256).is_ok());
        assert!(VkRowFormat::Q4K.validate_shape(8, 128).is_err());

        assert!(VkRowFormat::Q6K.validate_shape(8, 512).is_ok());
        assert!(VkRowFormat::Q6K.validate_shape(8, 300).is_err());
    }

    #[test]
    fn plan_dispatch_checks_bounds_and_workgroup_limits() {
        let plan = plan_dispatch(VkRowFormat::Q4_0, 65, 64, 65535).unwrap();
        assert_eq!(plan.group_size_x, 64);
        assert_eq!(plan.group_count_x, 2);
        assert_eq!(plan.blocks_per_row, 2);
        assert_eq!(plan.weight_bytes, 65 * 2 * 18);
        assert_eq!(plan.input_elems, 64);
        assert_eq!(plan.output_elems, 65);
        assert_eq!(plan.push_constants.rows, 65);
        assert_eq!(plan.push_constants.blocks, 2);

        // Workgroup limit exceeded.
        assert!(plan_dispatch(VkRowFormat::Q4_0, 65, 64, 1).is_err());
        assert!(plan_dispatch(VkRowFormat::Q4_0, 65, 64, 0).is_err());

        // Huge dimensions still compute safely without wrapping in u64.
        let max_aligned_cols = 0xFFFF_FF00u32;
        let huge = plan_dispatch(VkRowFormat::Q6K, u32::MAX, max_aligned_cols, u32::MAX).unwrap();
        let expected_blocks = max_aligned_cols / 256;
        assert_eq!(
            huge.weight_bytes,
            (u32::MAX as u64) * (expected_blocks as u64) * 210
        );
    }

    #[test]
    fn engine_executes_all_four_formats_and_rejects_bad_buffers() {
        let w = BufferHandle(1);
        let x = BufferHandle(2);
        let y = BufferHandle(3);

        let mut backend = MockBackend {
            max_wg_x: 1024,
            max_range: 1 << 24,
            buffers: HashMap::new(),
            dispatches: Vec::new(),
        };
        backend.buffers.insert(w, 1 << 20);
        backend.buffers.insert(x, 4096);
        backend.buffers.insert(y, 4096);

        let mut engine = VulkanRowEngine::new(backend);

        // All 4 formats succeed with non-zero offsets.
        for (format, cols) in [
            (VkRowFormat::Q4_0, 32),
            (VkRowFormat::Q8_0, 64),
            (VkRowFormat::Q4K, 256),
            (VkRowFormat::Q6K, 512),
        ] {
            let plan = engine.run_rows(format, 129, cols, w, 4, x, y, 8).unwrap();
            assert_eq!(plan.format, format);
            assert_eq!(plan.group_count_x, 3);
            assert_eq!(plan.push_constants.weight_offset_words, 4);
            assert_eq!(plan.push_constants.output_offset, 8);
        }
        assert_eq!(engine.backend().dispatches.len(), 4);

        // Aliasing rejections.
        assert!(
            engine
                .run_rows(VkRowFormat::Q4_0, 1, 32, w, 0, x, w, 0)
                .is_err()
        );
        assert!(
            engine
                .run_rows(VkRowFormat::Q4_0, 1, 32, w, 0, x, x, 0)
                .is_err()
        );

        // Unknown buffer.
        assert!(
            engine
                .run_rows(VkRowFormat::Q4_0, 1, 32, BufferHandle(99), 0, x, y, 0)
                .is_err()
        );

        // Offset pushes output past capacity.
        assert!(
            engine
                .run_rows(VkRowFormat::Q4_0, 2, 32, w, 0, x, y, 1023)
                .is_err()
        );

        // Storage buffer range cap enforced.
        engine.backend_mut().max_range = 16;
        assert!(
            engine
                .run_rows(VkRowFormat::Q4_0, 1, 32, w, 0, x, y, 0)
                .is_err()
        );
        assert_eq!(engine.backend().dispatches.len(), 4);
    }

    #[test]
    fn shader_bundle_loads_and_validates_directory() {
        let dir =
            std::env::temp_dir().join(format!("ml2-vk-shader-bundle-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for (i, format) in VkRowFormat::ALL.into_iter().enumerate() {
            fs::write(dir.join(format.shader_name()), valid_spv_bytes(&[i as u32])).unwrap();
        }
        let bundle = ShaderBundle::load_dir(&dir).unwrap();
        for (i, format) in VkRowFormat::ALL.into_iter().enumerate() {
            assert_eq!(bundle.get(format).format, format);
            assert_eq!(bundle.get(format).words[5], i as u32);
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn probe_devices_returns_clean_status_without_panicking() {
        let status = probe_devices();
        match status {
            VulkanStatus::Unavailable | VulkanStatus::NoComputeDevice => {}
            VulkanStatus::Ready(devs) => {
                assert!(!devs.is_empty());
                for dev in devs {
                    let _ = dev.vendor();
                    assert!(!dev.device_name.is_empty());
                }
            }
        }
    }
}
