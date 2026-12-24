#include <vulkan/vulkan.h>
#include <arm_neon.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr size_t MiB = 1024 * 1024;
constexpr size_t gpu_bytes = 128 * MiB;
constexpr size_t cpu_bytes = 256 * MiB;
constexpr uint32_t groups = 1024;
constexpr uint32_t local_size = 64;
constexpr size_t vector_bytes = 16;
constexpr size_t output_bytes = groups * local_size * vector_bytes;
constexpr uint32_t rounds = gpu_bytes / output_bytes;
constexpr uint64_t fence_timeout_ns = 3'000'000'000;

[[noreturn]] void fail(const char *message, int result = 0) {
    std::fprintf(stderr, "%s (%d)\n", message, result);
    std::fflush(stderr);
    // On a fence timeout the driver still owns potentially in-flight resources.
    std::_Exit(EXIT_FAILURE);
}

void check(VkResult result, const char *operation) {
    if (result != VK_SUCCESS) fail(operation, result);
}

uint32_t sample(uint32_t index) {
    uint32_t x = index + 1;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    uint32_t *mapped = nullptr;
};

class Gpu {
public:
    Gpu(const char *shader_path, bool bandwidth) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "ML2 independent Vulkan probe";
        app.apiVersion = VK_API_VERSION_1_0;
        VkInstanceCreateInfo create{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        create.pApplicationInfo = &app;
        check(vkCreateInstance(&create, nullptr, &instance), "vkCreateInstance");

        uint32_t count = 0;
        check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "enumerate GPUs");
        if (!count) fail("no Vulkan device");
        std::vector<VkPhysicalDevice> devices(count);
        check(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "enumerate GPUs");
        for (VkPhysicalDevice candidate : devices) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(candidate, &p);
            if (p.vendorID != 0x5143) continue;
            uint32_t families = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, nullptr);
            std::vector<VkQueueFamilyProperties> props(families);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &families, props.data());
            for (uint32_t i = 0; i < families; ++i) {
                if (!(props[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) continue;
                if (!physical || !(props[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                    physical = candidate;
                    properties = p;
                    family = i;
                }
            }
            if (physical) break;
        }
        if (!physical) fail("no Qualcomm Vulkan compute queue");
        const size_t input_size = bandwidth ? gpu_bytes : 4 * local_size * vector_bytes;
        if (properties.limits.maxStorageBufferRange < input_size ||
            properties.limits.maxComputeWorkGroupCount[0] < groups ||
            properties.limits.maxComputeWorkGroupInvocations < local_size ||
            properties.limits.maxComputeWorkGroupSize[0] < local_size) {
            fail("GPU cannot dispatch the probe shape");
        }
        std::printf("gpu=%s queue_family=%u input_mib=%zu\n", properties.deviceName, family, input_size / MiB);
        std::fflush(stdout);

        float priority = 1;
        VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue_info.queueFamilyIndex = family;
        queue_info.queueCount = 1;
        queue_info.pQueuePriorities = &priority;
        VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        device_info.queueCreateInfoCount = 1;
        device_info.pQueueCreateInfos = &queue_info;
        check(vkCreateDevice(physical, &device_info, nullptr, &device), "vkCreateDevice");
        vkGetDeviceQueue(device, family, 0, &queue);
        input = allocate(input_size);
        output = allocate(bandwidth ? output_bytes : local_size * vector_bytes);
        for (size_t i = 0; i < input_size / sizeof(uint32_t); ++i) input.mapped[i] = sample(i);
        auto input_map = range(input);
        check(vkFlushMappedMemoryRanges(device, 1, &input_map), "flush input");

        create_pipeline(shader_path);
        VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool_info.queueFamilyIndex = family;
        check(vkCreateCommandPool(device, &pool_info, nullptr, &pool), "create command pool");
        VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        alloc.commandPool = pool;
        alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        alloc.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device, &alloc, &command), "allocate command buffer");
        VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(device, &fence_info, nullptr, &fence), "create fence");

        active_groups = bandwidth ? groups : 1;
        active_rounds = bandwidth ? rounds : 4;
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        check(vkBeginCommandBuffer(command, &begin), "begin command buffer");
        vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(command, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(active_rounds), &active_rounds);
        vkCmdDispatch(command, active_groups, 1, 1);
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &barrier, 0, nullptr, 0, nullptr);
        check(vkEndCommandBuffer(command), "end command buffer");
    }

    ~Gpu() {
        vkDestroyFence(device, fence, nullptr);
        vkDestroyCommandPool(device, pool, nullptr);
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
        vkDestroyDescriptorSetLayout(device, set_layout, nullptr);
        release(output);
        release(input);
        vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
    }

    void run(bool poll = false) {
        check(vkResetFences(device, 1, &fence), "reset fence");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        check(vkQueueSubmit(queue, 1, &submit, fence), "submit compute");
        if (!poll) {
            check(vkWaitForFences(device, 1, &fence, VK_TRUE, fence_timeout_ns), "wait for compute");
            return;
        }
        const auto deadline = Clock::now() + std::chrono::nanoseconds(fence_timeout_ns);
        VkResult status;
        do {
            status = vkGetFenceStatus(device, fence);
        } while (status == VK_NOT_READY && Clock::now() < deadline);
        check(status, "poll for compute");
    }

    void make_visible() {
        auto output_map = range(output);
        check(vkInvalidateMappedMemoryRanges(device, 1, &output_map), "invalidate output");
    }

    void verify() {
        make_visible();
        const uint32_t words = active_groups * local_size * 4;
        for (uint32_t i = 0; i < words; ++i) {
            uint32_t expected = 0;
            for (uint32_t r = 0; r < active_rounds; ++r) expected ^= sample(i + r * words);
            if (output.mapped[i] != expected) fail("GPU checksum mismatch", i);
        }
        std::puts("gpu_checksum=verified");
    }

private:
    VkMappedMemoryRange range(const Buffer &buffer) const {
        VkMappedMemoryRange map{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        map.memory = buffer.memory;
        map.size = VK_WHOLE_SIZE;
        return map;
    }

    Buffer allocate(size_t bytes) {
        Buffer result;
        VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        info.size = bytes;
        info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        check(vkCreateBuffer(device, &info, nullptr, &result.buffer), "create storage buffer");
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device, result.buffer, &requirements);
        VkPhysicalDeviceMemoryProperties types{};
        vkGetPhysicalDeviceMemoryProperties(physical, &types);
        int best = -1;
        unsigned best_score = 0;
        for (uint32_t i = 0; i < types.memoryTypeCount; ++i) {
            const auto flags = types.memoryTypes[i].propertyFlags;
            if (!(requirements.memoryTypeBits & (1u << i)) ||
                !(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
            const unsigned score = 2 * !!(flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) +
                                   !!(flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            if (best == -1 || score > best_score) {
                best = i;
                best_score = score;
            }
        }
        if (best == -1) fail("no host-visible storage memory");
        std::printf("buffer_bytes=%zu memory_flags=%#x\n", bytes, types.memoryTypes[best].propertyFlags);
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = best;
        check(vkAllocateMemory(device, &allocation, nullptr, &result.memory), "allocate storage memory");
        check(vkBindBufferMemory(device, result.buffer, result.memory, 0), "bind storage memory");
        void *address = nullptr;
        check(vkMapMemory(device, result.memory, 0, VK_WHOLE_SIZE, 0, &address), "map storage memory");
        result.mapped = static_cast<uint32_t *>(address);
        return result;
    }

    void release(const Buffer &buffer) {
        vkUnmapMemory(device, buffer.memory);
        vkDestroyBuffer(device, buffer.buffer, nullptr);
        vkFreeMemory(device, buffer.memory, nullptr);
    }

    void create_pipeline(const char *shader_path) {
        std::ifstream source(shader_path, std::ios::binary | std::ios::ate);
        const auto size = source.tellg();
        if (size <= 0 || size > static_cast<std::streamoff>(MiB) || size % 4) fail("invalid SPIR-V file");
        std::vector<uint32_t> code(size / 4);
        source.seekg(0);
        if (!source.read(reinterpret_cast<char *>(code.data()), size)) fail("read SPIR-V file");
        VkShaderModuleCreateInfo shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        shader_info.codeSize = size;
        shader_info.pCode = code.data();
        VkShaderModule shader{};
        check(vkCreateShaderModule(device, &shader_info, nullptr, &shader), "create shader module");

        const std::array<VkDescriptorSetLayoutBinding, 2> bindings{{
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }};
        VkDescriptorSetLayoutCreateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        set_info.bindingCount = bindings.size();
        set_info.pBindings = bindings.data();
        check(vkCreateDescriptorSetLayout(device, &set_info, nullptr, &set_layout), "create set layout");
        VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(uint32_t)};
        VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout_info.setLayoutCount = 1;
        layout_info.pSetLayouts = &set_layout;
        layout_info.pushConstantRangeCount = 1;
        layout_info.pPushConstantRanges = &push;
        check(vkCreatePipelineLayout(device, &layout_info, nullptr, &layout), "create pipeline layout");
        VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline_info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        pipeline_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline_info.stage.module = shader;
        pipeline_info.stage.pName = "main";
        pipeline_info.layout = layout;
        check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline),
              "create compute pipeline");
        vkDestroyShaderModule(device, shader, nullptr);

        VkDescriptorPoolSize descriptors{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
        VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_info.maxSets = 1;
        pool_info.poolSizeCount = 1;
        pool_info.pPoolSizes = &descriptors;
        check(vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptor_pool), "create descriptor pool");
        VkDescriptorSetAllocateInfo allocate{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        allocate.descriptorPool = descriptor_pool;
        allocate.descriptorSetCount = 1;
        allocate.pSetLayouts = &set_layout;
        check(vkAllocateDescriptorSets(device, &allocate, &set), "allocate descriptor set");
        const std::array<VkDescriptorBufferInfo, 2> buffers{{
            {input.buffer, 0, VK_WHOLE_SIZE},
            {output.buffer, 0, VK_WHOLE_SIZE},
        }};
        std::array<VkWriteDescriptorSet, 2> writes{};
        for (uint32_t i = 0; i < writes.size(); ++i) {
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &buffers[i];
        }
        vkUpdateDescriptorSets(device, writes.size(), writes.data(), 0, nullptr);
    }

    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkPhysicalDeviceProperties properties{};
    uint32_t family{};
    VkDevice device{};
    VkQueue queue{};
    Buffer input, output;
    VkDescriptorSetLayout set_layout{};
    VkDescriptorPool descriptor_pool{};
    VkDescriptorSet set{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    VkCommandPool pool{};
    VkCommandBuffer command{};
    VkFence fence{};
    uint32_t active_groups{}, active_rounds{};
};

struct Sample {
    double cpu_gbs;
    double gpu_gbs;
    uint64_t checksum;
};

std::vector<int> selected_cpus() {
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask)) fail("read CPU affinity");
    std::vector<int> selected;
    for (int i = 0; i < CPU_SETSIZE; ++i) {
        if (CPU_ISSET(i, &mask)) selected.push_back(i);
    }
    if (selected.empty() || selected.size() > 8) fail("use taskset to select one to eight CPU cores");
    return selected;
}

Sample measure(Gpu *gpu, bool with_cpu, const std::vector<uint8_t> &buffer,
               const std::vector<int> &cpus) {
    constexpr size_t chunk = 256 * 1024;
    std::atomic<bool> start{false}, stop{false};
    std::atomic<unsigned> ready{0};
    std::vector<uint64_t> bytes(cpus.size()), sums(cpus.size());
    std::vector<std::thread> workers;
    if (with_cpu) {
        const size_t chunks_per_worker = buffer.size() / chunk / cpus.size();
        for (size_t i = 0; i < cpus.size(); ++i) {
            workers.emplace_back([&, i, chunks_per_worker] {
                cpu_set_t mask;
                CPU_ZERO(&mask);
                CPU_SET(cpus[i], &mask);
                if (sched_setaffinity(0, sizeof(mask), &mask)) fail("pin CPU worker");
                ready.fetch_add(1, std::memory_order_release);
                while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
                uint8x16_t a{}, b{}, c{}, d{};
                size_t position = 0;
                while (!stop.load(std::memory_order_acquire)) {
                    const uint8_t *p = buffer.data() + (i * chunks_per_worker + position) * chunk;
                    // Each pass must reload the buffer, including on wraparound.
                    asm volatile("" ::: "memory");
                    for (size_t n = 0; n < chunk; n += 64) {
                        a = veorq_u8(a, vld1q_u8(p + n));
                        b = veorq_u8(b, vld1q_u8(p + n + 16));
                        c = veorq_u8(c, vld1q_u8(p + n + 32));
                        d = veorq_u8(d, vld1q_u8(p + n + 48));
                    }
                    bytes[i] += chunk;
                    if (++position == chunks_per_worker) position = 0;
                }
                auto sum = vreinterpretq_u64_u8(veorq_u8(veorq_u8(a, b), veorq_u8(c, d)));
                sums[i] = vgetq_lane_u64(sum, 0) ^ vgetq_lane_u64(sum, 1);
            });
        }
        while (ready.load(std::memory_order_acquire) != workers.size()) std::this_thread::yield();
    }

    uint64_t gpu_read = 0;
    const auto begin = Clock::now();
    start.store(true, std::memory_order_release);
    constexpr auto window = std::chrono::milliseconds(500);
    if (gpu) {
        do {
            gpu->run();
            gpu_read += gpu_bytes;
        } while (Clock::now() - begin < window);
    } else {
        std::this_thread::sleep_until(begin + window);
    }
    stop.store(true, std::memory_order_release);
    for (auto &worker : workers) worker.join();
    const double seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    uint64_t cpu_read = 0, sum = 0;
    for (size_t i = 0; i < cpus.size(); ++i) {
        cpu_read += bytes[i];
        sum ^= sums[i];
    }
    return {cpu_read / seconds / 1e9, gpu_read / seconds / 1e9, sum};
}

int main(int argc, char **argv) {
    if (argc != 3 || (std::strcmp(argv[1], "bandwidth") && std::strcmp(argv[1], "sync"))) {
        std::fprintf(stderr, "usage: taskset MASK %s bandwidth|sync read.spv\n", argv[0]);
        return EXIT_FAILURE;
    }
    const bool bandwidth = !std::strcmp(argv[1], "bandwidth");
    Gpu gpu(argv[2], bandwidth);
    gpu.run();
    gpu.verify();
    if (!bandwidth) {
        for (bool poll : {false, true}) {
            for (int i = 0; i < 20; ++i) gpu.run(poll);
            std::array<double, 500> fence_us{}, ready_us{};
            for (size_t i = 0; i < fence_us.size(); ++i) {
                const auto begin = Clock::now();
                gpu.run(poll);
                const auto completed = Clock::now();
                gpu.make_visible();
                fence_us[i] = std::chrono::duration<double, std::micro>(completed - begin).count();
                ready_us[i] = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
            }
            gpu.verify();
            std::sort(fence_us.begin(), fence_us.end());
            std::sort(ready_us.begin(), ready_us.end());
            std::printf("wait=%s sync_samples=%zu fence_median_us=%.2f fence_p95_us=%.2f "
                        "host_ready_median_us=%.2f host_ready_p95_us=%.2f host_ready_min_us=%.2f\n",
                        poll ? "poll" : "block", fence_us.size(),
                        (fence_us[249] + fence_us[250]) / 2., fence_us[474],
                        (ready_us[249] + ready_us[250]) / 2., ready_us[474], ready_us.front());
            std::fflush(stdout);
        }
        return EXIT_SUCCESS;
    }

    const auto cpus = selected_cpus();
    std::printf("cpu_threads=%zu cpu_mib=%zu\n", cpus.size(), cpu_bytes / MiB);
    std::vector<uint8_t> cpu_buffer(cpu_bytes);
    for (size_t i = 0; i < cpu_buffer.size(); i += 4) {
        uint32_t value = sample(i / 4);
        std::memcpy(cpu_buffer.data() + i, &value, sizeof(value));
    }
    for (unsigned trial = 1; trial <= 3; ++trial) {
        for (unsigned mode = 0; mode < 3; ++mode) {
            const bool cpu = mode != 1;
            const bool use_gpu = mode != 0;
            const auto result = measure(use_gpu ? &gpu : nullptr, cpu, cpu_buffer, cpus);
            std::printf("trial=%u mode=%s cpu_gbs=%.2f gpu_gbs=%.2f total_gbs=%.2f cpu_checksum=%llx\n",
                        trial, mode == 0 ? "cpu" : mode == 1 ? "gpu" : "concurrent",
                        result.cpu_gbs, result.gpu_gbs, result.cpu_gbs + result.gpu_gbs,
                        static_cast<unsigned long long>(result.checksum));
            std::fflush(stdout);
        }
    }
    gpu.verify();
}
