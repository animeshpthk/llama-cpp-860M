// Rootless Vulkan performance-query counter reader (RADV / raw Vulkan, gfx1152).
//
// What: enumerates the VK_KHR_performance_query counters RADV actually exposes,
// then runs one compute dispatch over two large storage buffers (read input,
// write output) inside a VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR query pool and
// prints the raw counter results (VRAM read/write size, L2/L1 hit ratios, GPU
// active cycles, waves, VMEM/VALU instructions).
//
// Why: on this host amdgpu debugfs is closed/lockdown and the AMD uncore PMUs
// (amd_df/amd_umc) are platform-wide (CPU+GPU+background). This path is
// rootless, GPU-only and per command-buffer (not per kernel without one query
// per dispatch), and is available for the Vulkan arm of the benchmark.
//
// When: validating GPU-only memory counters, a dispatch/pipeline's VRAM
// traffic, or checking whether a RADV build exposes useful counters at all.
// It is a diagnostic microbenchmark, not an e2e benchmark or a gate.
//
// Build (headers from Homebrew vulkan-headers on this host; binary is built in
// /tmp and not committed):
//   g++ -O2 -std=c++17 -I/home/linuxbrew/.linuxbrew/Cellar/vulkan-headers/1.4.370.0/include \
//     bench/tools/vk_perf_query.cpp -L/home/linuxbrew/.linuxbrew/lib \
//     -Wl,-rpath,/home/linuxbrew/.linuxbrew/lib -lvulkan -o /tmp/opencode/vk_perf_query
//
// Shader: compile bench/tools/vk_stream.comp with glslc to SPIR-V, e.g.
//   glslc -O -o /tmp/opencode/vk_stream.spv bench/tools/vk_stream.comp
//
// Usage:
//   vk_perf_query --spirv /tmp/opencode/vk_stream.spv --size-mb 128 --iters 20
//   vk_perf_query --list-counters
//
// Output: one JSON line with device, queue family, passes, counter names and
// raw uint64 results; closes all Vulkan resources.

#include <vulkan/vulkan.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <unistd.h>
#include <iostream>
#include <string>
#include <vector>

#define VK_CHECK(x)                                                                        \
    do {                                                                                   \
        VkResult _r = (x);                                                                 \
        if (_r != VK_SUCCESS) {                                                            \
            std::fprintf(stderr, "Vulkan error %d at %s:%d: %s\n", (int) _r, __FILE__,    \
                         __LINE__, #x);                                                    \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

struct Args {
    std::string spirv;
    int size_mb = 128;
    int iters = 20;
    int local_size = 256;
    bool list_counters = false;
    std::string counters;
};

static uint32_t mem_type_index(const VkPhysicalDeviceMemoryProperties & mp, uint32_t bits,
                               VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if (!(bits & (1u << i))) continue;
        if ((mp.memoryTypes[i].propertyFlags & want) != want) continue;
        if (avoid && (mp.memoryTypes[i].propertyFlags & avoid)) continue;
        return i;
    }
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    }
    return UINT32_MAX;
}

static std::vector<char> read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        std::exit(1);
    }
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto need = [&](const char * opt) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", opt);
                std::exit(2);
            }
            return argv[++i];
        };
        if (s == "--spirv") a.spirv = need("--spirv");
        else if (s == "--size-mb") a.size_mb = std::atoi(need("--size-mb"));
        else if (s == "--iters") a.iters = std::atoi(need("--iters"));
        else if (s == "--local-size") a.local_size = std::atoi(need("--local-size"));
        else if (s == "--list-counters") a.list_counters = true;
        else if (s == "--counters") a.counters = need("--counters");
        else if (s == "-h" || s == "--help") {
            std::printf("usage: %s --spirv FILE [--size-mb N] [--iters N] [--list-counters]\n",
                        argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument %s\n", s.c_str());
            return 2;
        }
    }

    VkApplicationInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    ai.pApplicationName = "vk_perf_query";
    ai.applicationVersion = 1;
    ai.pEngineName = "none";
    ai.engineVersion = 1;
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &ai;
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));
    auto pfn_counters =
        (PFN_vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR)
            vkGetInstanceProcAddr(inst, "vkEnumeratePhysicalDeviceQueueFamilyPerformanceQueryCountersKHR");
    auto pfn_passes =
        (PFN_vkGetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR)
            vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceQueueFamilyPerformanceQueryPassesKHR");
    if (!pfn_counters || !pfn_passes) {
        std::fprintf(stderr, "performance_query entry points unavailable\n");
        return 1;
    }

    uint32_t ndev = 0;
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &ndev, nullptr));
    std::vector<VkPhysicalDevice> devs(ndev);
    VK_CHECK(vkEnumeratePhysicalDevices(inst, &ndev, devs.data()));
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memprops{};
    for (auto d : devs) {
        vkGetPhysicalDeviceProperties(d, &props);
        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(d, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> exts(ext_count);
        vkEnumerateDeviceExtensionProperties(d, nullptr, &ext_count, exts.data());
        bool has_pq = false;
        for (auto & e : exts) if (std::strcmp(e.extensionName, VK_KHR_PERFORMANCE_QUERY_EXTENSION_NAME) == 0) has_pq = true;
        if (!has_pq) continue;
        uint32_t qn = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(d, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qs(qn);
        vkGetPhysicalDeviceQueueFamilyProperties(d, &qn, qs.data());
        uint32_t found = UINT32_MAX;
        for (uint32_t i = 0; i < qn; ++i) {
            if ((qs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qs[i].queueCount > 0) {
                uint32_t nc = 0;
                VkResult r = pfn_counters(d, i, &nc, nullptr, nullptr);
                if (r == VK_SUCCESS && nc > 0) { found = i; break; }
            }
        }
        if (found != UINT32_MAX) {
            phys = d;
            qfam = found;
            vkGetPhysicalDeviceMemoryProperties(d, &memprops);
            break;
        }
    }
    if (phys == VK_NULL_HANDLE) {
        std::fprintf(stderr, "no Vulkan device with VK_KHR_performance_query counters\n");
        return 1;
    }
    std::printf("{\"device\":\"%s\",\"api\":\"%u.%u.%u\",\"queue_family\":%u",
                props.deviceName, VK_VERSION_MAJOR(props.apiVersion),
                VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion), qfam);

    uint32_t ncnt = 0;
    VK_CHECK(pfn_counters(
        phys, qfam, &ncnt, nullptr, nullptr));
    std::vector<VkPerformanceCounterKHR> ctrs(ncnt);
    std::vector<VkPerformanceCounterDescriptionKHR> desc(ncnt);
    for (auto & c : ctrs) { c.sType = VK_STRUCTURE_TYPE_PERFORMANCE_COUNTER_KHR; c.pNext = nullptr; }
    for (auto & d : desc) { d.sType = VK_STRUCTURE_TYPE_PERFORMANCE_COUNTER_DESCRIPTION_KHR; d.pNext = nullptr; }
    VK_CHECK(pfn_counters(
        phys, qfam, &ncnt, ctrs.data(), desc.data()));
    std::printf(",\"counter_count\":%u,\"counters\":[", ncnt);
    for (uint32_t i = 0; i < ncnt; ++i) {
        if (i) std::printf(",");
        std::printf("{\"name\":\"%s\",\"category\":\"%s\",\"unit\":%d,\"scope\":%d,\"storage\":%d}",
                    desc[i].name, desc[i].category, (int) ctrs[i].unit, (int) ctrs[i].scope,
                    (int) ctrs[i].storage);
    }
    std::printf("]");
    if (a.list_counters) {
        std::printf("}\n");
        vkDestroyInstance(inst, nullptr);
        return 0;
    }

    // Select a compact useful set: VRAM read/write bytes, cache hit ratios,
    // GPU active cycles and shader instructions.
    std::vector<uint32_t> sel;
    std::vector<std::string> sel_names;
    std::vector<std::string> wanted;
    if (!a.counters.empty()) {
        size_t pos = 0;
        while (pos <= a.counters.size()) {
            size_t comma = a.counters.find(',', pos);
            std::string w = a.counters.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            while (!w.empty() && w.front() == ' ') w.erase(w.begin());
            while (!w.empty() && w.back() == ' ') w.pop_back();
            if (!w.empty()) wanted.push_back(w);
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    } else {
        wanted = {"VRAM read size", "VRAM write size", "L2 cache hit ratio", "L1 cache hit ratio",
                  "GPU active cycles", "Waves", "VALU Instructions", "VMEM Load Instructions",
                  "VMEM Store Instructions"};
    }
    for (const auto & w : wanted) {
        for (uint32_t i = 0; i < ncnt; ++i) {
            if (std::strcmp(desc[i].name, w.c_str()) == 0) {
                sel.push_back(i);
                sel_names.push_back(w);
                break;
            }
        }
    }
    if (sel.empty()) {
        std::fprintf(stderr, "no wanted counters found\n");
        return 1;
    }

    // Device with performance query feature.
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char * dev_exts[] = {VK_KHR_PERFORMANCE_QUERY_EXTENSION_NAME};
    VkPhysicalDevicePerformanceQueryFeaturesKHR pqf{};
    pqf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PERFORMANCE_QUERY_FEATURES_KHR;
    pqf.performanceCounterQueryPools = VK_TRUE;
    pqf.performanceCounterMultipleQueryPools = VK_FALSE;
    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &pqf;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = dev_exts;
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, qfam, 0, &queue);

    // Query pool with performance counters chained in pNext.
    VkQueryPoolPerformanceCreateInfoKHR qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_PERFORMANCE_CREATE_INFO_KHR;
    qpci.queueFamilyIndex = qfam;
    qpci.counterIndexCount = (uint32_t) sel.size();
    qpci.pCounterIndices = sel.data();
    uint32_t passes = 0;
    pfn_passes(phys, &qpci, &passes);
    VkQueryPoolCreateInfo qp_info{};
    qp_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qp_info.pNext = &qpci;
    qp_info.queryType = VK_QUERY_TYPE_PERFORMANCE_QUERY_KHR;
    qp_info.queryCount = 1;
    VkQueryPool qpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateQueryPool(dev, &qp_info, nullptr, &qpool));

    // Buffers: input + output, host-visible for simple setup (UMA APU).
    const VkDeviceSize bytes = (VkDeviceSize) a.size_mb * 1024ULL * 1024ULL;
    auto alloc_buf = [&](VkBuffer & buf, VkDeviceMemory & mem, bool fill_input) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &buf));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, buf, &req);
        uint32_t mt = mem_type_index(
            memprops, req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
        if (mt == UINT32_MAX) {
            std::fprintf(stderr, "no host-visible memory type for buffer\n");
            std::exit(1);
        }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mt;
        VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &mem));
        VK_CHECK(vkBindBufferMemory(dev, buf, mem, 0));
        void * ptr = nullptr;
        VK_CHECK(vkMapMemory(dev, mem, 0, bytes, 0, &ptr));
        if (fill_input) {
            uint32_t * w = (uint32_t *) ptr;
            const size_t n = (size_t) (bytes / 4);
            for (size_t i = 0; i < n; ++i) w[i] = (uint32_t) (i * 2654435761u + 1013904223u);
        } else {
            std::memset(ptr, 0, (size_t) bytes);
        }
        vkUnmapMemory(dev, mem);
    };
    VkBuffer in_buf = VK_NULL_HANDLE, out_buf = VK_NULL_HANDLE;
    VkDeviceMemory in_mem = VK_NULL_HANDLE, out_mem = VK_NULL_HANDLE;
    alloc_buf(in_buf, in_mem, true);
    alloc_buf(out_buf, out_mem, false);

    // Descriptor layout + set.
    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 2;
    dslci.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl));
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    VkPipelineLayout playout = VK_NULL_HANDLE;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &playout));
    VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool));
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet dset = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &dset));
    VkDescriptorBufferInfo in_dbi{in_buf, 0, bytes};
    VkDescriptorBufferInfo out_dbi{out_buf, 0, bytes};
    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = dset;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[0].pBufferInfo = &in_dbi;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = dset;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &out_dbi;
    vkUpdateDescriptorSets(dev, 2, writes, 0, nullptr);

    // Shader module + compute pipeline.
    std::vector<char> spv = read_file(a.spirv);
    if (spv.empty() || (spv.size() % 4) != 0) {
        std::fprintf(stderr, "invalid SPIR-V file %s\n", a.spirv.c_str());
        return 1;
    }
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size();
    smci.pCode = reinterpret_cast<const uint32_t *>(spv.data());
    VkShaderModule smod = VK_NULL_HANDLE;
    VK_CHECK(vkCreateShaderModule(dev, &smci, nullptr, &smod));
    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = smod;
    cpci.stage.pName = "main";
    cpci.layout = playout;
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe));

    // Command pool + buffer.
    VkCommandPoolCreateInfo cgpci{};
    cgpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cgpci.queueFamilyIndex = qfam;
    cgpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VK_CHECK(vkCreateCommandPool(dev, &cgpci, nullptr, &cpool));
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    const uint32_t words_n = (uint32_t) (bytes / 4);
    const uint32_t groups = (words_n + (uint32_t) a.local_size - 1) / (uint32_t) a.local_size;
    VkCommandBufferBeginInfo cbbi{};
    cbbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbbi.flags = 0;
    VK_CHECK(vkBeginCommandBuffer(cb, &cbbi));
    vkCmdResetQueryPool(cb, qpool, 0, 1);
    vkCmdBeginQuery(cb, qpool, 0, 0);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, playout, 0, 1, &dset, 0,
                            nullptr);
    for (int it = 0; it < a.iters; ++it) vkCmdDispatch(cb, groups, 1, 1);
    vkCmdEndQuery(cb, qpool, 0);
    VK_CHECK(vkEndCommandBuffer(cb));

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence = VK_NULL_HANDLE;
    VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));
    const uint32_t npasses = std::max(1u, passes);
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t p = 0; p < npasses; ++p) {
        VkPerformanceQuerySubmitInfoKHR pqi{};
        pqi.sType = VK_STRUCTURE_TYPE_PERFORMANCE_QUERY_SUBMIT_INFO_KHR;
        pqi.counterPassIndex = p;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.pNext = &pqi;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VK_CHECK(vkResetFences(dev, 1, &fence));
        VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
        VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
    }
    VK_CHECK(vkQueueWaitIdle(queue));
    const auto t1 = std::chrono::steady_clock::now();
    const double host_s = std::chrono::duration<double>(t1 - t0).count();
    const double per_pass_s = host_s / (double) npasses;

    std::vector<uint64_t> vals(sel.size(), 0);
    const size_t result_stride = sel.size() * sizeof(uint64_t);
    VkResult gr = vkGetQueryPoolResults(
        dev, qpool, 0, 1, result_stride, vals.data(), result_stride,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    std::printf(",\"passes\":%u,\"size_bytes\":%llu,\"iters\":%d,\"expected_read_bytes\":%llu,"
                "\"expected_write_bytes\":%llu,\"host_seconds\":%.6f,\"host_per_pass_seconds\":"
                "%.6f,\"query_result\":%d,\"selected\":[",
                npasses, (unsigned long long) bytes, a.iters,
                (unsigned long long) (bytes * (uint64_t) a.iters),
                (unsigned long long) (bytes * (uint64_t) a.iters), host_s, per_pass_s,
                (int) gr);
    for (size_t i = 0; i < sel.size(); ++i) {
        if (i) std::printf(",");
        uint64_t raw = gr == VK_SUCCESS ? vals[i] : 0;
        double as_f64 = 0.0;
        std::memcpy(&as_f64, &raw, sizeof(double));
        std::printf("{\"name\":\"%s\",\"storage\":%d,\"value\":%.6f,\"raw_bits\":%llu}",
                    sel_names[i].c_str(), (int) ctrs[sel[i]].storage, as_f64,
                    (unsigned long long) raw);
    }
    std::printf("]}\n");
    std::fflush(stdout);

    vkDestroyFence(dev, fence, nullptr);
    vkDestroyCommandPool(dev, cpool, nullptr);
    vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyShaderModule(dev, smod, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyPipelineLayout(dev, playout, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyBuffer(dev, in_buf, nullptr);
    vkDestroyBuffer(dev, out_buf, nullptr);
    vkFreeMemory(dev, in_mem, nullptr);
    vkFreeMemory(dev, out_mem, nullptr);
    vkDestroyQueryPool(dev, qpool, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return gr == VK_SUCCESS ? 0 : 1;
}
