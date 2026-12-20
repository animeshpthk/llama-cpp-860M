// Peak-op microbenchmark for ggml + Vulkan on gfx1152.
//
// Measures achieved f32/f16 GEMM, q8_0/q5_K/q6_K MMQ and DRAM add/read/write
// throughput. Pure read uses ggml_sum_rows over [4096,16384] f32; pure write
// uses ggml_fill_inplace. No model, no llama.cpp graph; one op per context,
// warmups + reps, median.
//
// Build: ./build_peak_ops.sh
// Run:   ./peak_ops > ../results/logs/peak-ops-$(date +%F).jsonl

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#ifdef PEAK_HIP
#include "ggml-cuda.h"
#else
#include "ggml-vulkan.h"
#endif

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

static std::string drm_attr_path(const char * name) {
    for (int i = 0; i < 8; ++i) {
        std::string p = "/sys/class/drm/card" + std::to_string(i) + "/device/" + name;
        if (access(p.c_str(), R_OK) == 0) {
            return p;
        }
    }
    return std::string("/sys/class/drm/card0/device/") + name;
}

static std::string read_clock(const char * attr) {
    std::ifstream f(drm_attr_path(attr));
    std::string line, out = "?";
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '*') {
            out = line.substr(0, line.size() - 1);
            while (!out.empty() && (out.back() == ' ' || out.back() == '\t')) out.pop_back();
        }
    }
    return out;
}

static std::string json_escape(const std::string & s) {
    std::string o;
    for (char c : s) o += (c == '"' || c == '\\') ? '_' : c;
    return o;
}

static void fill_f32(std::vector<float> & v, int64_t n, float scale, float off) {
    for (int64_t i = 0; i < n; ++i) {
        v[i] = scale * (float)((i * 1103515245 + 12345) % 1024) / 1024.0f + off;
    }
}

struct matmul_case {
    const char * name;
    ggml_type    type_a;
    ggml_type    type_b;
    int64_t      m;
    int64_t      n;
    int64_t      k;
};

static void burn_gpu(ggml_backend_t backend, int burn_ms) {
    ggml_init_params ip = { 16u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const int64_t m = 2048, n = 2048, k = 2048;
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    ggml_tensor * d = ggml_mul_mat(ctx, a, b);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return; }
    std::vector<float> ha((size_t)k * m), hb((size_t)k * n);
    fill_f32(ha, (int64_t)ha.size(), 0.5f, -0.25f);
    fill_f32(hb, (int64_t)hb.size(), 0.5f, -0.25f);
    ggml_backend_tensor_set(a, ha.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, hb.data(), 0, ggml_nbytes(b));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, d);
    const int64_t t0 = ggml_time_us();
    int it = 0;
    while (ggml_time_us() - t0 < (int64_t)burn_ms * 1000) {
        ggml_backend_graph_compute(backend, gf);
        if ((++it % 32) == 0) ggml_backend_synchronize(backend);
    }
    ggml_backend_synchronize(backend);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static bool run_matmul(ggml_backend_t backend, const matmul_case & c, int reps) {
    ggml_init_params ip = { 16u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) { std::fprintf(stderr, "ggml_init failed\n"); return false; }

    ggml_tensor * a = ggml_new_tensor_2d(ctx, c.type_a, c.k, c.m);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, c.type_b, c.k, c.n);
    ggml_tensor * d = ggml_mul_mat(ctx, a, b);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { std::fprintf(stderr, "%s: alloc failed\n", c.name); ggml_free(ctx); return false; }

    std::vector<float> ha((size_t)c.k * c.m);
    std::vector<float> hb((size_t)c.k * c.n);
    fill_f32(ha, (int64_t)ha.size(), 0.5f, -0.25f);
    fill_f32(hb, (int64_t)hb.size(), 0.5f, -0.25f);

    if (c.type_a == GGML_TYPE_F32) {
        ggml_backend_tensor_set(a, ha.data(), 0, ggml_nbytes(a));
    } else if (c.type_a == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h16(ha.size());
        ggml_fp32_to_fp16_row(ha.data(), h16.data(), (int64_t)ha.size());
        ggml_backend_tensor_set(a, h16.data(), 0, ggml_nbytes(a));
    } else {
        std::vector<uint8_t> q(ggml_nbytes(a));
        size_t wrote = ggml_quantize_chunk(c.type_a, ha.data(), q.data(), 0, c.m, c.k, nullptr);
        if (wrote != q.size()) { std::fprintf(stderr, "%s: quantize %zu != %zu\n", c.name, wrote, q.size()); }
        ggml_backend_tensor_set(a, q.data(), 0, q.size());
    }

    if (c.type_b == GGML_TYPE_F32) {
        ggml_backend_tensor_set(b, hb.data(), 0, ggml_nbytes(b));
    } else if (c.type_b == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> h16(hb.size());
        ggml_fp32_to_fp16_row(hb.data(), h16.data(), (int64_t)hb.size());
        ggml_backend_tensor_set(b, h16.data(), 0, ggml_nbytes(b));
    } else {
        std::vector<uint8_t> q(ggml_nbytes(b));
        ggml_quantize_chunk(c.type_b, hb.data(), q.data(), 0, c.n, c.k, nullptr);
        ggml_backend_tensor_set(b, q.data(), 0, q.size());
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, d);

    if (!ggml_backend_supports_op(backend, d)) {
        std::printf("{\"case\":\"%s\",\"skipped\":\"unsupported\"}\n", c.name);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return true;
    }

    for (int i = 0; i < 3; ++i) {
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            std::printf("{\"case\":\"%s\",\"skipped\":\"compute_failed\"}\n", c.name);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return false;
        }
        ggml_backend_synchronize(backend);
    }

    std::vector<double> t;
    t.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        const int64_t t0 = ggml_time_us();
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        const int64_t t1 = ggml_time_us();
        t.push_back((double)(t1 - t0));
    }
    std::sort(t.begin(), t.end());
    const double med = t[t.size() / 2];
    const double tflops = (2.0 * (double)c.m * (double)c.n * (double)c.k) / (med * 1e-6) / 1e12;

    std::printf(
        "{\"case\":\"%s\",\"type_a\":\"%s\",\"type_b\":\"%s\",\"m\":%" PRId64 ",\"n\":%" PRId64
        ",\"k\":%" PRId64 ",\"reps\":%d,\"median_us\":%.1f,\"tflops\":%.4f,\"sclk\":\"%s\",\"mclk\":\"%s\"}\n",
        c.name, ggml_type_name(c.type_a), ggml_type_name(c.type_b), c.m, c.n, c.k, reps, med, tflops,
        json_escape(read_clock("pp_dpm_sclk")).c_str(),
        json_escape(read_clock("pp_dpm_mclk")).c_str());

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

static bool run_dram_add(ggml_backend_t backend, int64_t n, int reps) {
    ggml_init_params ip = { 16u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * d = ggml_add(ctx, a, b);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return false; }

    std::vector<float> h((size_t)n);
    fill_f32(h, n, 0.5f, -0.25f);
    ggml_backend_tensor_set(a, h.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, h.data(), 0, ggml_nbytes(b));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, d);
    if (!ggml_backend_supports_op(backend, d)) {
        std::printf("{\"case\":\"dram_add\",\"skipped\":\"unsupported\"}\n");
        ggml_backend_buffer_free(buf); ggml_free(ctx); return true;
    }
    for (int i = 0; i < 3; ++i) { ggml_backend_graph_compute(backend, gf); ggml_backend_synchronize(backend); }

    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        const int64_t t0 = ggml_time_us();
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        t.push_back((double)(ggml_time_us() - t0));
    }
    std::sort(t.begin(), t.end());
    const double med = t[t.size() / 2];
    const double bytes = 3.0 * (double)n * sizeof(float);
    const double gbps = bytes / (med * 1e-6) / 1e9;
    std::printf("{\"case\":\"dram_add\",\"n\":%" PRId64 ",\"reps\":%d,\"median_us\":%.1f,\"gbps\":%.2f}\n",
                n, reps, med, gbps);
    ggml_backend_buffer_free(buf); ggml_free(ctx);
    return true;
}

static bool run_dram_read(ggml_backend_t backend, int64_t n, int reps) {
    ggml_init_params ip = { 16u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    const int64_t row = 4096;
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, row, n / row);
    ggml_tensor * d = ggml_sum_rows(ctx, a);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return false; }

    std::vector<float> h((size_t)n);
    fill_f32(h, n, 0.5f, -0.25f);
    ggml_backend_tensor_set(a, h.data(), 0, ggml_nbytes(a));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, d);
    if (!ggml_backend_supports_op(backend, d)) {
        std::printf("{\"case\":\"dram_read\",\"skipped\":\"unsupported\"}\n");
        ggml_backend_buffer_free(buf); ggml_free(ctx); return true;
    }
    for (int i = 0; i < 3; ++i) { ggml_backend_graph_compute(backend, gf); ggml_backend_synchronize(backend); }

    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        const int64_t t0 = ggml_time_us();
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        t.push_back((double)(ggml_time_us() - t0));
    }
    std::sort(t.begin(), t.end());
    const double med = t[t.size() / 2];
    const double bytes = (double)n * sizeof(float);
    const double gbps = bytes / (med * 1e-6) / 1e9;
    std::printf("{\"case\":\"dram_read\",\"n\":%" PRId64 ",\"reps\":%d,\"median_us\":%.1f,\"gbps\":%.2f}\n",
                n, reps, med, gbps);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

static bool run_dram_write(ggml_backend_t backend, int64_t n, int reps) {
    ggml_init_params ip = { 16u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * d = ggml_fill_inplace(ctx, a, 0.5f);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return false; }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, d);
    if (!ggml_backend_supports_op(backend, d)) {
        std::printf("{\"case\":\"dram_write\",\"skipped\":\"unsupported\"}\n");
        ggml_backend_buffer_free(buf); ggml_free(ctx); return true;
    }
    for (int i = 0; i < 3; ++i) { ggml_backend_graph_compute(backend, gf); ggml_backend_synchronize(backend); }

    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        const int64_t t0 = ggml_time_us();
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        t.push_back((double)(ggml_time_us() - t0));
    }
    std::sort(t.begin(), t.end());
    const double med = t[t.size() / 2];
    const double bytes = (double)n * sizeof(float);
    const double gbps = bytes / (med * 1e-6) / 1e9;
    std::printf("{\"case\":\"dram_write\",\"n\":%" PRId64 ",\"reps\":%d,\"median_us\":%.1f,\"gbps\":%.2f}\n",
                n, reps, med, gbps);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

static bool run_matvec_weight(
        ggml_backend_t backend, const char * case_name, ggml_type type, int64_t m, int64_t k, int reps) {
    ggml_init_params ip = { 16u * 1024u * 1024u, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, type, k, m);
    ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
    ggml_tensor * d = ggml_mul_mat(ctx, a, b);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return false; }

    const size_t abytes = ggml_nbytes(a);
    std::vector<uint8_t> hab(abytes);
    for (size_t i = 0; i < abytes; ++i) hab[i] = (uint8_t)(((i * 1103515245u + 12345u) >> 16) & 0xff);
    ggml_backend_tensor_set(a, hab.data(), 0, abytes);
    std::vector<float> hb((size_t)k);
    fill_f32(hb, k, 0.5f, -0.25f);
    ggml_backend_tensor_set(b, hb.data(), 0, ggml_nbytes(b));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, d);
    if (!ggml_backend_supports_op(backend, d)) {
        std::printf("{\"case\":\"%s\",\"skipped\":\"unsupported\"}\n", case_name);
        ggml_backend_buffer_free(buf); ggml_free(ctx); return true;
    }
    for (int i = 0; i < 3; ++i) { ggml_backend_graph_compute(backend, gf); ggml_backend_synchronize(backend); }

    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        const int64_t t0 = ggml_time_us();
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        t.push_back((double)(ggml_time_us() - t0));
    }
    std::sort(t.begin(), t.end());
    const double med = t[t.size() / 2];
    const double gbps = (double)abytes / (med * 1e-6) / 1e9;
    std::printf(
        "{\"case\":\"%s\",\"type_a\":\"%s\",\"m\":%" PRId64 ",\"n\":1,\"k\":%" PRId64
        ",\"weight_bytes\":%zu,\"reps\":%d,\"median_us\":%.1f,\"gbps\":%.2f}\n",
        case_name, ggml_type_name(type), m, k, abytes, reps, med, gbps);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

int main(int argc, char ** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 10;
#ifdef PEAK_HIP
    if (ggml_backend_cuda_get_device_count() <= 0) {
        std::fprintf(stderr, "no HIP device\n");
        return 1;
    }
    char desc[256] = {0};
    ggml_backend_cuda_get_device_description(0, desc, sizeof(desc));
    ggml_backend_t backend = ggml_backend_cuda_init(0);
#else
    if (ggml_backend_vk_get_device_count() <= 0) {
        std::fprintf(stderr, "no Vulkan device\n");
        return 1;
    }
    char desc[256] = {0};
    ggml_backend_vk_get_device_description(0, desc, sizeof(desc));
    ggml_backend_t backend = ggml_backend_vk_init(0);
#endif
    if (!backend) { std::fprintf(stderr, "backend init failed\n"); return 1; }

    const std::string sclk0 = read_clock("pp_dpm_sclk");
    const std::string mclk0 = read_clock("pp_dpm_mclk");
    std::printf("{\"device\":\"%s\",\"sclk_before\":\"%s\",\"mclk_before\":\"%s\",\"mesa\":\"%s\"}\n",
                json_escape(desc).c_str(), json_escape(sclk0).c_str(), json_escape(mclk0).c_str(),
                json_escape(getenv("MESA_LOADER_DRIVER_OVERRIDE") ? getenv("MESA_LOADER_DRIVER_OVERRIDE") : "").c_str());

    const int burn_ms = argc > 2 ? std::atoi(argv[2]) : 5000;
    burn_gpu(backend, burn_ms);
    std::printf("{\"sclk_burn\":\"%s\",\"mclk_burn\":\"%s\"}\n",
                json_escape(read_clock("pp_dpm_sclk")).c_str(),
                json_escape(read_clock("pp_dpm_mclk")).c_str());

    const matmul_case cases[] = {
        { "f32_4096",   GGML_TYPE_F32,  GGML_TYPE_F32,  4096, 4096, 4096 },
        { "f16_4096",   GGML_TYPE_F16,  GGML_TYPE_F16,  4096, 4096, 4096 },
        { "q8_0_4096",  GGML_TYPE_Q8_0, GGML_TYPE_F32,  4096, 4096, 4096 },
        { "q5_K_4096",  GGML_TYPE_Q5_K, GGML_TYPE_F32,  4096, 4096, 4096 },
        { "q6_K_4096",  GGML_TYPE_Q6_K, GGML_TYPE_F32,  4096, 4096, 4096 },
        { "q8_0_ffn",   GGML_TYPE_Q8_0, GGML_TYPE_F32, 12288,  512, 2048 },
        { "q5_K_ffn",   GGML_TYPE_Q5_K, GGML_TYPE_F32, 12288,  512, 2048 },
        { "q6_K_ffn",   GGML_TYPE_Q6_K, GGML_TYPE_F32, 12288,  512, 2048 },
        { "q8_0_ssm",   GGML_TYPE_Q8_0, GGML_TYPE_F32,  2048,  512, 4096 },
        { "q4_0_4096",  GGML_TYPE_Q4_0, GGML_TYPE_F32,  4096, 4096, 4096 },
        { "q4_0_ffn",   GGML_TYPE_Q4_0, GGML_TYPE_F32, 12288,  512, 2048 },
        { "q4_0_2048",  GGML_TYPE_Q4_0, GGML_TYPE_F32,  2048, 2048, 2048 },
        { "f32_2048",   GGML_TYPE_F32,  GGML_TYPE_F32,  2048, 2048, 2048 },
        { "f32_8192",   GGML_TYPE_F32,  GGML_TYPE_F32,  8192, 8192, 8192 },
        { "f16_2048",   GGML_TYPE_F16,  GGML_TYPE_F16,  2048, 2048, 2048 },
        { "f16_8192",   GGML_TYPE_F16,  GGML_TYPE_F16,  8192, 8192, 8192 },
        { "q8_0_2048",  GGML_TYPE_Q8_0, GGML_TYPE_F32,  2048, 2048, 2048 },
        { "q8_0_8192",  GGML_TYPE_Q8_0, GGML_TYPE_F32,  8192, 8192, 8192 },
    };

    const char * only = getenv("PEAK_CASE");
    for (const auto & c : cases) {
        if (only && strcmp(only, c.name) != 0) continue;
        run_matmul(backend, c, reps);
    }
    if (!only || strcmp(only, "dram_add") == 0) {
        run_dram_add(backend, 64ll * 1024 * 1024, reps);
    }
    if (!only || strcmp(only, "dram_read") == 0) {
        run_dram_read(backend, 64ll * 1024 * 1024, reps);
    }
    if (!only || strcmp(only, "dram_write") == 0) {
        run_dram_write(backend, 64ll * 1024 * 1024, reps);
    }
    if (!only || strcmp(only, "dram_matvec_q4k") == 0) {
        run_matvec_weight(backend, "dram_matvec_q4k", GGML_TYPE_Q4_K, 32768, 4096, reps);
    }
    if (!only || strcmp(only, "dram_matvec_q4_0") == 0) {
        run_matvec_weight(backend, "dram_matvec_q4_0", GGML_TYPE_Q4_0, 32768, 4096, reps);
    }
    if (!only || strcmp(only, "dram_matvec_iq4xs") == 0) {
        run_matvec_weight(backend, "dram_matvec_iq4xs", GGML_TYPE_IQ4_XS, 32768, 4096, reps);
    }

    const std::string sclk1 = read_clock("pp_dpm_sclk");
    const std::string mclk1 = read_clock("pp_dpm_mclk");
    std::printf("{\"sclk_after\":\"%s\",\"mclk_after\":\"%s\"}\n",
                json_escape(sclk1).c_str(), json_escape(mclk1).c_str());

    ggml_backend_free(backend);
    return 0;
}
