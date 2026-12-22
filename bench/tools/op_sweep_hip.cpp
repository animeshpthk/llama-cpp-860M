// Cold/warm HIP op microbenchmark with L2-thrash flush and event timing.
//
// Build: bench/tools/build_op_sweep.sh  (inside steambox; hipcc links ggml-hip)
// Run:   op_sweep_hip [--reps N] [--warmup N] [--warm-copies N] [--flush-mb N]
//                      [--cases a,b] [--roof-gbps G] [--roof-tflops T]
//
// Each case builds one ggml graph (weight matvec/matmul or elementwise add),
// queues HIP events on the ggml CUDA/HIP backend stream, measures a warm batch
// and a cold batch with a configurable L2-thrash fill graph queued before each
// target launch. Output is JSONL. Diagnostic only, not e2e evidence.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"
#include "common-context.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void fill_f32(std::vector<float> & v, int64_t n, float scale, float off) {
    for (int64_t i = 0; i < n; ++i) {
        v[i] = scale * (float)((i * 1103515245 + 12345) % 1024) / 1024.0f + off;
    }
}

struct sweep_case {
    const char * name;
    const char * kind; // matvec/matmul/add
    ggml_type type_a;
    int64_t m;
    int64_t n;
    int64_t k;
    double bytes;
    double flops;
};

struct graph_handle {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * a = nullptr;
    ggml_tensor * b = nullptr;
    ggml_tensor * out = nullptr;
    std::vector<ggml_tensor *> outs;
};

static void free_graph(graph_handle & g) {
    if (g.buf) ggml_backend_buffer_free(g.buf);
    if (g.ctx) ggml_free(g.ctx);
    g = {};
}

static void * tensor_base(ggml_tensor * t) {
    return t->data;
}

static bool build_target(ggml_backend_t backend, const sweep_case & c, int copies, graph_handle & g) {
    ggml_init_params ip = { 64u * 1024u * 1024u, nullptr, true };
    g.ctx = ggml_init(ip);
    if (!g.ctx) return false;
    if (strcmp(c.kind, "add") == 0) {
        g.a = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, c.m);
        g.b = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, c.m);
        for (int i = 0; i < copies; ++i) g.outs.push_back(ggml_add(g.ctx, g.a, g.b));
    } else {
        g.a = ggml_new_tensor_2d(g.ctx, c.type_a, c.k, c.m);
        g.b = ggml_new_tensor_2d(g.ctx, GGML_TYPE_F32, c.k, c.n);
        for (int i = 0; i < copies; ++i) g.outs.push_back(ggml_mul_mat(g.ctx, g.a, g.b));
    }
    g.out = g.outs.back();
    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    if (!g.buf) {
        free_graph(g);
        return false;
    }
    if (strcmp(c.kind, "add") == 0) {
        std::vector<float> h((size_t)c.m);
        fill_f32(h, c.m, 0.5f, -0.25f);
        ggml_backend_tensor_set(g.a, h.data(), 0, ggml_nbytes(g.a));
        ggml_backend_tensor_set(g.b, h.data(), 0, ggml_nbytes(g.b));
    } else {
        const size_t abytes = ggml_nbytes(g.a);
        std::vector<uint8_t> hab(abytes);
        for (size_t i = 0; i < abytes; ++i) {
            hab[i] = (uint8_t)(((i * 1103515245u + 12345u) >> 16) & 0xff);
        }
        ggml_backend_tensor_set(g.a, hab.data(), 0, abytes);
        std::vector<float> hb((size_t)c.k * c.n);
        fill_f32(hb, (int64_t)hb.size(), 0.5f, -0.25f);
        ggml_backend_tensor_set(g.b, hb.data(), 0, ggml_nbytes(g.b));
    }
    g.gf = ggml_new_graph(g.ctx);
    for (ggml_tensor * out : g.outs) {
        ggml_build_forward_expand(g.gf, out);
    }
    if (!ggml_backend_supports_op(backend, g.out)) {
        free_graph(g);
        return false;
    }
    return true;
}

static bool build_flush(ggml_backend_t backend, int64_t n_elems, graph_handle & g) {
    ggml_init_params ip = { 16u * 1024u * 1024u, nullptr, true };
    g.ctx = ggml_init(ip);
    if (!g.ctx) return false;
    ggml_tensor * a = ggml_new_tensor_1d(g.ctx, GGML_TYPE_F32, n_elems);
    ggml_tensor * out = ggml_fill_inplace(g.ctx, a, 0.5f);
    g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
    if (!g.buf) {
        free_graph(g);
        return false;
    }
    g.gf = ggml_new_graph(g.ctx);
    ggml_build_forward_expand(g.gf, out);
    if (!ggml_backend_supports_op(backend, out)) {
        free_graph(g);
        return false;
    }
    return true;
}

static std::vector<double> event_times_ms(hipEvent_t * starts, hipEvent_t * ends, int n) {
    std::vector<double> out;
    out.reserve(n);
    for (int i = 0; i < n; ++i) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, starts[i], ends[i]) == hipSuccess) {
            out.push_back((double)ms);
        }
    }
    return out;
}

static double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void usage() {
    std::fprintf(stderr,
        "usage: op_sweep_hip [--reps N] [--warmup N] [--warm-copies N] [--flush-mb N] "
        "[--cases a,b] [--roof-gbps G] [--roof-tflops T]\n");
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);
    int reps = 32;
    int warmup = 5;
    int warm_copies = 32;
    double flush_mb = 256.0;
    double roof_gbps = 0.0;
    double roof_tflops = 0.0;
    std::string only;
    for (int i = 1; i < argc; ++i) {
        const char * a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return argv[++i];
        };
        if (strcmp(a, "--reps") == 0) reps = std::atoi(next());
        else if (strcmp(a, "--warmup") == 0) warmup = std::atoi(next());
        else if (strcmp(a, "--warm-copies") == 0) warm_copies = std::atoi(next());
        else if (strcmp(a, "--flush-mb") == 0) flush_mb = std::atof(next());
        else if (strcmp(a, "--cases") == 0) only = next();
        else if (strcmp(a, "--roof-gbps") == 0) roof_gbps = std::atof(next());
        else if (strcmp(a, "--roof-tflops") == 0) roof_tflops = std::atof(next());
        else { usage(); return 2; }
    }
    if (reps < 1 || warmup < 0 || warm_copies < 1 || flush_mb <= 0.0) { usage(); return 2; }
    if (ggml_backend_cuda_get_device_count() <= 0) {
        std::fprintf(stderr, "no HIP device\n");
        return 1;
    }
    char desc[256] = {0};
    ggml_backend_cuda_get_device_description(0, desc, sizeof(desc));
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        std::fprintf(stderr, "backend init failed\n");
        return 1;
    }
    auto * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    hipStream_t stream = cuda_ctx->stream();

    std::vector<sweep_case> cases = {
        // Small L2-fit shapes where a 256 MB flush should expose the warm/cold delta.
        {"matvec_q4_0_1024x512", "matvec", GGML_TYPE_Q4_0, 1024, 1, 512, 0.0, 0.0},
        {"matvec_q8_0_1024x512", "matvec", GGML_TYPE_Q8_0, 1024, 1, 512, 0.0, 0.0},
        {"matvec_f16_1024x512", "matvec", GGML_TYPE_F16, 1024, 1, 512, 0.0, 0.0},
        {"matmul_f16_512x1024x8", "matmul", GGML_TYPE_F16, 512, 8, 1024, 0.0, 0.0},
        {"add_f32_65536", "add", GGML_TYPE_F32, 65536, 1, 1, 0.0, 0.0},
    };
    for (auto & c : cases) {
        if (strcmp(c.kind, "add") == 0) {
            c.bytes = 3.0 * (double)c.m * sizeof(float);
            c.flops = (double)c.m;
        } else {
            c.bytes = (double)ggml_row_size(c.type_a, c.k) * (double)c.m +
                      (double)c.k * c.n * sizeof(float) + (double)c.m * c.n * sizeof(float);
            c.flops = 2.0 * (double)c.m * c.n * c.k;
        }
    }

    graph_handle flush;
    const int64_t flush_elems = (int64_t)(flush_mb * 1024.0 * 1024.0 / sizeof(float));
    if (!build_flush(backend, flush_elems, flush)) {
        std::fprintf(stderr, "flush graph unsupported\n");
        return 1;
    }
    // warm the flush graph once (compile/pipeline caches)
    ggml_backend_graph_compute(backend, flush.gf);
    ggml_backend_synchronize(backend);

    std::printf("{\"device\":\"%s\",\"reps\":%d,\"warmup\":%d,\"warm_copies\":%d,\"flush_mb\":%.1f,\"stream\":\"ggml-cuda-default\"}\n",
                desc, reps, warmup, warm_copies, flush_mb);

    std::vector<hipEvent_t> starts(reps), ends(reps);
    for (int i = 0; i < reps; ++i) {
        hipEventCreate(&starts[i]);
        hipEventCreate(&ends[i]);
    }

    for (const auto & c : cases) {
        if (!only.empty()) {
            bool hit = false;
            std::string list = only + ",";
            if (list.find(std::string(c.name) + ",") != std::string::npos) hit = true;
            if (!hit) continue;
        }
        graph_handle target;
        graph_handle warm_target;
        if (!build_target(backend, c, 1, target)) {
            std::printf("{\"case\":\"%s\",\"skipped\":\"unsupported\"}\n", c.name);
            continue;
        }
        if (!build_target(backend, c, warm_copies, warm_target)) {
            std::printf("{\"case\":\"%s\",\"skipped\":\"warm_unsupported\"}\n", c.name);
            free_graph(target);
            continue;
        }
        for (int i = 0; i < warmup; ++i) {
            ggml_backend_graph_compute(backend, target.gf);
            ggml_backend_graph_compute(backend, warm_target.gf);
        }
        ggml_backend_synchronize(backend);

        // Warm: one graph compute queues `warm_copies` independent target nodes
        // sharing the same warm weights; elapsed/copies amortizes host dispatch
        // and one leading event gap without evicting the weights from L2.
        std::vector<double> warm_us_vals;
        for (int i = 0; i < reps; ++i) {
            hipEventRecord(starts[i], stream);
            ggml_backend_graph_compute(backend, warm_target.gf);
            hipEventRecord(ends[i], stream);
        }
        hipEventSynchronize(ends[reps - 1]);
        for (double ms_i : event_times_ms(starts.data(), ends.data(), reps)) {
            warm_us_vals.push_back(ms_i * 1000.0 / warm_copies);
        }
        const double warm_us = median(warm_us_vals);
        {
            // Cold: flush, start event, target, end event per rep; do not sync flush.
            for (int i = 0; i < reps; ++i) {
                ggml_backend_graph_compute(backend, flush.gf);
                hipEventRecord(starts[i], stream);
                ggml_backend_graph_compute(backend, target.gf);
                hipEventRecord(ends[i], stream);
            }
            hipEventSynchronize(ends[reps - 1]);
            std::vector<double> cold_us;
            for (double ms_i : event_times_ms(starts.data(), ends.data(), reps)) {
                cold_us.push_back(ms_i * 1000.0);
            }
            const double cold_med_us = median(cold_us);
            std::vector<double> sorted = cold_us;
            std::sort(sorted.begin(), sorted.end());
            const double cold_min_us = sorted.empty() ? 0.0 : sorted.front();
            const double cold_max_us = sorted.empty() ? 0.0 : sorted.back();
            const double warm_gbps = c.bytes / (warm_us * 1e-6) / 1e9;
            const double cold_gbps = c.bytes / (cold_med_us * 1e-6) / 1e9;
            const double warm_tflops = c.flops / (warm_us * 1e-6) / 1e12;
            const double cold_tflops = c.flops / (cold_med_us * 1e-6) / 1e12;
            const bool non_mono = cold_med_us <= warm_us;
            double def_warm = 0.0, def_cold = 0.0;
            if (roof_gbps > 0.0) {
                def_warm = std::max(0.0, 100.0 * (1.0 - warm_gbps / roof_gbps));
                def_cold = std::max(0.0, 100.0 * (1.0 - cold_gbps / roof_gbps));
            } else if (roof_tflops > 0.0) {
                def_warm = std::max(0.0, 100.0 * (1.0 - warm_tflops / roof_tflops));
                def_cold = std::max(0.0, 100.0 * (1.0 - cold_tflops / roof_tflops));
            }
            std::printf(
                "{\"case\":\"%s\",\"kind\":\"%s\",\"type_a\":\"%s\",\"m\":%" PRId64
                ",\"n\":%" PRId64 ",\"k\":%" PRId64 ",\"bytes\":%.0f,\"flops\":%.0f"
                ",\"warm_us\":%.3f,\"warm_gbps\":%.3f,\"warm_tflops\":%.4f"
                ",\"cold_median_us\":%.3f,\"cold_min_us\":%.3f,\"cold_max_us\":%.3f"
                ",\"cold_gbps\":%.3f,\"cold_tflops\":%.4f,\"cold_over_warm\":%.3f"
                ",\"non_monotonic\":%s,\"roof_gbps\":%.2f,\"roof_tflops\":%.3f"
                ",\"deficit_warm_pct\":%.2f,\"deficit_cold_pct\":%.2f}\n",
                c.name, c.kind, ggml_type_name(c.type_a), c.m, c.n, c.k, c.bytes, c.flops,
                warm_us, warm_gbps, warm_tflops, cold_med_us, cold_min_us, cold_max_us,
                cold_gbps, cold_tflops, cold_med_us > 0.0 ? cold_med_us / warm_us : 0.0,
                non_mono ? "true" : "false", roof_gbps, roof_tflops, def_warm, def_cold);
        }
        free_graph(target);
        free_graph(warm_target);
    }
    for (int i = 0; i < reps; ++i) {
        hipEventDestroy(starts[i]);
        hipEventDestroy(ends[i]);
    }
    free_graph(flush);
    ggml_backend_free(backend);
    return 0;
}
