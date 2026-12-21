#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#ifdef __APPLE__
#ifdef __OBJC__
#include "../../internal/benchmetrics/metal_darwin.h"
#endif
#include <libproc.h>
#include <unistd.h>
#endif

#include "ggml-backend.h"
#include "llama.h"

static void fail(const char *message) {
    fprintf(stderr, "%s\n", message);
    exit(EXIT_FAILURE);
}

static int32_t positive(const char *text) {
    char *end = NULL;
    errno = 0;
    long n = strtol(text, &end, 10);
    if (errno || end == text || *end || n <= 0 || n > INT_MAX) fail("invalid positive integer");
    return (int32_t) n;
}

static uint64_t monotonic_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) fail("clock_gettime failed");
    return (uint64_t) t.tv_sec * 1000000000u + (uint64_t) t.tv_nsec;
}

static void report_usage(void) {
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage)) fail("getrusage failed");
    uint64_t rss = (uint64_t) usage.ru_maxrss;
#ifndef __APPLE__
    rss *= 1024;
#endif
    printf(",\"peak_rss_bytes\":%" PRIu64 ",\"major_faults\":%" PRIu64 ",\"block_input_ops\":%" PRIu64,
           rss, (uint64_t) usage.ru_majflt, (uint64_t) usage.ru_inblock);
#ifdef __APPLE__
    struct rusage_info_v2 info = {0};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V2, (rusage_info_t *) &info) == 0) {
        printf(",\"disk_read_bytes\":%" PRIu64, (uint64_t) info.ri_diskio_bytesread);
    }
#elif defined(__linux__)
    FILE *io = fopen("/proc/self/io", "r");
    if (io) {
        char line[128];
        uint64_t bytes;
        while (fgets(line, sizeof(line), io)) {
            if (sscanf(line, "read_bytes: %" SCNu64, &bytes) == 1) {
                printf(",\"disk_read_bytes\":%" PRIu64, bytes);
                break;
            }
        }
        fclose(io);
    }
#endif
}

static llama_token *workload(const struct llama_vocab *vocab, const char *input, int32_t count) {
    FILE *file = fopen(input[0] == '@' ? input + 1 : input, "rb");
    if (!file) fail("could not open input corpus or token IDs");
    llama_token *tokens = malloc((size_t) count * sizeof(*tokens));
    if (!tokens) fail("could not allocate input tokens");
    if (input[0] == '@') {
        const int32_t vocab_size = llama_vocab_n_tokens(vocab);
        for (int32_t i = 0; i < count; i++) {
            int64_t id;
            if (fscanf(file, "%" SCNd64, &id) != 1 || id < 0 || id >= vocab_size) fail("invalid input token ID");
            tokens[i] = (llama_token) id;
        }
        char extra;
        if (fscanf(file, " %c", &extra) != EOF) fail("token input has extra data");
    } else {
        if (fseek(file, 0, SEEK_END)) fail("could not seek corpus");
        long length = ftell(file);
        if (length <= 0 || length > 16 * 1024 * 1024 || fseek(file, 0, SEEK_SET)) fail("invalid corpus length");
        char *text = malloc((size_t) length);
        if (!text || fread(text, 1, (size_t) length, file) != (size_t) length) fail("could not read corpus");
        int32_t capacity = llama_tokenize(vocab, text, (int32_t) length, NULL, 0, true, false);
        if (capacity >= 0 || capacity == INT_MIN || -capacity < count) fail("corpus yielded too few tokens");
        capacity = -capacity;
        llama_token *all = malloc((size_t) capacity * sizeof(*all));
        if (!all || llama_tokenize(vocab, text, (int32_t) length, all, capacity, true, false) < count) fail("tokenization failed");
        memcpy(tokens, all, (size_t) count * sizeof(*tokens));
        free(all);
        free(text);
    }
    if (fclose(file)) fail("could not close input");
    return tokens;
}

static llama_token evaluate(struct llama_context *ctx, struct llama_batch_ext *batch,
        const llama_token *tokens, int32_t length, int32_t start, int32_t vocab) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < length; i++) {
        const int32_t entry = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos position = start + i;
        if (entry < 0 || !llama_batch_ext_set_pos(batch, entry, &position) ||
                !llama_batch_ext_set_output_logits(batch, entry, i + 1 == length)) fail("could not build llama.cpp batch");
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) fail("llama.cpp evaluation failed");
    llama_synchronize(ctx);
    const float *logits = llama_get_logits_ith(ctx, -1);
    if (!logits) fail("llama.cpp returned no logits");
    llama_token best = -1;
    float maximum = -INFINITY;
    for (int32_t i = 0; i < vocab; i++) {
        if (isfinite(logits[i]) && logits[i] > maximum) {
            maximum = logits[i];
            best = i;
        }
    }
    if (best < 0) fail("llama.cpp returned no finite logits");
    return best;
}

int main(int argc, char **argv) {
    if (argc < 10) fail("usage: llama-decoder-compare MODEL CORPUS|@IDS IDS_OUT PROMPT DECODE "
                        "CONTEXT THREADS RUNS cpu|metal [--cpu-moe] [--gpu-layers N] "
                        "[--no-repack] [--moe-cache-mib N] [--autoregressive]");
    const int32_t prompt = positive(argv[4]);
    const int32_t decode = positive(argv[5]);
    const int32_t length = positive(argv[6]);
    const int32_t threads = positive(argv[7]);
    const int32_t runs = positive(argv[8]);
    const bool metal = strcmp(argv[9], "metal") == 0;
    if (!metal && strcmp(argv[9], "cpu") != 0) fail("expected cpu or metal");
    if (decode > length || prompt > length - decode) fail("token count exceeds requested context");

    uint64_t start = monotonic_ns();
    ggml_backend_load_all();
    llama_backend_init();
    if (metal && !ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) fail("no llama.cpp GPU backend");
    struct llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t cpu_only[] = {NULL};
    if (!metal) mp.devices = cpu_only;
    mp.n_gpu_layers = metal ? -1 : 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = true;
    // Match llama.cpp's --cpu-moe override. The array must outlive model loading.
    struct llama_model_tensor_buft_override experts[] = {
        {"\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type()},
        {NULL, NULL},
    };
    bool generate = false;
#ifdef COMPARE_MOE_CACHE
    size_t moe_cache = 0;
#endif
    for (int i = 10; i < argc; ++i) {
        if (metal && !strcmp(argv[i], "--cpu-moe")) mp.tensor_buft_overrides = experts;
        else if (metal && !strcmp(argv[i], "--gpu-layers") && i + 1 < argc) mp.n_gpu_layers = positive(argv[++i]);
        else if (!strcmp(argv[i], "--no-repack")) mp.use_extra_bufts = false;
        else if (!strcmp(argv[i], "--autoregressive")) generate = true;
#ifdef COMPARE_MOE_CACHE
        else if (metal && !strcmp(argv[i], "--moe-cache-mib") && i + 1 < argc) moe_cache = (size_t) positive(argv[++i]) << 20;
#endif
        else fail("invalid llama.cpp option");
    }
#ifdef COMPARE_MOE_CACHE
    if (moe_cache && !mp.tensor_buft_overrides) fail("--moe-cache-mib requires --cpu-moe");
#endif
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) fail("could not load model with llama.cpp");
    struct llama_context_params cp = llama_context_default_params();
#ifdef COMPARE_MOE_CACHE
    cp.moe_cache_size = moe_cache;
#endif
    cp.n_ctx = length;
    cp.n_batch = prompt;
    cp.n_ubatch = prompt < 512 ? prompt : 512;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.offload_kqv = metal;
    cp.op_offload = metal;
    if (!metal) {
        cp.type_k = cp.type_v = GGML_TYPE_F32;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    const char *kv_format = getenv("GOPHERLLM_COMPARE_KV_FORMAT");
    if (kv_format && *kv_format) {
        if (strcmp(kv_format, "f32") == 0) cp.type_k = cp.type_v = GGML_TYPE_F32;
        else if (strcmp(kv_format, "f16") == 0) cp.type_k = cp.type_v = GGML_TYPE_F16;
        else fail("invalid comparison KV format");
    }
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) fail("could not allocate llama.cpp context");
    printf("COMPARE_JSON {\"phase\":\"setup\",\"ns\":%" PRIu64
           ",\"key_format\":\"%s\",\"value_format\":\"%s\",\"gpu_layers_requested\":%" PRId32,
            monotonic_ns() - start, ggml_type_name(cp.type_k), ggml_type_name(cp.type_v), mp.n_gpu_layers);
    report_usage();
    puts("}");
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    const int32_t vocab_size = llama_vocab_n_tokens(vocab);
    const int32_t n_input = generate ? prompt : prompt + decode;
    llama_token *tokens = workload(vocab, argv[2], n_input);
    FILE *output = fopen(argv[3], "w");
    if (!output) fail("could not write selected workload");
    for (int32_t i = 0; i < n_input; i++) {
        if (fprintf(output, "%" PRId32 "\n", tokens[i]) <= 0) fail("could not write token ID");
    }
    if (fclose(output)) fail("could not close workload file");

    struct llama_batch_ext *batch = llama_batch_ext_init(ctx);
    llama_token *predicted = malloc(((size_t) decode + 1) * sizeof(*predicted));
    if (!batch || !predicted) fail("could not allocate comparison scratch");
    for (int32_t rep = 0; rep < runs; rep++) {
        if (rep) {
            llama_memory_clear(llama_get_memory(ctx), true);
            llama_synchronize(ctx);
        }
        start = monotonic_ns();
        predicted[0] = evaluate(ctx, batch, tokens, prompt, 0, vocab_size);
        const uint64_t prefill = monotonic_ns() - start;
        start = monotonic_ns();
        for (int32_t i = 0; i < decode; i++) {
            const llama_token *input = generate ? &predicted[i] : tokens + prompt + i;
            predicted[i + 1] = evaluate(ctx, batch, input, 1, prompt + i, vocab_size);
        }
        const uint64_t generation = monotonic_ns() - start;
        printf("COMPARE_JSON {\"phase\":\"sample\",\"rep\":%" PRId32 ",\"prefill_ns\":%" PRIu64
               ",\"decode_ns\":%" PRIu64, rep, prefill, generation);
        report_usage();
#if defined(__APPLE__) && defined(__OBJC__)
        if (metal) printf(",\"metal_allocated_bytes\":%" PRIu64, benchmark_metal_allocated_bytes());
#endif
        fputs(",\"predictions\":[", stdout);
        for (int32_t i = 0; i <= decode; i++) printf("%s%" PRId32, i ? "," : "", predicted[i]);
        puts("]}");
        fflush(stdout);
    }
    free(tokens);
    free(predicted);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
