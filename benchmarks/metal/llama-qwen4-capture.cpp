#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

struct Trace {
    explicit Trace(int layer) : suffix("-" + std::to_string(layer)) {}
    int position = 0;
    std::string suffix;
};

static bool is_layer_tensor(std::string_view name, std::string_view tensor, std::string_view suffix) {
    return name.size() == tensor.size() + suffix.size() &&
        name.substr(0, tensor.size()) == tensor && name.substr(tensor.size()) == suffix;
}

static bool trace_tensor(ggml_tensor * t, bool ask, void * data) {
    const std::string_view name = ggml_get_name(t);
    const auto * trace = static_cast<Trace *>(data);
    const bool keep = name == "result_norm" || name == "h_nextn" ||
        is_layer_tensor(name, "Kcur", trace->suffix) ||
        is_layer_tensor(name, "Vcur", trace->suffix) ||
        is_layer_tensor(name, "indexer_pool_k_new", trace->suffix);
    if (ask) return keep;
    std::cerr << std::setprecision(std::numeric_limits<float>::max_digits10)
        << "trace " << trace->position << ' ' << name << ' ' << ggml_type_name(t->type);
    for (auto n : t->ne) std::cerr << ' ' << n;
    if (t->type == GGML_TYPE_F32 && ggml_is_contiguous(t)) {
        std::vector<float> sample(std::min<int64_t>(4, ggml_nelements(t)));
        ggml_backend_tensor_get(t, sample.data(), 0, sample.size()*sizeof(float));
        for (auto value : sample) std::cerr << ' ' << value;
    }
    std::cerr << '\n';
    return true;
}

static void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

static int non_negative(std::string_view text, const char * message) {
    int value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    require(result.ec == std::errc{} && result.ptr == text.data() + text.size() && value >= 0, message);
    return value;
}

static llama_token argmax(const float * logits, int vocab) {
    float best = -std::numeric_limits<float>::infinity();
    llama_token token = -1;
    for (int i = 0; i < vocab; ++i) {
        if (std::isfinite(logits[i]) && logits[i] > best) {
            best = logits[i];
            token = i;
        }
    }
    require(token >= 0, "no finite candidate");
    return token;
}

int main(int argc, char ** argv) try {
    bool capture_draft = argc > 6 && std::string_view(argv[argc - 1]) == "--draft";
    if (capture_draft) --argc;
    require(argc == 6 || argc == 7,
        "usage: llama-qwen4-capture MODEL PROMPT_FILE OUTPUT DECODE_STEPS THREADS [TRACE_LAYER] [--draft]");
    const int steps = non_negative(argv[4], "invalid decode step count");
    const int threads = non_negative(argv[5], "invalid thread count");
    require(threads > 0, "thread count must be positive");
    Trace trace(argc == 7 ? non_negative(argv[6], "invalid trace layer") : 0);
    const uint16_t endian = 1;
    require(*reinterpret_cast<const unsigned char *>(&endian) == 1, "capture requires little-endian host");
    std::ifstream input(argv[2], std::ios::binary);
    require(static_cast<bool>(input), "could not open prompt");
    const std::string text((std::istreambuf_iterator<char>(input)), {});
    require(!text.empty() && text.size() <= 65536, "invalid raw prompt length");
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    ggml_backend_dev_t none[] = {nullptr};
    mp.devices = none;
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.load_mtp = capture_draft;
    auto * model = llama_model_load_from_file(argv[1], mp);
    require(model != nullptr, "failed to map llama.cpp model");
    const auto * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int need = llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, true, false);
    require(need < 0 && need != std::numeric_limits<int>::min(), "tokenization sizing failed");
    std::vector<llama_token> ids(-need);
    require(llama_tokenize(vocab, text.data(), text.size(), ids.data(), ids.size(), true, false) == -need,
        "tokenization failed");
    require(ids.size() <= 8192 && steps <= 8192 - int(ids.size()), "capture context exceeds 8192 tokens");
    const int count = ids.size() + steps;
    auto cp = llama_context_default_params();
    cp.n_ctx = count;
    cp.n_batch = cp.n_ubatch = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.offload_kqv = cp.op_offload = false;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if (argc == 7 && !capture_draft) {
        cp.cb_eval = trace_tensor;
        cp.cb_eval_user_data = &trace;
    }
    auto * ctx = llama_init_from_model(model, cp);
    require(ctx != nullptr, "context init failed");
    auto * batch = llama_batch_ext_init(ctx);
    require(batch != nullptr, "batch init failed");
    llama_context * draft = nullptr;
    llama_batch_ext * draft_batch = nullptr;
    std::vector<float> pending;
    if (capture_draft) {
        llama_set_embeddings_nextn(ctx, true, false);
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        if (argc == 7) {
            cp.cb_eval = trace_tensor;
            cp.cb_eval_user_data = &trace;
        }
        draft = llama_init_from_model(model, cp);
        require(draft != nullptr, "draft context init failed");
        draft_batch = llama_batch_ext_init(draft);
        require(draft_batch != nullptr, "draft batch init failed");
        pending.resize(llama_model_n_embd_out(model));
    }
    std::ofstream output(argv[3], std::ios::binary | std::ios::trunc);
    const uint32_t header[] = {uint32_t(ids.size()), uint32_t(count), uint32_t(n_vocab)};
    output.write(reinterpret_cast<const char *>(header), sizeof(header));
    require(static_cast<bool>(output), "failed to write capture header");
    llama_token next = -1;
    for (llama_pos pos = 0; pos < count; ++pos) {
        trace.position = pos;
        const llama_token token = pos < int(ids.size()) ? ids[pos] : next;
        llama_batch_ext_clear(batch);
        const auto i = llama_batch_ext_add_token(batch, 0, token);
        require(i >= 0 && llama_batch_ext_set_pos(batch, i, &pos) &&
            llama_batch_ext_set_output_logits(batch, i, true), "could not set batch input");
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "llama.cpp decode failed");
        const float * logits = llama_get_logits_ith(ctx, -1);
        require(logits != nullptr, "missing logits");
        next = argmax(logits, n_vocab);
        if (capture_draft) {
            llama_batch_ext_clear(draft_batch);
            const auto j = llama_batch_ext_add_token(draft_batch, 0, token);
            require(j >= 0 && llama_batch_ext_set_pos(draft_batch, j, &pos) &&
                llama_batch_ext_set_output_logits(draft_batch, j, true) &&
                llama_batch_ext_set_embd_state(draft_batch, j, {pending.data(), 1, pending.size()}),
                "could not set draft batch");
            require(llama_process(draft, LLAMA_PROCESS_TYPE_DECODE, draft_batch) == 0, "draft decode failed");
            logits = llama_get_logits_ith(draft, -1);
            const float * hidden = llama_get_embeddings_nextn_ith(ctx, 0);
            require(logits && hidden, "missing draft logits or target residual");
            std::copy(hidden, hidden + pending.size(), pending.begin());
        }
        output.write(reinterpret_cast<const char *>(&token), sizeof(token));
        output.write(reinterpret_cast<const char *>(logits), sizeof(float)*n_vocab);
        require(static_cast<bool>(output), "failed to write capture row");
        std::cerr << "position " << pos << " input " << token << " argmax " << next << '\n';
    }
    output.close();
    require(static_cast<bool>(output), "failed to close capture");
    llama_batch_ext_free(batch);
    if (capture_draft) {
        llama_batch_ext_free(draft_batch);
        llama_free(draft);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
