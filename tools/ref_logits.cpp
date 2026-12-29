#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20 || c >= 0x7f) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out += (char) c;
                }
        }
    }
    return out;
}

static const char * ggml_type_name_fallback(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F32:  return "f32";
        case GGML_TYPE_F16:  return "f16";
        case GGML_TYPE_Q8_0: return "q8_0";
        default:             return "other";
    }
}

struct TopK {
    int k;
    std::vector<std::pair<float, int>> items;
    explicit TopK(int k_) : k(k_) {}
    void push(float v, int id) {
        if ((int) items.size() < k) {
            items.emplace_back(v, id);
            std::sort(items.begin(), items.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        } else if (v > items.back().first) {
            items.back() = {v, id};
            std::sort(items.begin(), items.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        }
    }
};

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompt;
    int n_steps = 16;
    int n_ctx = 2048;
    int n_batch = 512;
    int n_threads = 16;
    int n_gpu_layers = 0;
    bool seq_prefill = false;
    std::string out_prefix;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need = [&](const char * name) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", name);
                exit(2);
            }
            return argv[++i];
        };
        if (a == "-m" || a == "--model") model_path = need("--model");
        else if (a == "-p" || a == "--prompt") prompt = need("--prompt");
        else if (a == "-n" || a == "--n-predict") n_steps = std::stoi(need("--n-predict"));
        else if (a == "--n-ctx") n_ctx = std::stoi(need("--n-ctx"));
        else if (a == "--n-batch") n_batch = std::stoi(need("--n-batch"));
        else if (a == "--threads") n_threads = std::stoi(need("--threads"));
        else if (a == "--ngl") n_gpu_layers = std::stoi(need("--ngl"));
        else if (a == "--seq-prefill") seq_prefill = true;
        else if (a == "-o" || a == "--out") out_prefix = need("--out");
        else {
            fprintf(stderr, "usage: %s -m MODEL -p PROMPT [-n STEPS] [--n-ctx 2048] [--n-batch 512] [--threads 16] [--ngl 0] [--seq-prefill] -o OUT_PREFIX\n", argv[0]);
            return 2;
        }
    }
    if (model_path.empty() || out_prefix.empty()) {
        fprintf(stderr, "error: -m and -o are required\n");
        return 2;
    }

    llama_backend_init();

    const auto t_load0 = std::chrono::steady_clock::now();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    mparams.load_mtp = false;

    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (model == nullptr) {
        fprintf(stderr, "error: failed to load model %s\n", model_path.c_str());
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<llama_token> prompt_tokens;
    {
        int32_t n = -llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), nullptr, 0, false, true);
        if (n <= 0) {
            fprintf(stderr, "error: tokenize failed (%d)\n", n);
            return 1;
        }
        prompt_tokens.resize((size_t) n);
        int32_t n2 = llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), prompt_tokens.data(), n, false, true);
        if (n2 != n) {
            fprintf(stderr, "error: tokenize mismatch (%d vs %d)\n", n2, n);
            return 1;
        }
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) n_ctx;
    cparams.n_batch = (uint32_t) n_batch;
    cparams.n_ubatch = (uint32_t) n_batch;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = n_threads;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    cparams.offload_kqv = false;
    cparams.op_offload = false;
    cparams.no_perf = false;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "error: failed to create context\n");
        return 1;
    }

    const double load_ms = ms_since(t_load0);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (batch == nullptr) {
        fprintf(stderr, "error: failed to create batch\n");
        return 1;
    }

    auto run_batch = [&](const std::vector<llama_token> & toks, llama_pos pos0) -> int32_t {
        llama_batch_ext_clear(batch);
        for (size_t i = 0; i < toks.size(); i++) {
            int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i]);
            if (idx < 0) return -100 - idx;
            llama_pos pos = pos0 + (llama_pos) i;
            if (!llama_batch_ext_set_pos(batch, idx, &pos)) return -200;
        }
        int32_t last = (int32_t) toks.size() - 1;
        if (!llama_batch_ext_set_output_logits(batch, last, true)) return -201;
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    };

    struct StepInfo {
        int step;
        int argmax;
        float max_logit;
        double ms;
        TopK top;
        StepInfo(int s, int k) : step(s), argmax(-1), max_logit(0.0f), ms(0.0), top(k) {}
    };

    const auto t_prefill0 = std::chrono::steady_clock::now();
    if (seq_prefill) {
        for (size_t i = 0; i < prompt_tokens.size(); i++) {
            if (run_batch({prompt_tokens[i]}, (llama_pos) i) != 0) {
                fprintf(stderr, "error: prefill failed at token %zu\n", i);
                return 1;
            }
        }
    } else if (run_batch(prompt_tokens, 0) != 0) {
        fprintf(stderr, "error: prefill failed\n");
        return 1;
    }
    const double prefill_ms = ms_since(t_prefill0);

    float * logits = llama_get_logits_ith(ctx, -1);
    if (logits == nullptr) {
        fprintf(stderr, "error: logits NULL after prefill\n");
        return 1;
    }

    std::vector<int32_t> greedy_ids;
    greedy_ids.reserve((size_t) n_steps);
    std::vector<StepInfo> steps;
    steps.reserve((size_t) n_steps);

    {
        StepInfo si(0, 10);
        for (int32_t v = 0; v < n_vocab; v++) {
            float x = logits[v];
            si.top.push(x, v);
            if (si.argmax < 0 || x > si.max_logit) {
                si.max_logit = x;
                si.argmax = v;
            }
        }
        si.ms = prefill_ms;

        std::string logits_path = out_prefix + ".logits.f32";
        std::ofstream lf(logits_path, std::ios::binary);
        if (!lf) {
            fprintf(stderr, "error: cannot open %s\n", logits_path.c_str());
            return 1;
        }
        lf.write(reinterpret_cast<const char *>(logits), (std::streamsize) n_vocab * (std::streamsize) sizeof(float));
        lf.close();
        if (!lf) {
            fprintf(stderr, "error: failed writing %s\n", logits_path.c_str());
            return 1;
        }

        steps.push_back(std::move(si));
        greedy_ids.push_back(steps.back().argmax);
    }

    std::vector<double> decode_ms;
    for (int s = 1; s < n_steps; s++) {
        llama_token tok = greedy_ids[(size_t) s - 1];
        llama_pos pos = (llama_pos) prompt_tokens.size() + (llama_pos) (s - 1);
        const auto t0 = std::chrono::steady_clock::now();
        int rc = run_batch({tok}, pos);
        if (rc != 0) {
            fprintf(stderr, "error: decode step %d failed (%d)\n", s, rc);
            return 1;
        }
        double ms = ms_since(t0);
        decode_ms.push_back(ms);

        float * l2 = llama_get_logits_ith(ctx, -1);
        if (l2 == nullptr) {
            fprintf(stderr, "error: logits NULL at step %d\n", s);
            return 1;
        }
        StepInfo si(s, 10);
        for (int32_t v = 0; v < n_vocab; v++) {
            float x = l2[v];
            si.top.push(x, v);
            if (si.argmax < 0 || x > si.max_logit) {
                si.max_logit = x;
                si.argmax = v;
            }
        }
        si.ms = ms;
        steps.push_back(std::move(si));
        greedy_ids.push_back(steps.back().argmax);
    }

    double total_ms = load_ms + prefill_ms;
    for (double d : decode_ms) total_ms += d;

    std::string json_path = out_prefix + ".json";
    std::ofstream jf(json_path);
    if (!jf) {
        fprintf(stderr, "error: cannot open %s\n", json_path.c_str());
        return 1;
    }

    jf << "{\n";
    std::string model_name = model_path;
    size_t slash = model_path.find_last_of("/\\");
    if (slash != std::string::npos) model_name = model_path.substr(slash + 1);
    jf << "  \"prompt\": \"" << json_escape(prompt) << "\",\n";
    jf << "  \"model\": \"" << json_escape(model_name) << "\",\n";
    jf << "  \"tokenizer\": {\"add_special\": false, \"parse_special\": true},\n";
    jf << "  \"settings\": {\n";
    jf << "    \"n_ctx\": " << n_ctx << ",\n";
    jf << "    \"n_batch\": " << n_batch << ",\n";
    jf << "    \"n_ubatch\": " << n_batch << ",\n";
    jf << "    \"n_threads\": " << n_threads << ",\n";
    jf << "    \"n_threads_batch\": " << n_threads << ",\n";
    jf << "    \"n_gpu_layers\": " << n_gpu_layers << ",\n";
    jf << "    \"flash_attn_type\": \"" << llama_flash_attn_type_name(cparams.flash_attn_type) << "\",\n";
    jf << "    \"type_k\": \"" << ggml_type_name_fallback(cparams.type_k) << "\",\n";
    jf << "    \"type_v\": \"" << ggml_type_name_fallback(cparams.type_v) << "\",\n";
    jf << "    \"offload_kqv\": false,\n";
    jf << "    \"op_offload\": false,\n";
    jf << "    \"load_mtp\": false,\n";
    jf << "    \"seq_prefill\": " << (seq_prefill ? "true" : "false") << ",\n";
    jf << "    \"n_vocab\": " << n_vocab << "\n";
    jf << "  },\n";
    jf << "  \"prompt_ids\": [";
    for (size_t i = 0; i < prompt_tokens.size(); i++) {
        if (i) jf << ", ";
        jf << prompt_tokens[i];
    }
    jf << "],\n";
    jf << "  \"n_steps\": " << n_steps << ",\n";
    jf << "  \"greedy_ids\": [";
    for (size_t i = 0; i < greedy_ids.size(); i++) {
        if (i) jf << ", ";
        jf << greedy_ids[i];
    }
    jf << "],\n";
    jf << "  \"first_logits_file\": \"" << json_escape(out_prefix + ".logits.f32") << "\",\n";
    jf << "  \"steps\": [\n";
    for (size_t i = 0; i < steps.size(); i++) {
        const auto & st = steps[i];
        jf << "    {\"step\": " << st.step
           << ", \"argmax\": " << st.argmax
           << ", \"max_logit\": " << st.max_logit
           << ", \"ms\": " << st.ms
           << ", \"top\": [";
        for (size_t j = 0; j < st.top.items.size(); j++) {
            if (j) jf << ", ";
            jf << "{\"id\": " << st.top.items[j].second << ", \"logit\": " << st.top.items[j].first << "}";
        }
        jf << "]}";
        if (i + 1 < steps.size()) jf << ",";
        jf << "\n";
    }
    jf << "  ],\n";
    jf << "  \"timings_ms\": {\"load\": " << load_ms
       << ", \"prefill\": " << prefill_ms
       << ", \"decode_total\": " << [&]() { double s = 0; for (double d : decode_ms) s += d; return s; }()
       << ", \"total\": " << total_ms << "}\n";
    jf << "}\n";
    jf.close();

    fprintf(stderr, "wrote %s and %s.logits.f32 (%d floats)\n", json_path.c_str(), out_prefix.c_str(), n_vocab);
    fprintf(stderr, "prefill %.1f ms, decode %zu steps total %.1f ms\n", prefill_ms, decode_ms.size(),
            [&]() { double s = 0; for (double d : decode_ms) s += d; return s; }());

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
