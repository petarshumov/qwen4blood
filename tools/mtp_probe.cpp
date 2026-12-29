#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static void dump_f32(const std::string & path, const float * p, size_t n) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(p), (std::streamsize) (n * sizeof(float)));
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompt = "The capital of France is";
    std::string out_prefix = "mtp_prompt";
    int n_threads = 16;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need = [&](const char * name) -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", name); exit(2); }
            return argv[++i];
        };
        if (a == "-m" || a == "--model") model_path = need("--model");
        else if (a == "-p" || a == "--prompt") prompt = need("--prompt");
        else if (a == "-o" || a == "--out") out_prefix = need("--out");
        else if (a == "--threads") n_threads = std::stoi(need("--threads"));
        else { fprintf(stderr, "usage: %s -m MODEL [-p PROMPT] [-o OUT_PREFIX] [--threads N]\n", argv[0]); return 2; }
    }
    if (model_path.empty()) { fprintf(stderr, "error: -m required\n"); return 2; }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.load_mtp = true;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "error: model load failed\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const uint32_t n_embd_nextn = (uint32_t) llama_model_n_embd_nextn(model);
    fprintf(stderr, "n_vocab=%d n_embd_nextn=%u n_layer_nextn=%d\n", n_vocab, n_embd_nextn, (int) llama_model_n_layer_nextn(model));

    std::vector<llama_token> toks;
    {
        int32_t n = -llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), nullptr, 0, false, true);
        toks.resize((size_t) n);
        llama_tokenize(vocab, prompt.c_str(), (int32_t) prompt.size(), toks.data(), n, false, true);
        fprintf(stderr, "prompt tokens:");
        for (auto t : toks) fprintf(stderr, " %d", (int) t);
        fprintf(stderr, "\n");
    }

    auto base_cparams = [&]() {
        llama_context_params c = llama_context_default_params();
        c.n_ctx = 256;
        c.n_batch = 32;
        c.n_ubatch = 32;
        c.n_threads = n_threads;
        c.n_threads_batch = n_threads;
        c.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        c.type_k = GGML_TYPE_F32;
        c.type_v = GGML_TYPE_F32;
        c.offload_kqv = false;
        c.op_offload = false;
        return c;
    };

    llama_context_params c_tgt = base_cparams();
    llama_context * ctx_tgt = llama_init_from_model(model, c_tgt);
    if (!ctx_tgt) { fprintf(stderr, "error: tgt ctx\n"); return 1; }
    llama_set_embeddings_nextn(ctx_tgt, true, false);

    llama_context_params c_dft = base_cparams();
    c_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    c_dft.ctx_other = ctx_tgt;
    llama_context * ctx_dft = llama_init_from_model(model, c_dft);
    if (!ctx_dft) { fprintf(stderr, "error: dft ctx\n"); return 1; }
    llama_set_embeddings_nextn(ctx_dft, true, true);

    llama_batch_ext * bt = llama_batch_ext_init(ctx_tgt);
    llama_batch_ext * bd = llama_batch_ext_init(ctx_dft);

    auto run_target = [&](llama_token t, llama_pos pos) -> int32_t {
        llama_batch_ext_clear(bt);
        int32_t idx = llama_batch_ext_add_token(bt, 0, t);
        if (idx < 0) return idx;
        if (!llama_batch_ext_set_pos(bt, idx, &pos)) return -1;
        if (!llama_batch_ext_set_output_logits(bt, idx, true)) return -2;
        return llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, bt);
    };

    std::vector<std::vector<float>> h_rows(toks.size(), std::vector<float>(n_embd_nextn, 0.0f));
    for (size_t i = 0; i < toks.size(); i++) {
        int rc = run_target(toks[i], (llama_pos) i);
        if (rc != 0) { fprintf(stderr, "target step %zu failed rc=%d\n", i, rc); return 1; }
        float * h = llama_get_embeddings_nextn_ith(ctx_tgt, 0);
        if (!h) { fprintf(stderr, "no h_nextn at %zu\n", i); return 1; }
        std::memcpy(h_rows[i].data(), h, n_embd_nextn * sizeof(float));
    }
    const float * logits_t = llama_get_logits_ith(ctx_tgt, -1);
    int32_t first_tok = 0;
    for (int32_t v = 1; v < n_vocab; v++) if (logits_t[v] > logits_t[first_tok]) first_tok = v;
    fprintf(stderr, "target greedy first token: %d\n", (int) first_tok);

    auto run_draft = [&](llama_token t, llama_pos pos, const float * h) -> int32_t {
        llama_batch_ext_clear(bd);
        int32_t idx = llama_batch_ext_add_token(bd, 0, t);
        if (idx < 0) return idx;
        if (!llama_batch_ext_set_pos(bd, idx, &pos)) return -1;
        if (!llama_batch_ext_set_output_logits(bd, idx, true)) return -2;
        llama_embd embd;
        embd.data = h;
        embd.n_rows = 1;
        embd.n_embd = n_embd_nextn;
        if (!llama_batch_ext_set_embd_state(bd, idx, embd)) return -3;
        return llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, bd);
    };

    std::vector<float> zeros(n_embd_nextn, 0.0f);
    for (size_t i = 0; i < toks.size(); i++) {
        const float * h = i == 0 ? zeros.data() : h_rows[i - 1].data();
        int rc = run_draft(toks[i], (llama_pos) i, h);
        if (rc != 0) { fprintf(stderr, "draft prefill step %zu failed rc=%d\n", i, rc); return 1; }
    }

    int pos0 = (int) toks.size();
    int rc = run_draft((llama_token) first_tok, pos0, h_rows.back().data());
    if (rc != 0) { fprintf(stderr, "draft step 0 failed rc=%d\n", rc); return 1; }
    const float * dl = llama_get_logits_ith(ctx_dft, -1);
    if (!dl) { fprintf(stderr, "no draft logits\n"); return 1; }
    std::vector<float> logits0(dl, dl + n_vocab);
    dump_f32(out_prefix + ".logits.f32", logits0.data(), (size_t) n_vocab);
    dump_f32(out_prefix + ".h.f32", h_rows.back().data(), n_embd_nextn);

    std::vector<std::pair<float, int32_t>> top;
    for (int32_t v = 0; v < n_vocab; v++) top.push_back({logits0[v], v});
    std::partial_sort(top.begin(), top.begin() + 10, top.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
    fprintf(stderr, "draft step 0 top10:");
    for (int k = 0; k < 10; k++) fprintf(stderr, " %d(%.3f)", (int) top[k].second, top[k].first);
    fprintf(stderr, "\n");

    float * mh = llama_get_embeddings_nextn_ith(ctx_dft, 0);
    if (!mh) { fprintf(stderr, "no draft h_nextn\n"); return 1; }
    std::vector<float> mtp_h(mh, mh + n_embd_nextn);
    dump_f32(out_prefix + ".mtph.f32", mtp_h.data(), n_embd_nextn);

    llama_token draft0 = (llama_token) top[0].second;
    rc = run_draft(draft0, pos0 + 1, mtp_h.data());
    if (rc != 0) { fprintf(stderr, "draft step 1 failed rc=%d\n", rc); return 1; }
    const float * dl2 = llama_get_logits_ith(ctx_dft, -1);
    if (!dl2) { fprintf(stderr, "no draft logits 2\n"); return 1; }
    dump_f32(out_prefix + ".logits2.f32", dl2, (size_t) n_vocab);
    std::vector<std::pair<float, int32_t>> top2;
    for (int32_t v = 0; v < n_vocab; v++) top2.push_back({dl2[v], v});
    std::partial_sort(top2.begin(), top2.begin() + 10, top2.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
    fprintf(stderr, "draft step 1 top10:");
    for (int k = 0; k < 10; k++) fprintf(stderr, " %d(%.3f)", (int) top2[k].second, top2[k].first);
    fprintf(stderr, "\n");

    llama_batch_ext_free(bt);
    llama_batch_ext_free(bd);
    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
