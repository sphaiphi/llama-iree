// C ABI implementation (runtime/include/llama-iree.h). Nothing here throws:
// every failure becomes -1 plus a message through the err / last_error paths.
#include "llama-iree.h"

#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <algorithm>
#include <cstdlib>

#include "batch_split.h"
#include "config.h"
#include "eval.h"
#include "kv_pages.h"
#include "log.h"
#include "session.h"

// The header declares `typedef struct llama_iree_ctx llama_iree_ctx;` (an
// incomplete opaque type). Inside this translation unit we complete it, so
// every C ABI entry point can use the concrete type directly with no casts.
// This must live at global scope to match the header's declaration.
struct llama_iree_ctx {
    llama_iree::ModelConfig cfg;
    llama_iree::Session session;
    llama_iree::Eval eval;
    llama_iree::KvPages kv;
    std::string last_error;
    int kv_type = LLAMA_IREE_KV_TYPE_F16;
    int32_t max_ctx = 0;
};

namespace llama_iree {
namespace {

// Default KV pool sizing: enough pages for max_ctx per sequence, 64-token
// pages, 8 sequence slots. Overridden by nothing yet; see docs/architecture.md.
constexpr int32_t kDefaultPageSize = 64;
constexpr int32_t kDefaultSeqSlots = 8;

}  // namespace

extern "C" {

int llama_iree_abi_version(void) { return LLAMA_IREE_ABI_VERSION; }

llama_iree_ctx *llama_iree_init(const char *config_path,
                                const char *module_path,
                                const char *weights_path,
                                const char *device,
                                int n_threads,
                                int kv_type,
                                int max_ctx,
                                llama_iree_log_fn log,
                                void *log_user,
                                char **err) {
    if (err != nullptr) {
        *err = nullptr;
    }
    log_set_sink(log, log_user);

    auto *ctx = new (std::nothrow) llama_iree_ctx();
    if (ctx == nullptr) {
        if (err != nullptr) {
            *err = strdup("llama_iree_init: out of memory");
        }
        return nullptr;
    }

    SessionOptions opts;
    opts.config_path = config_path != nullptr ? config_path : "";
    opts.module_path = module_path != nullptr ? module_path : "";
    opts.weights_path = weights_path != nullptr ? weights_path : "";
    opts.device = device != nullptr ? device : "local-task";
    (void)n_threads;  // IREE task config comes from the device flags for now.

    if (opts.config_path.empty() && opts.module_path.empty()) {
        delete ctx;
        if (err != nullptr) {
            *err = strdup("llama_iree_init: config_path or module_path is required");
        }
        return nullptr;
    }

    // When only explicit paths are given, a minimal in-memory config lets the
    // session boot; geometry checks are skipped in that mode.
    std::string synthetic;
    if (opts.config_path.empty()) {
        synthetic = std::string("{\"schema_version\": ") +
                    std::to_string(LLAMA_IREE_SCHEMA_VERSION) +
                    ", \"model\": {\"architecture\": \"llama\", \"n_layer\": 1, "
                    "\"n_head\": 1, \"n_kv_head\": 1, \"head_dim\": 1, "
                    "\"hidden_dim\": 1, \"intermediate_dim\": 1, \"n_vocab\": 1, "
                    "\"rope_theta\": 10000.0}, "
                    "\"kv\": {\"max_ctx\": 1, \"page_size\": 1, \"kv_type\": \"f16\"}, "
                    "\"compile\": {\"target\": \"llvm-cpu\", \"compiler_version\": \""
                    LLAMA_IREE_IREE_RELEASE "\"}, "
                    "\"functions\": {\"prefill\": [], \"decode\": [\"decode_bs1\"]}, "
                    "\"params\": {}}";
        if (!config_parse(synthetic, &ctx->cfg, &ctx->last_error)) {
            if (err != nullptr) {
                *err = strdup(ctx->last_error.c_str());
            }
            delete ctx;
            return nullptr;
        }
    }

    if (!ctx->session.init(opts, &ctx->last_error)) {
        if (err != nullptr) {
            *err = strdup(ctx->last_error.c_str());
        }
        delete ctx;
        return nullptr;
    }
    // The session owns the parsed config; keep the ctx copy in sync so the
    // C ABI entry points (n_vocab, eval's bucket options, ...) see it.
    ctx->cfg = ctx->session.config();
    ctx->eval.attach(&ctx->session);

    ctx->kv_type = kv_type;
    ctx->max_ctx = max_ctx > 0 ? max_ctx : ctx->cfg.max_ctx();
    const int32_t page_size = kDefaultPageSize;
    const int32_t n_pages =
        std::max<int32_t>(1, (ctx->max_ctx + page_size - 1) / page_size) *
        kDefaultSeqSlots;
    if (!ctx->kv.init(n_pages, page_size)) {
        ctx->last_error = "llama_iree_init: cannot size the KV page pool";
        if (err != nullptr) {
            *err = strdup(ctx->last_error.c_str());
        }
        delete ctx;
        return nullptr;
    }

    log_info("llama_iree: ready (device=" + opts.device + ")");
    return ctx;
}

void llama_iree_free(llama_iree_ctx *ctx) { delete ctx; }

const char *llama_iree_last_error(llama_iree_ctx *ctx) {
    return ctx == nullptr ? "" : ctx->last_error.c_str();
}

int32_t llama_iree_n_vocab(const llama_iree_ctx *ctx) {
    return ctx == nullptr ? 0 : ctx->cfg.n_vocab();
}

int32_t llama_iree_n_embd(const llama_iree_ctx *ctx) {
    return ctx == nullptr ? 0 : ctx->cfg.hidden_dim();
}

int32_t llama_iree_max_ctx(const llama_iree_ctx *ctx) {
    return ctx == nullptr ? 0 : ctx->max_ctx;
}

int32_t llama_iree_max_decode_bs(const llama_iree_ctx *ctx) {
    return ctx == nullptr ? 0 : ctx->eval.max_decode_bs();
}

int llama_iree_has_prefill(const llama_iree_ctx *ctx) {
    return ctx != nullptr && ctx->cfg.has_prefill() ? 1 : 0;
}

int llama_iree_kv_reserve(llama_iree_ctx *ctx, int32_t seq_id,
                          int32_t pos0, int32_t n) {
    if (ctx == nullptr) {
        return -1;
    }
    std::vector<int32_t> pages;
    if (!ctx->kv.seq_rm(seq_id, pos0 + n, &pages)) {
        ctx->last_error = "llama_iree_kv_reserve: page pool exhausted";
        return -1;
    }
    return 0;
}

int llama_iree_kv_copy(llama_iree_ctx *ctx, int32_t seq_id,
                       int32_t dst, int32_t src, int32_t n) {
    (void)ctx;
    (void)seq_id;
    (void)dst;
    (void)src;
    (void)n;
    // Context shift does not exist yet (AGENTS.md 9): refuse, do not fake it.
    return -1;
}

int llama_iree_kv_clear(llama_iree_ctx *ctx, int32_t seq_id) {
    if (ctx == nullptr) {
        return -1;
    }
    ctx->kv.clear();  // coarse: per-seq release lands with the state API
    (void)seq_id;
    return 0;
}

int llama_iree_kv_reset(llama_iree_ctx *ctx) {
    if (ctx == nullptr) {
        return -1;
    }
    ctx->kv.clear();
    return 0;
}

int llama_iree_eval(llama_iree_ctx *ctx, llama_iree_batch_t *batch) {
    if (ctx == nullptr || batch == nullptr) {
        return -1;
    }
    if (batch->seqs == nullptr || batch->n_seqs == 0) {
        ctx->last_error = "llama_iree_eval: empty batch";
        return -1;
    }

    // 1. Split the mixed batch into prefill + decode calls.
    std::vector<int32_t> kinds(batch->n_seqs);
    std::vector<int32_t> ntok(batch->n_seqs);
    for (size_t i = 0; i < batch->n_seqs; ++i) {
        const llama_iree_seq_t &s = batch->seqs[i];
        kinds[i] = s.n_extend > 1 ? static_cast<int32_t>(RowKind::kPrefill)
                                  : static_cast<int32_t>(RowKind::kDecode);
        ntok[i] = s.n_extend;
    }
    // The config exposes the parsed buckets; do not re-parse the names here
    // ("decode_bs1".substr(10) is empty -- the "_bs" prefix differs in length).
    BatchSplitOptions sopts;
    sopts.prefill_bs = ctx->cfg.prefill_bs();
    sopts.decode_bs = ctx->cfg.decode_bs();
    std::string err;
    SplitPlan plan = split_batch(kinds, ntok, static_cast<int32_t>(batch->n_seqs),
                                 sopts, &err);
    if (!err.empty()) {
        ctx->last_error = err;
        return -1;
    }

    // 2. One logits buffer, filled per call in the caller's batch order.
    const int32_t n_vocab = ctx->cfg.n_vocab();
    std::vector<float> flat(static_cast<size_t>(batch->n_seqs) * n_vocab, 0.0f);

    for (const SplitCall &call : plan.calls) {
        std::vector<int32_t> tokens;
        std::vector<int32_t> positions;
        std::vector<int32_t> slots;
        tokens.reserve(static_cast<size_t>(call.batch_size) *
                       static_cast<size_t>(call.token_count));
        positions.reserve(static_cast<size_t>(call.token_count));
        for (int32_t r : call.rows) {
            const llama_iree_seq_t &s = batch->seqs[static_cast<size_t>(r)];
            for (int32_t t = 0; t < s.n_extend; ++t) {
                tokens.push_back(s.tokens[t]);
            }
        }
        for (size_t r = 0; r < call.rows.size(); ++r) {
            const llama_iree_seq_t &s = batch->seqs[static_cast<size_t>(call.rows[r])];
            for (int32_t t = 0; t < s.n_extend; ++t) {
                positions.push_back(s.pos0 + t);
            }
            slots.push_back(call.pos0[r]);  // page-table row (dense slot base)
        }

        StepResult result =
            call.kind == RowKind::kPrefill
                ? ctx->eval.prefill(tokens.data(), positions.data(), slots.data(),
                                    static_cast<int32_t>(call.rows.size()),
                                    call.token_count)
                : ctx->eval.decode(tokens.data(), positions.data(), slots.data(),
                                   static_cast<int32_t>(call.rows.size()));
        if (!result.error.empty()) {
            ctx->last_error = result.error;
            return -1;
        }
        if (result.logits.size() < call.rows.size()) {
            ctx->last_error = "llama_iree_eval: the module returned too few rows";
            return -1;
        }
        for (size_t i = 0; i < call.rows.size(); ++i) {
            const Logits &row = result.logits[i];
            float *dst = flat.data() +
                         static_cast<size_t>(call.rows[i]) * n_vocab;
            const size_t n = std::min<size_t>(
                static_cast<size_t>(row.n_vocab), static_cast<size_t>(n_vocab));
            std::memcpy(dst, row.data, n * sizeof(float));
        }
        for (auto &l : result.logits) {
            Eval::free_logits(&l);
        }
    }

    // 3. Hand the logits back in the header's layout. The data is owned by
    // the runtime (one allocation for the whole batch, row-major); the caller
    // must not free it and must not use it after the next eval on this ctx.
    // (Pointing into |flat| would dangle the moment this function returns.)
    float *flat_copy = new float[static_cast<size_t>(batch->n_seqs) * n_vocab];
    std::memcpy(flat_copy, flat.data(),
                static_cast<size_t>(batch->n_seqs) * n_vocab * sizeof(float));
    batch->logits = batch->logits != nullptr
                        ? batch->logits
                        : new llama_iree_logits_t[batch->n_seqs];
    for (size_t i = 0; i < batch->n_seqs; ++i) {
        batch->logits[i].data = flat_copy + i * n_vocab;
        batch->logits[i].n_vocab = n_vocab;
    }
    return 0;
}

int llama_iree_eval_with_states(llama_iree_ctx *ctx, llama_iree_batch_t *batch,
                                float **out_states) {
    (void)ctx;
    (void)batch;
    (void)out_states;
    if (ctx != nullptr) {
        ctx->last_error = "llama_iree_eval_with_states: hidden states are not "
                          "exported yet";
    }
    return -1;
}

void llama_iree_free_states(float *states) { delete[] states; }

char *llama_iree_list_devices(char **err) {
    if (err != nullptr) {
        *err = nullptr;
    }
    const std::vector<std::string> drivers = Session::list_drivers();
    std::string out;
    for (const std::string &d : drivers) {
        out += d;
        out += "\n";
    }
    return out.empty() ? nullptr : strdup(out.c_str());
}

void llama_iree_free_str(char *s) { std::free(s); }

}  // extern "C"

}  // namespace llama_iree