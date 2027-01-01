// Invoke prefill_bsN / decode_bsN and gather logits.
//
// Tensor layout convention (AGENTS.md 6): ggml is innermost-first, MLIR is
// outermost-first. Everything crossing this boundary is converted here and
// nowhere else.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "config.h"
#include "session.h"

namespace llama_iree {

// One decoded token's logits, owned by the caller through free_logits().
struct Logits {
    float* data = nullptr;   // n_vocab floats
    int32_t n_vocab = 0;
};

// A prefill or decode step. |rows| is the bucket-padded batch size the module
// was called with; only the first |n_rows| rows are meaningful.
struct StepResult {
    std::vector<Logits> logits;  // one per real row, in batch order
    std::string error;
};

class Eval {
public:
    Eval() = default;
    ~Eval();
    Eval(const Eval&) = delete;
    Eval& operator=(const Eval&) = delete;

    void attach(Session* session) { session_ = session; }

    // Runs one prefill at the smallest bucket >= n_rows.
    // inputs: token ids [n_rows, n_tokens], pos [n_tokens] (shared),
    //         slot  [n_rows] (page-table row per batch entry).
    StepResult prefill(const int32_t* tokens, const int32_t* positions,
                       const int32_t* slots, int32_t n_rows, int32_t n_tokens);

    // Runs one decode step: one new token per row, all rows advance by 1.
    StepResult decode(const int32_t* tokens, const int32_t* positions,
                      const int32_t* slots, int32_t n_rows);

    // Largest decode bucket available, or 0.
    int32_t max_decode_bs() const;
    // Smallest exported prefill bucket >= n, or 0 when none exists.
    int32_t prefill_bucket(int32_t n) const;

    static void free_logits(Logits* l);

    // True when the module's prefill/decode functions take exactly
    // (ids, position_ids) tensor references and return logits -- i.e. a
    // cache-less module (KV handled inside the graph, full recompute).
    // Such modules need the i64 [bs, S] call shape instead of the default
    // (tokens i32 [bs,S], positions i32 [S], slots i32 [bs]) shape.
    bool uses_cache_signature() const;

private:
    Session* session_ = nullptr;
};

}  // namespace llama_iree