// Mixed batch -> prefill + decode calls.
//
// llama.cpp's server puts a prompt chunk and several single-token decodes into
// one llama_decode call. The exported module has separate prefill_bsN and
// decode_bsN functions, so the batch must be split, each group padded up to an
// exported batch size, invoked, and the logits written back in the caller's
// original order.
//
// No IREE here: this is pure index arithmetic, unit-tested by
// tests/runtime/test-batch-split.cpp.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace llama_iree {

// One row of the incoming batch.
enum class RowKind : int32_t { kPrefill = 0, kDecode = 1 };

struct BatchSplitOptions {
    std::vector<int32_t> prefill_bs;  // ascending, may be empty
    std::vector<int32_t> decode_bs;   // ascending, at least one entry
    // Pad a prefill group up to the next exported batch size even when a
    // single-row call would do. Off by default: padding costs compute.
    bool pad_prefill = true;
    // Longest prompt one prefill call may carry. Longer prompts are the
    // caller's problem (chunk_prompt below splits them first).
    int32_t max_prefill_len = 512;
};

// One exported function call: a bucket of padded rows.
struct SplitCall {
    RowKind kind = RowKind::kDecode;
    int32_t batch_size = 0;    // padded width (an exported bs)
    int32_t token_count = 1;   // tokens per row fed to the module
    int32_t max_n_tokens = 0;  // longest real prompt in this call (prefill)
    // Row indices into the caller's batch, in the order they appear in the
    // padded batch. Padding rows are NOT listed; the caller fills them.
    std::vector<int32_t> rows;
    // Per real row: position window [pos0, pos0 + n_tokens) and where the row's
    // logits land in the padded [bs, n_vocab] output.
    std::vector<int32_t> pos0;
    std::vector<int32_t> out_row;
    // Comma-joined |rows|, for tests and logs.
    std::string order;

    void recompute_order() {
        order.clear();
        for (size_t i = 0; i < rows.size(); ++i) {
            if (i != 0) {
                order += ",";
            }
            order += std::to_string(rows[i]);
        }
    }
};

struct SplitPlan {
    std::vector<SplitCall> calls;
};

// Splits |kinds| (with |n_tokens[i]| tokens to process for row i) into calls.
// Returns an empty plan and sets *err when a batch cannot be served (e.g. a
// decode count above the largest exported decode_bs, or vector sizes that do
// not agree).
SplitPlan split_batch(const std::vector<int32_t>& kinds,
                      const std::vector<int32_t>& n_tokens, int32_t n_rows,
                      const BatchSplitOptions& options, std::string* err);

// Picks the smallest exported batch size >= |n|, or -1 when none fits.
int32_t pick_batch_size(const std::vector<int32_t>& sizes, int32_t n);

// Splits a prompt longer than max_len into consecutive (offset, length)
// chunks that each fit. The caller invokes them in order with growing pos0.
std::vector<std::pair<int32_t, int32_t>> chunk_prompt(int32_t n_tokens,
                                                      int32_t max_len);

}  // namespace llama_iree