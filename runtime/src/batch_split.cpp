#include "batch_split.h"

#include <algorithm>

namespace llama_iree {

int32_t pick_batch_size(const std::vector<int32_t>& sizes, int32_t n) {
    int32_t best = -1;
    for (int32_t s : sizes) {
        if (s >= n && (best < 0 || s < best)) {
            best = s;
        }
    }
    return best;
}

std::vector<std::pair<int32_t, int32_t>> chunk_prompt(int32_t n_tokens,
                                                      int32_t max_len) {
    std::vector<std::pair<int32_t, int32_t>> out;
    if (n_tokens <= 0) {
        return out;
    }
    const int32_t step = max_len > 0 ? max_len : 1;
    for (int32_t off = 0; off < n_tokens; off += step) {
        const int32_t n = std::min(step, n_tokens - off);
        out.emplace_back(off, n);
    }
    return out;
}

namespace {

// Emits decode calls. Every decode in the batch is served, but never more than
// one bucket's worth per call: decodes are grouped into as few calls as the
// exported buckets allow, largest bucket first (AGENTS.md 6 -- the server mixes
// prefill and decode in one llama_decode, so this must stay cheap).
void emit_decode_calls(SplitPlan* plan,
                       const std::vector<int32_t>& decode_indices,
                       const BatchSplitOptions& options, std::string* err) {
    const int32_t count = static_cast<int32_t>(decode_indices.size());
    if (pick_batch_size(options.decode_bs, count) < 0 &&
        options.decode_bs.empty()) {
        *err = "batch: no exported decode_bs";
        return;
    }
    if (options.decode_bs.empty() ||
        options.decode_bs.back() < 1) {
        *err = "batch: no usable decode bucket";
        return;
    }
    if (pick_batch_size(options.decode_bs, 1) < 0) {
        *err = "batch: no exported decode_bs covers a single decode";
        return;
    }

    // Ascending buckets, used largest-first.
    std::vector<int32_t> buckets = options.decode_bs;
    std::sort(buckets.begin(), buckets.end());

    int32_t emitted = 0;
    while (emitted < count) {
        const int32_t remaining = count - emitted;
        const int32_t bs = pick_batch_size(options.decode_bs, remaining);
        if (bs < 0) {
            *err = "batch: " + std::to_string(remaining) +
                   " concurrent decodes but the largest exported decode_bs is " +
                   std::to_string(buckets.back());
            plan->calls.clear();
            return;
        }
        SplitCall call;
        call.kind = RowKind::kDecode;
        call.batch_size = bs;
        call.token_count = 1;
        for (int32_t i = 0; i < bs && emitted + i < count; ++i) {
            const int32_t row = decode_indices[static_cast<size_t>(emitted + i)];
            call.rows.push_back(row);
            call.pos0.push_back(0);
            call.out_row.push_back(i);
        }
        call.recompute_order();
        plan->calls.push_back(std::move(call));
        emitted += bs;
    }
}

void emit_prefill_calls(SplitPlan* plan, const std::vector<int32_t>& kinds,
                        const std::vector<int32_t>& n_tokens,
                        const std::vector<int32_t>& prefill_indices,
                        const BatchSplitOptions& options, std::string* err) {
    if (prefill_indices.empty()) {
        return;
    }

    // Group rows by equal prompt length: rows of different lengths never share
    // a call, because a shared call would have to run every row at the longest
    // prompt. Sorting is stable, so equal lengths keep their batch order; the
    // plan must still cover every row exactly once and |rows| carries the
    // original batch indices so the caller can map back.
    std::vector<int32_t> order = prefill_indices;
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return n_tokens[static_cast<size_t>(a)] <
               n_tokens[static_cast<size_t>(b)];
    });

    const bool can_pad = !options.prefill_bs.empty();
    if (!can_pad) {
        // A prefill row with no exported prefill bucket cannot be served.
        if (err != nullptr) {
            *err = "batch: prefill rows but no exported prefill_bs";
        }
        plan->calls.clear();
        return;
    }

    size_t start = 0;
    while (start < order.size()) {
        // One call per equal-length run, chunked into exported buckets.
        size_t run_end = start + 1;
        while (run_end < order.size() &&
               n_tokens[static_cast<size_t>(order[run_end])] ==
                   n_tokens[static_cast<size_t>(order[start])]) {
            ++run_end;
        }
        const int32_t run = static_cast<int32_t>(run_end - start);
        const int32_t max_bucket = options.prefill_bs.back();

        int32_t take = 0;
        for (int32_t b : options.prefill_bs) {
            if (b <= run && b > take) {
                take = b;
            }
        }
        // With padding on, a run smaller than the biggest bucket is one call:
        // a 2-row run with buckets {1, 4} pads 2 -> 4 instead of splitting
        // 1 + 1. A 6-row run is 4 + 2, the trailing 2 padded to 4 as well.
        if (options.pad_prefill && run < max_bucket) {
            take = run;
        }
        if (take == 0) {
            take = run;  // run smaller than the smallest bucket
        }

        for (int32_t off = 0; off < run; off += take) {
            const int32_t real = std::min(take, run - off);
            int32_t max_len = 1;
            for (int32_t i = 0; i < real; ++i) {
                max_len = std::max(
                    max_len,
                    n_tokens[static_cast<size_t>(order[start + off + i])]);
            }

            SplitCall call;
            call.kind = RowKind::kPrefill;
            // Padded width: the next exported bucket above |real| (padding a
            // call costs less than an extra call); exact width with
            // pad_prefill off. |rows| lists only the real rows; the caller
            // pads the rest.
            int32_t width = real;
            if (options.pad_prefill) {
                for (int32_t b : options.prefill_bs) {
                    if (b > real && (width == real || b < width)) {
                        width = b;
                    }
                }
            }
            call.batch_size = width;
            call.token_count = max_len;
            call.max_n_tokens = max_len;
            for (int32_t i = 0; i < real; ++i) {
                const int32_t idx = order[start + off + i];
                call.rows.push_back(idx);
                call.pos0.push_back(0);
                call.out_row.push_back(i);
            }
            call.recompute_order();
            plan->calls.push_back(std::move(call));
        }
        start = run_end;
    }
}

}  // namespace

SplitPlan split_batch(const std::vector<int32_t>& kinds,
                      const std::vector<int32_t>& n_tokens, int32_t n_rows,
                      const BatchSplitOptions& options, std::string* err) {
    SplitPlan plan;
    if (err != nullptr) {
        err->clear();
    }
    if (n_rows < 0 || (n_rows > 0 && kinds.empty())) {
        if (err != nullptr) {
            *err = "batch: n_rows disagrees with kinds.size()";
        }
        return plan;
    }
    if (static_cast<int32_t>(kinds.size()) != n_rows) {
        if (err != nullptr) {
            *err = "batch: kinds and n_rows disagree";
        }
        return plan;
    }
    if (static_cast<int32_t>(n_tokens.size()) != n_rows) {
        if (err != nullptr) {
            *err = "batch: n_tokens and n_rows disagree";
        }
        return plan;
    }
    if (n_rows == 0) {
        return plan;  // empty batch: nothing to do, not an error.
    }
    if (options.decode_bs.empty()) {
        if (err != nullptr) {
            *err = "batch: no exported decode_bs";
        }
        return plan;
    }

    std::vector<int32_t> prefill_indices;
    std::vector<int32_t> decode_indices;
    for (int32_t i = 0; i < n_rows; ++i) {
        const RowKind kind = kinds[static_cast<size_t>(i)] ==
                                     static_cast<int32_t>(RowKind::kPrefill)
                                 ? RowKind::kPrefill
                                 : RowKind::kDecode;
        if (kind == RowKind::kPrefill) {
            prefill_indices.push_back(i);
        } else {
            decode_indices.push_back(i);
        }
    }

    // Prefill first, then decodes: the test and the runtime both expect the
    // prompt call(s) to lead. Decodes are all the same shape, so they group
    // into as few bucket-padded calls as the exported sizes allow.
    emit_prefill_calls(&plan, kinds, n_tokens, prefill_indices, options, err);
    if (err != nullptr && !err->empty()) {
        plan.calls.clear();
        return plan;
    }
    if (!decode_indices.empty()) {
        emit_decode_calls(&plan, decode_indices, options, err);
        if (err != nullptr && !err->empty()) {
            plan.calls.clear();
            return plan;
        }
    }
    return plan;
}

}  // namespace llama_iree