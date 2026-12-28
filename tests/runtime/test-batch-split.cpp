// Mixed batch -> prefill + decode calls, and bucket padding.
#include <string>
#include <vector>

#include "batch_split.h"
#include "test_util.h"

using llama_iree::BatchSplitOptions;
using llama_iree::RowKind;
using llama_iree::split_batch;

namespace {

BatchSplitOptions opts() {
    BatchSplitOptions o;
    o.prefill_bs = {1, 4};
    o.decode_bs = {1, 2, 4};
    return o;
}

std::string kinds(const std::vector<RowKind>& rows) {
    std::string s;
    for (const RowKind k : rows) {
        s += (k == RowKind::kPrefill ? 'p' : 'd');
    }
    return s;
}

// split_batch takes kinds as plain int32_t; this keeps the test readable.
int32_t K(RowKind k) { return static_cast<int32_t>(k); }

}  // namespace

int main() {
    BatchSplitOptions o = opts();
    std::string err;

    // --- empty batch -------------------------------------------------------
    {
        auto plan = split_batch({}, {}, 0, o, &err);
        CHECK(plan.calls.empty());
        CHECK(err.empty());
    }

    // --- pure decode, fits one bucket --------------------------------------
    {
        std::vector<int32_t> rows = {K(RowKind::kDecode), K(RowKind::kDecode)};
        auto plan = split_batch(rows, {0, 1}, 2, o, &err);
        CHECK_EQ(err.empty(), 1);
        CHECK_EQ(plan.calls.size(), 1u);
        CHECK_EQ(plan.calls[0].kind, RowKind::kDecode);
        CHECK_EQ(plan.calls[0].batch_size, 2);
        CHECK_EQ(plan.calls[0].token_count, 1);
        CHECK_EQ(plan.calls[0].order, std::string("0,1"));
    }

    // --- pure decode, pads up to the next bucket ---------------------------
    {
        std::vector<int32_t> rows = {K(RowKind::kDecode), K(RowKind::kDecode),
                                     K(RowKind::kDecode)};
        auto plan = split_batch(rows, {0, 1, 2}, 3, o, &err);
        CHECK_EQ(plan.calls.size(), 1u);
        CHECK_EQ(plan.calls[0].batch_size, 4);  // padded from 3
        CHECK_EQ(plan.calls[0].order, std::string("0,1,2"));
    }

    // --- mixed batch is split into a prefill call then decode calls --------
    {
        std::vector<int32_t> rows = {K(RowKind::kPrefill), K(RowKind::kPrefill),
                                     K(RowKind::kDecode), K(RowKind::kDecode)};
        std::vector<int32_t> ntok = {5, 3, 1, 1};
        auto plan = split_batch(rows, ntok, 4, o, &err);
        CHECK_EQ(err.empty(), 1);
        // The two prefills have different lengths (5 and 3), so they are
        // grouped by length: one call each, padded to the {1, 4} bucket. The
        // two decodes share one call.
        CHECK_EQ(plan.calls.size(), 3u);
        CHECK_EQ(plan.calls[0].kind, RowKind::kPrefill);
        CHECK_EQ(plan.calls[1].kind, RowKind::kPrefill);
        CHECK_EQ(plan.calls[0].batch_size, 4);
        CHECK_EQ(plan.calls[1].batch_size, 4);
        CHECK_EQ(plan.calls[2].kind, RowKind::kDecode);
        CHECK_EQ(plan.calls[2].batch_size, 2);
        // Every row appears in exactly one call.
        size_t covered = 0;
        for (const auto& c : plan.calls) {
            covered += c.rows.size();
        }
        CHECK_EQ(covered, 4u);
    }

    // --- many prefill rows split across buckets ----------------------------
    {
        std::vector<int32_t> rows(6, static_cast<int32_t>(RowKind::kPrefill));
        std::vector<int32_t> ntok(6, 4);
        auto plan = split_batch(rows, ntok, 6, o, &err);
        // Buckets are {1, 4}: fill each call with the largest bucket the rows
        // left can use -> 4 + 2 (two calls, six real rows).
        size_t total = 0;
        for (const auto& c : plan.calls) {
            total += c.rows.size();
        }
        CHECK_EQ(total, 6u);
        CHECK_EQ(plan.calls.size(), 2u);
        CHECK_EQ(plan.calls[0].batch_size, 4);
        CHECK_EQ(plan.calls[1].batch_size, 4);  // 2 rows padded to the 4 bucket
    }

    // --- row indices always refer back to the original batch ---------------
    {
        std::vector<int32_t> rows = {K(RowKind::kDecode), K(RowKind::kPrefill),
                                     K(RowKind::kDecode), K(RowKind::kDecode)};
        std::vector<int32_t> ntok = {1, 7, 1, 1};
        auto plan = split_batch(rows, ntok, 4, o, &err);
        size_t covered = 0;
        for (const auto& c : plan.calls) {
            covered += c.rows.size();
            for (const int32_t r : c.rows) {
                CHECK(r >= 0 && r < 4);
                CHECK_EQ(rows[r], static_cast<int32_t>(c.kind));
            }
        }
        CHECK_EQ(covered, 4u);
    }

    // --- no exported decode bucket big enough -> error ---------------------
    {
        o.decode_bs = {1};
        std::vector<int32_t> rows = {K(RowKind::kDecode), K(RowKind::kDecode)};
        auto plan = split_batch(rows, {0, 1}, 2, o, &err);
        CHECK(!err.empty());
        CHECK(plan.calls.empty());
    }

    // --- no exported prefill bucket -> error -------------------------------
    {
        BatchSplitOptions o2 = opts();
        o2.prefill_bs = {};
        std::vector<int32_t> rows = {K(RowKind::kPrefill)};
        auto plan = split_batch(rows, {3}, 1, o2, &err);
        CHECK(!err.empty());
    }

    // --- mismatched vector sizes are rejected ------------------------------
    {
        std::vector<int32_t> rows = {K(RowKind::kDecode)};
        auto plan = split_batch(rows, {0, 1}, 1, o, &err);
        CHECK(!err.empty());
    }

    // --- pad_prefill = false keeps exact widths ----------------------------
    {
        BatchSplitOptions o3 = opts();
        o3.pad_prefill = false;
        std::vector<int32_t> rows = {K(RowKind::kPrefill), K(RowKind::kPrefill),
                                     K(RowKind::kPrefill)};
        auto plan = split_batch(rows, {2, 2, 2}, 3, o3, &err);
        size_t total = 0;
        for (const auto& c : plan.calls) {
            total += c.batch_size;
            CHECK_EQ(c.batch_size, 1);
        }
        CHECK_EQ(total, 3u);
    }

    // --- round-trip: kinds string is stable -------------------------------
    {
        std::vector<RowKind> rows = {RowKind::kPrefill, RowKind::kDecode};
        CHECK_EQ(kinds(rows), std::string("pd"));
    }

    return test_done();
}