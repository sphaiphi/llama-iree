// Page table for the KV cache.
//
// llama.cpp hands us sequences whose positions are arbitrary; the compiled
// graph wants dense tensors. This table maps a sequence to a list of physical
// page indices so the graph never sees holes. Pages are reference-counted:
// seq_cp shares them (copy-on-write), seq_rm_write copies a page before the
// writer touches it.
//
// Pure data structure: no IREE, no device memory. Unit-tested by
// tests/runtime/test-kv-pages.cpp.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace llama_iree {

class KvPages {
public:
    KvPages() = default;

    // |n_pages|-page pool of |page_size| tokens each. Both must be > 0.
    bool init(int32_t n_pages, int32_t page_size);

    // Grows sequence |seq_id| so it covers |n_tokens| positions total,
    // returning its page list in |pages| (append semantics: calling again with
    // a larger n_tokens keeps the existing pages and adds more). Fails when
    // the pool is exhausted; |pages| is then left untouched.
    bool seq_rm(int32_t seq_id, int32_t n_tokens, std::vector<int32_t>* pages);

    // Shares every page of |src| with a new sequence; the new sequence gets
    // |src|'s pages until one of them writes (see seq_rm_write).
    bool seq_cp(const std::vector<int32_t>& src, std::vector<int32_t>* dst);

    // Marks |slot| of |pages| as written: shared pages are copied into a fresh
    // page owned by this sequence alone. Idempotent per page. |pages| is
    // updated in place so the caller's vector reflects the copy.
    bool seq_rm_write(std::vector<int32_t>* pages, int32_t slot);

    // Returns every page (reference-counted) to the pool. Idempotent.
    void free(const std::vector<int32_t>& pages);

    // Releases everything.
    void clear();

    int32_t page_size() const { return page_size_; }
    int32_t n_pages() const { return n_pages_; }
    // Total positions the pool can hold.
    int32_t capacity() const { return n_pages_ * page_size_; }
    // Pages currently held by at least one sequence.
    int32_t n_used() const { return n_used_; }

private:
    struct Page {
        int32_t refcount = 0;
    };

    int32_t alloc_page();

    std::vector<int32_t>* seq_list(int32_t seq_id);
    // Per-sequence page list, created on first use.
    std::vector<int32_t>& existing_seq_pages(int32_t seq_id);

    int32_t page_size_ = 0;
    int32_t n_pages_ = 0;
    int32_t n_used_ = 0;
    std::vector<Page> pages_;          // parallel to page indices
    std::vector<int32_t> free_head_;   // stack of free page indices
    // seq_id -> its page list, for append semantics in seq_rm.
    std::vector<std::vector<int32_t>> seq_pages_;
    std::vector<int32_t> seq_ids_;     // parallel to seq_pages_
};

}  // namespace llama_iree