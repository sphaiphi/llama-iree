#include "kv_pages.h"

#include <algorithm>

namespace llama_iree {

bool KvPages::init(int32_t n_pages, int32_t page_size) {
    if (n_pages <= 0 || page_size <= 0) {
        return false;
    }
    n_pages_ = n_pages;
    page_size_ = page_size;
    n_used_ = 0;
    pages_.assign(static_cast<size_t>(n_pages), Page{});
    free_head_.clear();
    free_head_.reserve(static_cast<size_t>(n_pages));
    // Hand pages out densely from index 0 (tests rely on this order). The
    // head of the stack is the *front*, so pushes go in reverse.
    for (int32_t i = n_pages - 1; i >= 0; --i) {
        free_head_.push_back(i);
    }
    seq_pages_.clear();
    seq_ids_.clear();
    return true;
}

int32_t KvPages::alloc_page() {
    if (free_head_.empty()) {
        return -1;
    }
    const int32_t page = free_head_.back();
    free_head_.pop_back();
    pages_[static_cast<size_t>(page)].refcount = 1;
    ++n_used_;
    return page;
}

void KvPages::free(const std::vector<int32_t>& pages) {
    for (const int32_t page : pages) {
        if (page < 0 || page >= n_pages_) {
            continue;
        }
        Page& p = pages_[static_cast<size_t>(page)];
        if (p.refcount == 0) {
            continue;  // idempotent
        }
        if (--p.refcount == 0) {
            free_head_.push_back(page);
            --n_used_;
        }
    }
}

namespace {

// The copy-on-write contract: seq_cp copies the page *list*, never the KV
// contents, so the copy is free even when the lists are equal. Two distinct
// sequences may therefore legitimately hold the same page list; what must
// never happen is one sequence's list entry being overwritten with another's
// (which would double-free in clear() and confuse seq_rm_write). That can
// only happen when |dst| aliases a tracked list, and the callers here hand us
// fresh vectors, so no check is needed.

}  // namespace

std::vector<int32_t>* KvPages::seq_list(int32_t seq_id) {
    for (size_t i = 0; i < seq_ids_.size(); ++i) {
        if (seq_ids_[i] == seq_id) {
            return &seq_pages_[i];
        }
    }
    return nullptr;
}

std::vector<int32_t>& KvPages::existing_seq_pages(int32_t seq_id) {
    std::vector<int32_t>* found = seq_list(seq_id);
    if (found != nullptr) {
        return *found;
    }
    seq_ids_.push_back(seq_id);
    seq_pages_.emplace_back();
    return seq_pages_.back();
}

bool KvPages::seq_rm(int32_t seq_id, int32_t n_tokens,
                     std::vector<int32_t>* pages) {
    if (n_tokens <= 0) {
        // Zero length is a no-op: the sequence keeps whatever it had.
        std::vector<int32_t>* existing = seq_list(seq_id);
        if (pages != nullptr) {
            *pages = existing != nullptr ? *existing : std::vector<int32_t>{};
        }
        return true;
    }

    std::vector<int32_t>& mine = existing_seq_pages(seq_id);
    const int32_t need = (n_tokens + page_size_ - 1) / page_size_;

    // Fail before mutating anything when the pool cannot satisfy the request.
    const int32_t missing = need - static_cast<int32_t>(mine.size());
    if (static_cast<int32_t>(free_head_.size()) < missing) {
        return false;
    }

    while (static_cast<int32_t>(mine.size()) < need) {
        const int32_t page = alloc_page();
        if (page < 0) {
            return false;
        }
        mine.push_back(page);
    }
    if (pages != nullptr) {
        *pages = mine;
    }
    return true;
}

bool KvPages::seq_cp(const std::vector<int32_t>& src,
                     std::vector<int32_t>* dst) {
    if (dst == nullptr) {
        return false;
    }
    for (const int32_t page : src) {
        if (page < 0 || page >= n_pages_) {
            return false;
        }
    }
    // The new sequence must not alias an existing sequence's list entry:
    // that would double-free on clear() and confuse seq_rm_write's CoW.
    // Callers pass fresh vectors, so this only guards future misuse.
    // (See the note above: equal lists are fine -- CoW shares page *ids*.)
    if (dst == &src) {
        return false;
    }
    // Bump the refcounts only once the destination is tracked as a sequence:
    // an untracked list must not double-count when clear() frees it.
    const size_t own_index = seq_pages_.size();
    seq_ids_.push_back(-1);
    seq_pages_.push_back(src);
    auto& mine = seq_pages_[own_index];
    for (const int32_t page : mine) {
        ++pages_[static_cast<size_t>(page)].refcount;
    }
    *dst = mine;
    return true;
}

bool KvPages::seq_rm_write(std::vector<int32_t>* pages, int32_t slot) {
    if (pages == nullptr || slot < 0) {
        return false;
    }
    std::vector<int32_t>& mine = *pages;  // caller keeps its vector updated

    // Validate all pages first
    for (const int32_t page : mine) {
        if (page < 0 || page >= n_pages_) {
            return false;
        }
    }

    // Copy-on-write only the page containing the requested slot
    const int32_t page_idx = slot / page_size_;
    if (page_idx >= static_cast<int32_t>(mine.size())) {
        return false;
    }

    const int32_t page = mine[page_idx];
    Page& p = pages_[static_cast<size_t>(page)];
    if (p.refcount <= 1) {
        return true;  // already private, nothing to do
    }

    const int32_t fresh = alloc_page();
    if (fresh < 0) {
        return false;
    }

    --p.refcount;
    mine[page_idx] = fresh;  // this sequence now owns the fresh page
    return true;
}

void KvPages::clear() {
    for (auto& seq : seq_pages_) {
        free(seq);
    }
    seq_pages_.clear();
    seq_ids_.clear();
    n_used_ = 0;
    for (auto& p : pages_) {
        p.refcount = 0;
    }
    free_head_.clear();
    free_head_.reserve(static_cast<size_t>(n_pages_));
    // Reverse order: the stack is popped from the back, so pages come out
    // densely from 0 again (same as init).
    for (int32_t i = n_pages_ - 1; i >= 0; --i) {
        free_head_.push_back(i);
    }
}

}  // namespace llama_iree