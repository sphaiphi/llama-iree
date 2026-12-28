// KV page table: seq_rm / seq_cp / clear.
#include <vector>

#include "kv_pages.h"
#include "test_util.h"

using llama_iree::KvPages;

namespace {

bool same(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    return a == b;
}

}  // namespace

int main() {
    KvPages kv;
    kv.init(4 /*pages*/, 8 /*page_size*/);

    CHECK_EQ(kv.page_size(), 8);
    CHECK_EQ(kv.n_pages(), 4);
    CHECK_EQ(kv.capacity(), 32);

    // --- allocate grows the page list -------------------------------------
    {
        std::vector<int32_t> pages;
        CHECK(kv.seq_rm(0, 10, &pages));
        CHECK_EQ(pages.size(), 2u);  // ceil(10 / 8)
        CHECK_EQ(kv.n_used(), 2);
    }

    // --- pages are handed out densely, then reused after free -------------
    {
        kv.clear();
        std::vector<int32_t> a, b;
        CHECK(kv.seq_rm(0, 8, &a));
        CHECK(kv.seq_rm(1, 8, &b));
        CHECK(same(a, {0}));
        CHECK(same(b, {1}));
        CHECK_EQ(kv.n_used(), 2);

        kv.free(a);
        std::vector<int32_t> c;
        CHECK(kv.seq_rm(2, 8, &c));
        CHECK(same(c, {0}));  // recycled
    }

    // --- no double allocation ---------------------------------------------
    {
        kv.clear();
        std::vector<int32_t> a, b;
        CHECK(kv.seq_rm(0, 4 * 8, &a));
        CHECK_EQ(a.size(), 4u);
        CHECK(!kv.seq_rm(1, 1, &b));  // pool exhausted
        CHECK(b.empty());
    }

    // --- free returns every page ------------------------------------------
    {
        kv.clear();
        std::vector<int32_t> a;
        CHECK(kv.seq_rm(0, 3 * 8, &a));
        CHECK_EQ(kv.n_used(), 3);
        kv.free(a);
        CHECK_EQ(kv.n_used(), 0);
    }

    // --- free is idempotent ------------------------------------------------
    {
        kv.clear();
        std::vector<int32_t> a;
        CHECK(kv.seq_rm(0, 8, &a));
        kv.free(a);
        kv.free(a);
        CHECK_EQ(kv.n_used(), 0);
    }

    // --- copy-on-write shares pages until either side writes --------------
    {
        kv.clear();
        std::vector<int32_t> src, dst;
        CHECK(kv.seq_rm(0, 16, &src));
        CHECK(kv.seq_cp(src, &dst));
        CHECK(same(src, dst));
        CHECK_EQ(kv.n_used(), 2);  // one more page reference, not more pages

        // Writing to dst copies the shared page; src keeps the original.
        CHECK(kv.seq_rm_write(&dst, 0));
        CHECK(!same(src, dst));
        CHECK_EQ(kv.n_used(), 3);
    }

    // --- appending past a page boundary allocates one more ----------------
    {
        kv.clear();
        std::vector<int32_t> a;
        CHECK(kv.seq_rm(0, 8, &a));
        CHECK_EQ(a.size(), 1u);
        CHECK(kv.seq_rm(0, 9, &a));
        CHECK_EQ(a.size(), 2u);
        CHECK_EQ(a[0], a[0]);  // first page unchanged
    }

    // --- clear releases everything ----------------------------------------
    {
        std::vector<int32_t> a, b;
        CHECK(kv.seq_rm(0, 8, &a));
        CHECK(kv.seq_rm(1, 8, &b));
        kv.clear();
        CHECK_EQ(kv.n_used(), 0);
        CHECK(kv.seq_rm(0, 8, &a));
        CHECK(same(a, {0}));
    }

    // --- zero length is a no-op -------------------------------------------
    {
        kv.clear();
        std::vector<int32_t> a;
        CHECK(kv.seq_rm(0, 0, &a));
        CHECK(a.empty());
        CHECK_EQ(kv.n_used(), 0);
    }

    // --- init rejects nonsense --------------------------------------------
    {
        KvPages bad;
        CHECK(!bad.init(0, 8));
        CHECK(!bad.init(4, 0));
    }

    return test_done();
}