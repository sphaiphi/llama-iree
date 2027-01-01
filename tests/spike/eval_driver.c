/* Minimal pure-C driver for libllama-iree eval: isolates runtime bugs from
 * the llama.cpp fork harness. Build:
 *   gcc -O1 -g tests/spike/eval_driver.c -o build/eval_driver \
 *       -Iruntime/include -Lbuild -lllame-iree -Wl,-rpath,$PWD/build
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llama-iree.h"

static void log_fn(void *user, int level, const char *msg) {
    (void)user;
    fprintf(stderr, "[iree %d] %s\n", level, msg);
}

/* Also callable from tooling-driver --eval (same-binary static linkage);
 * standalone builds use main(). */
int eval_driver_main(int argc, char **argv);

#ifndef TOOLING_DRIVER_NO_MAIN
int main(int argc, char **argv) { return eval_driver_main(argc, argv); }
#endif

int eval_driver_main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "models/functiongemma-270m-it";
    char cfg[512], mod[512], wts[512];
    snprintf(cfg, sizeof(cfg), "%s/llama_iree.json", dir);
    snprintf(mod, sizeof(mod), "%s/model.vmfb", dir);
    snprintf(wts, sizeof(wts), "%s/model.irpa", dir);

    char *err = NULL;
    llama_iree_ctx *ctx = llama_iree_init(cfg, mod, wts, "local-task", 1,
                                          LLAMA_IREE_KV_TYPE_F16, 0, log_fn,
                                          NULL, &err);
    if (!ctx) {
        fprintf(stderr, "init failed: %s\n", err ? err : "?");
        return 1;
    }
    fprintf(stderr, "init ok: n_vocab=%d max_ctx=%d max_decode_bs=%d\n",
            llama_iree_n_vocab(ctx), llama_iree_max_ctx(ctx),
            llama_iree_max_decode_bs(ctx));

    /* One prefill of 128 tokens. */
    int32_t ids[128];
    int32_t pos[128];
    for (int i = 0; i < 128; ++i) {
        ids[i] = 1;
        pos[i] = i;
    }
    if (llama_iree_kv_reserve(ctx, 0, 0, 128) != 0) {
        fprintf(stderr, "kv_reserve failed: %s\n", llama_iree_last_error(ctx));
        return 1;
    }
    llama_iree_seq_t seq = {0, 128, ids, 0, 0, 128};
    llama_iree_logits_t logits = {NULL, 0};
    llama_iree_batch_t batch = {&seq, 1, &logits};
    int rc = llama_iree_eval(ctx, &batch);
    fprintf(stderr, "prefill rc=%d err=%s\n", rc,
            rc ? llama_iree_last_error(ctx) : "-");
    if (rc == 0) {
        float sum = 0.0f;
        for (int32_t i = 0; i < logits.n_vocab; ++i) sum += logits.data[i];
        fprintf(stderr, "logits n_vocab=%d sum=%f\n", logits.n_vocab, sum);
    }

    /* One decode step. */
    int32_t d1 = 1, d1p = 128;
    if (llama_iree_kv_reserve(ctx, 0, 128, 1) != 0) {
        fprintf(stderr, "kv_reserve(decode) failed: %s\n",
                llama_iree_last_error(ctx));
        return 1;
    }
    llama_iree_seq_t dseq = {0, 1, &d1, 128, 0, 1};
    llama_iree_logits_t dlogits = {NULL, 0};
    llama_iree_batch_t dbatch = {&dseq, 1, &dlogits};
    rc = llama_iree_eval(ctx, &dbatch);
    fprintf(stderr, "decode rc=%d err=%s\n", rc,
            rc ? llama_iree_last_error(ctx) : "-");
    if (rc == 0) {
        float sum = 0.0f;
        for (int32_t i = 0; i < dlogits.n_vocab; ++i) sum += dlogits.data[i];
        fprintf(stderr, "decode logits n_vocab=%d sum=%f\n", dlogits.n_vocab,
                sum);
    }

    llama_iree_free(ctx);
    return rc == 0 ? 0 : 1;
}