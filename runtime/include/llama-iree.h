/* llama-iree.h -- stable C interface between the llama.cpp fork and libllama-iree.
 *
 * HARD RULES (AGENTS.md 4.2-4.4):
 *   - The fork includes ONLY this header. No IREE headers in the fork.
 *   - Structs may only be APPENDED to. Any change here bumps LLAMA_IREE_ABI_VERSION.
 *   - Never throw across this boundary; every call returns an error string or NULL.
 *
 * Threading: one llama_iree_ctx_t owns one IREE session. Call
 * llama_iree_eval* only from the thread that called llama_iree_init.
 */
#ifndef LLAMA_IREE_H_
#define LLAMA_IREE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bump when anything in this header changes. The fork refuses a mismatch. */
#define LLAMA_IREE_ABI_VERSION 1

/* KV cache dtypes, matching llama.cpp's ggml_type values we support. */
#define LLAMA_IREE_KV_TYPE_F16 1
#define LLAMA_IREE_KV_TYPE_Q8_0 2
#define LLAMA_IREE_KV_TYPE_Q4_0 3

/* One row of a batch: either a prompt (prefill) or a single new token (decode). */
typedef struct llama_iree_seq_t {
    int32_t id;             /* caller's sequence/slot id, echoed back */
    int32_t n_tokens;       /* prefill: prompt length; decode: always 1 */
    const int32_t *tokens;  /* n_tokens token ids */
    int32_t pos0;           /* position of tokens[0] in this sequence */
    int32_t n_past;         /* tokens already in the KV cache (decode: n_tokens) */
    int32_t n_extend;       /* tokens to process now = n_tokens - n_past */
} llama_iree_seq_t;

/* Logits for one sequence: [n_logits][n_vocab] float32, row-major. */
typedef struct llama_iree_logits_t {
    float *data;
    int32_t n_vocab;
} llama_iree_logits_t;

/* Everything llama_iree_eval needs for one decode step. */
typedef struct llama_iree_batch_t {
    llama_iree_seq_t *seqs;
    size_t n_seqs;
    /* Filled by eval: logits[i] corresponds to seqs[i], last position only. */
    llama_iree_logits_t *logits;
} llama_iree_batch_t;

/* Logger callback. level: 0=error 1=warn 2=info 3=debug. msg is NUL-terminated. */
typedef void (*llama_iree_log_fn)(void *user_data, int level, const char *msg);

/* Opaque. Created by llama_iree_init, destroyed by llama_iree_free. */
typedef struct llama_iree_ctx llama_iree_ctx;

/* ---- lifecycle ---------------------------------------------------------- */

/* Creates a context from a model artifact directory or explicit paths.
 * config_path may be NULL when module_path/weights_path are given.
 * device is an IREE driver URI ("local-task", "vulkan", ...); NULL = default.
 * Returns NULL and sets *err (malloc'd, free with llama_iree_free_str) on failure. */
llama_iree_ctx *llama_iree_init(const char *config_path,
                                const char *module_path,
                                const char *weights_path,
                                const char *device,
                                int n_threads,
                                int kv_type,
                                int max_ctx,
                                llama_iree_log_fn log,
                                void *log_user,
                                char **err);

void llama_iree_free(llama_iree_ctx *ctx);

/* Human-readable status/error message for the last failure. Valid until the
 * next call on this context. */
const char *llama_iree_last_error(llama_iree_ctx *ctx);

/* ---- model facts (valid after init) ------------------------------------- */

int32_t llama_iree_n_vocab(const llama_iree_ctx *ctx);
int32_t llama_iree_n_embd(const llama_iree_ctx *ctx);
int32_t llama_iree_max_ctx(const llama_iree_ctx *ctx);
/* Largest decode batch size the module was exported with; -1 if unknown. */
int32_t llama_iree_max_decode_bs(const llama_iree_ctx *ctx);
/* 1 when the module exports prefill_bs1..N, 0 otherwise. */
int llama_iree_has_prefill(const llama_iree_ctx *ctx);

/* ---- KV page table ------------------------------------------------------ */

/* Reserves pages for [pos0, pos0+n). Returns 0 on success, -1 on failure
 * (e.g. n exceeds max_ctx or the pool is exhausted). */
int llama_iree_kv_reserve(llama_iree_ctx *ctx, int32_t seq_id,
                          int32_t pos0, int32_t n);

/* Copies pages of |seq_id| down by |dst - src| positions (context shift).
 * Unsupported in the current state API: returns -1. Kept for ABI stability. */
int llama_iree_kv_copy(llama_iree_ctx *ctx, int32_t seq_id,
                       int32_t dst, int32_t src, int32_t n);

/* Releases every page owned by |seq_id|. */
int llama_iree_kv_clear(llama_iree_ctx *ctx, int32_t seq_id);

/* Frees all pages of all sequences (e.g. on llama_memory_clear). */
int llama_iree_kv_reset(llama_iree_ctx *ctx);

/* ---- evaluation --------------------------------------------------------- */

/* Runs prefill/decode for a mixed batch and fills batch->logits.
 * The caller must have reserved KV pages for every sequence first.
 * Returns 0 on success, -1 on failure (message via llama_iree_last_error).
 *
 * Logits ownership: on success batch->logits[i].data points at one runtime-
 * owned block ([n_seqs][n_vocab] float32, row-major). The caller must NOT
 * free it; it stays valid only until the next llama_iree_eval* on this ctx
 * (or llama_iree_free). Copy what you need before the next call. */
int llama_iree_eval(llama_iree_ctx *ctx, llama_iree_batch_t *batch);

/* Same as llama_iree_eval but also writes the hidden state of the last
 * position of every sequence into *out_states ([n_seqs][n_embd] float32,
 * allocated by the runtime, free with llama_iree_free_states). */
int llama_iree_eval_with_states(llama_iree_ctx *ctx, llama_iree_batch_t *batch,
                                float **out_states);

void llama_iree_free_states(float *states);

/* ---- misc --------------------------------------------------------------- */

/* Prints the available IREE devices, one per line, into a malloc'd string. */
char *llama_iree_list_devices(char **err);

/* Frees a string returned by this library. */
void llama_iree_free_str(char *s);

/* ABI version this header was compiled with. */
int llama_iree_abi_version(void);

#ifdef __cplusplus
}  /* extern "C" */
#endif

#endif /* LLAMA_IREE_H_ */