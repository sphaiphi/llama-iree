// Parse + validate llama_iree.json (the artifact contract).
//
// This file, schemas/llama_iree.schema.json and export/llama_iree_export/meta.py
// are three sides of one contract (AGENTS.md 4.8). Change all three together.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace llama_iree {

struct RopeConfig {
    double theta = 10000.0;
    double factor = 1.0;
    double high_freq_factor = 1.0;
    double low_freq_factor = 1.0;
    int64_t original_max_position_embeddings = 0;
    std::string scaling = "none";  // none | linear | yarn | llama3
};

struct KvConfig {
    std::string type = "f16";  // f16 | q8_0 | q4_0
    int32_t head_dim = 0;
    int32_t max_ctx = 0;
    int32_t page_size = 0;
};

struct QuantConfig {
    std::string format = "none";  // none | qlinear4 | gptq | awq | w8a16 | w8a8 | fp8
    int32_t group_size = 0;
    bool symmetric = true;
    bool act_order = false;  // always rejected when true
    int32_t bits = 0;
    int32_t zero_offset = 0;
};

struct ParamEntry {
    std::string dtype;             // f32 | f16 | bf16 | i8 | u8 | ...
    std::vector<int32_t> shape;
    int64_t bytes = 0;             // filled by the loader from the IRPA when known
};

struct ModelBlock {
    std::string name;
    std::string architecture;
    int32_t n_layer = 0;
    int32_t n_head = 0;
    int32_t n_kv_head = 0;
    int32_t head_dim = 0;
    int32_t hidden_dim = 0;
    int32_t intermediate_dim = 0;
    int32_t n_vocab = 0;
    double rope_theta = 10000.0;
    double rms_eps = 1e-5;
};

struct ModelConfig {
    int32_t schema_version = 0;
    bool tied_embeddings = false;
    ModelBlock model;
    KvConfig kv;
    RopeConfig rope;
    QuantConfig quant;
    std::string target;             // compile.target
    std::string compiler_version;   // compile.compiler_version
    std::string iree_version;       // compile.compiler_version must match this build
    // Function names, e.g. "decode_bs2"; the numeric suffix is the bucket.
    std::vector<std::string> prefill;
    std::vector<std::string> decode;
    // IRPA parameter names -> entry. Insertion order is preserved.
    std::vector<std::pair<std::string, ParamEntry>> params;
    std::string vocab_file = "vocab.gguf";

    // Directory the config was loaded from; sibling artifacts resolve against it.
    std::string dir;

    int32_t max_decode_bs() const {
        int32_t best = -1;
        for (const std::string& name : decode) {
            const size_t us = name.find("_bs");
            if (us == std::string::npos) {
                continue;
            }
            int32_t bs = 0;
            for (size_t i = us + 3; i < name.size(); ++i) {
                if (name[i] < '0' || name[i] > '9') {
                    bs = -1;
                    break;
                }
                bs = bs * 10 + (name[i] - '0');
            }
            if (bs > best) {
                best = bs;
            }
        }
        return best;
    }
    bool has_prefill() const { return !prefill.empty(); }

    // Architecture / geometry shortcuts used across the runtime.
    // NOTE: `model` is a member, so these cannot share the nested field names
    // (a method named `architecture` would collide with ModelBlock's member
    // only through `model.architecture`, which is why they are unambiguous).
    const std::string& architecture() const { return model.architecture; }
    int32_t n_layer() const { return model.n_layer; }
    int32_t n_head() const { return model.n_head; }
    int32_t n_kv_head() const { return model.n_kv_head; }
    int32_t head_dim() const { return model.head_dim; }
    int32_t hidden_dim() const { return model.hidden_dim; }
    int32_t intermediate_dim() const { return model.intermediate_dim; }
    int32_t n_vocab() const { return model.n_vocab; }
    double rope_theta() const { return model.rope_theta; }
    double rms_eps() const { return model.rms_eps; }
    int32_t max_ctx() const { return kv.max_ctx; }
    int32_t page_size() const { return kv.page_size; }
    const std::string& kv_type() const { return kv.type; }
    bool has_param(const std::string& name) const;
    size_t param_count() const { return params.size(); }

    // --- flat aliases ------------------------------------------------------
    // The nested blocks stay the source of truth; these read-only shortcuts
    // keep call sites (and tests) short. `decode_bs` / `prefill_bs` expose the
    // numeric bucket sizes parsed out of the function names.
    const std::vector<int32_t>& decode_bs() const;
    const std::vector<int32_t>& prefill_bs() const;

    // Lazily filled by decode_bs() / prefill_bs(); not part of the contract.
    mutable std::vector<int32_t> decode_bs_cached_;
    mutable std::vector<int32_t> prefill_bs_cached_;
};

// Parses the file at |path| into |out|. Returns false and fills |err| on any
// problem, including a schema_version or compiler-version mismatch against the
// pinned values (LLAMA_IREE_SCHEMA_VERSION / LLAMA_IREE_IREE_RELEASE).
bool parse_model_config(const std::string& path, ModelConfig* out, std::string* err);

// Same as parse_model_config but from an in-memory string (|dir| stays empty).
bool config_parse(const std::string& json_text, ModelConfig* out, std::string* err);

// Resolves a possibly-relative artifact path against config->dir.
std::string config_resolve(const ModelConfig& cfg, const std::string& name);

}  // namespace llama_iree