#include "config.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "nlohmann/json.hpp"

#include "log.h"

namespace llama_iree {
namespace {

using nlohmann::json;

[[noreturn]] void fail(std::string* err, const std::string& msg) {
    if (err != nullptr) {
        *err = msg;
    }
    log_error("config: " + msg);
    throw std::runtime_error(msg);
}

const json& require_obj(const json& j, const char* key) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_object()) {
        throw std::runtime_error(std::string("missing or non-object field '") +
                                 key + "'");
    }
    return *it;
}

int32_t require_int(const json& j, const std::string& key,
                    const std::string& where) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_number_integer()) {
        throw std::runtime_error(where + ": missing or non-integer field '" +
                                 key + "'");
    }
    const int64_t v = it->get<int64_t>();
    if (v <= 0 || v > INT32_MAX) {
        throw std::runtime_error(where + ": field '" + key + "' must be > 0");
    }
    return static_cast<int32_t>(v);
}

std::string require_str(const json& j, const std::string& key,
                        const std::string& where) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_string()) {
        throw std::runtime_error(where + ": missing or non-string field '" + key + "'");
    }
    return it->get<std::string>();
}

double require_number(const json& j, const std::string& key,
                      const std::string& where) {
    auto it = j.find(key);
    if (it == j.end() || !it->is_number()) {
        throw std::runtime_error(where + ": missing or non-number field '" + key + "'");
    }
    return it->get<double>();
}

template <typename T>
T opt(const json& j, const char* key, T fallback) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) {
        return fallback;
    }
    return it->get<T>();
}

std::vector<std::string> parse_fn_array(const json& j, const char* key,
                                        const std::string& where) {
    std::vector<std::string> out;
    auto it = j.find(key);
    if (it == j.end()) {
        return out;
    }
    if (!it->is_array()) {
        throw std::runtime_error(where + ": '" + key + "' must be an array");
    }
    const std::string prefix = std::string(key) + "_bs";
    for (const auto& v : *it) {
        if (!v.is_string()) {
            throw std::runtime_error(where + ": '" + key + "' entries must be strings");
        }
        const std::string name = v.get<std::string>();
        if (name.compare(0, prefix.size(), prefix) != 0) {
            throw std::runtime_error(where + ": '" + key + "' entry '" + name +
                                     "' does not start with '" + prefix + "'");
        }
        out.push_back(name);
    }
    // Strictly ascending bucket sizes.
    int32_t previous = 0;
    for (const std::string& name : out) {
        const int32_t bs = std::stoi(name.substr(prefix.size()));
        if (bs <= previous) {
            throw std::runtime_error(where + ": '" + key + "' must be strictly ascending");
        }
        previous = bs;
    }
    return out;
}

}  // namespace

bool ModelConfig::has_param(const std::string& name) const {
    for (const auto& kv : params) {
        if (kv.first == name) {
            return true;
        }
    }
    return false;
}

namespace {

// "decode_bs2" -> 2. Returns -1 when the name carries no bucket.
int32_t bucket_of(const std::string& fn_name) {
    const size_t us = fn_name.find("_bs");
    if (us == std::string::npos) {
        return -1;
    }
    int32_t bs = 0;
    for (size_t i = us + 3; i < fn_name.size(); ++i) {
        if (fn_name[i] < '0' || fn_name[i] > '9') {
            return -1;
        }
        bs = bs * 10 + (fn_name[i] - '0');
    }
    return bs;
}

}  // namespace

const std::vector<int32_t>& ModelConfig::decode_bs() const {
    if (decode_bs_cached_.empty() && !decode.empty()) {
        decode_bs_cached_.reserve(decode.size());
        for (const std::string& name : decode) {
            decode_bs_cached_.push_back(bucket_of(name));
        }
    }
    return decode_bs_cached_;
}

const std::vector<int32_t>& ModelConfig::prefill_bs() const {
    if (prefill_bs_cached_.empty() && !prefill.empty()) {
        prefill_bs_cached_.reserve(prefill.size());
        for (const std::string& name : prefill) {
            prefill_bs_cached_.push_back(bucket_of(name));
        }
    }
    return prefill_bs_cached_;
}

std::string config_resolve(const ModelConfig& cfg, const std::string& name) {
    if (name.empty() || name.front() == '/') {
        return name;
    }
    if (cfg.dir.empty()) {
        return name;
    }
    return cfg.dir + "/" + name;
}

bool config_parse(const std::string& json_text, ModelConfig* out, std::string* err) {
    // Start clean: a stale error from a previous call must never leak into
    // this one (the catch below only fills err when it is still empty).
    if (err != nullptr) {
        err->clear();
    }
    ModelConfig cfg;
    json j;
    try {
        j = json::parse(json_text);
    } catch (const std::exception& e) {
        if (err != nullptr) {
            *err = std::string("llama_iree.json: parse error: ") + e.what();
        }
        return false;
    }
    if (!j.is_object()) {
        if (err != nullptr) {
            *err = "llama_iree.json: top level must be an object";
        }
        return false;
    }

    try {
        cfg.schema_version =
            require_int(j, "schema_version", "llama_iree.json");
        if (cfg.schema_version != LLAMA_IREE_SCHEMA_VERSION) {
            std::ostringstream os;
            os << "llama_iree.json: schema_version " << cfg.schema_version
               << " but this runtime was built for " << LLAMA_IREE_SCHEMA_VERSION
               << "; re-export the model";
            fail(err, os.str());
        }

        cfg.tied_embeddings = opt(j, "tied", false);

        const json model = require_obj(j, "model");
        cfg.model.name = opt(model, "name", std::string());
        cfg.model.architecture = require_str(model, "architecture", "model");
        cfg.model.n_layer = require_int(model, "n_layer", "model");
        cfg.model.n_head = require_int(model, "n_head", "model");
        cfg.model.n_kv_head = require_int(model, "n_kv_head", "model");
        cfg.model.head_dim = require_int(model, "head_dim", "model");
        cfg.model.hidden_dim = require_int(model, "hidden_dim", "model");
        cfg.model.intermediate_dim = require_int(model, "intermediate_dim", "model");
        cfg.model.n_vocab = require_int(model, "n_vocab", "model");
        cfg.model.rope_theta = require_number(model, "rope_theta", "model");
        cfg.model.rms_eps = opt(model, "rms_eps", 1e-5);

        const json kv = require_obj(j, "kv");
        cfg.kv.max_ctx = require_int(kv, "max_ctx", "kv");
        cfg.kv.page_size = require_int(kv, "page_size", "kv");
        cfg.kv.type = require_str(kv, "kv_type", "kv");
        if (cfg.kv.type != "f16" && cfg.kv.type != "q8_0" && cfg.kv.type != "q4_0") {
            fail(err, "kv.kv_type '" + cfg.kv.type + "' is not supported");
        }

        const json compile = require_obj(j, "compile");
        cfg.target = require_str(compile, "target", "compile");
        cfg.compiler_version =
            require_str(compile, "compiler_version", "compile");
        if (cfg.compiler_version != LLAMA_IREE_IREE_RELEASE) {
            std::ostringstream os;
            os << "llama_iree.json was exported with IREE " << cfg.compiler_version
               << " but this runtime is IREE " << LLAMA_IREE_IREE_RELEASE
               << "; compiler and runtime must match (deps.lock)";
            fail(err, os.str());
        }

        const json functions = require_obj(j, "functions");
        cfg.prefill = parse_fn_array(functions, "prefill", "functions");
        cfg.decode = parse_fn_array(functions, "decode", "functions");
        if (cfg.decode.empty()) {
            fail(err, "functions.decode must not be empty");
        }
        if (!cfg.prefill.empty() && cfg.prefill.size() != cfg.decode.size()) {
            // Not strictly required, but a mismatch usually means a bad export.
            log_warn("functions.prefill and functions.decode have different lengths");
        }

        // quant: optional block; act_order is always rejected (AGENTS.md 6).
        auto quant_it = j.find("quant");
        if (quant_it != j.end() && quant_it->is_object()) {
            const json& quant = *quant_it;
            cfg.quant.format = opt(quant, "format", std::string("none"));
            cfg.quant.group_size = opt(quant, "group_size", 0);
            cfg.quant.symmetric = opt(quant, "symmetric", true);
            cfg.quant.act_order = opt(quant, "act_order", false);
            cfg.quant.bits = opt(quant, "bits", 0);
            cfg.quant.zero_offset = opt(quant, "zero_offset", 0);
            if (cfg.quant.act_order) {
                fail(err, "quant.act_order is not supported; "
                          "re-export with act_order=False");
            }
        }

        auto vocab_it = j.find("vocab");
        if (vocab_it != j.end() && vocab_it->is_object()) {
            cfg.vocab_file = opt(*vocab_it, "file", std::string("vocab.gguf"));
        }

        const json params = require_obj(j, "params");
        for (auto it = params.begin(); it != params.end(); ++it) {
            if (!it.value().is_object()) {
                fail(err, "params." + it.key() + " must be an object");
            }
            ParamEntry entry;
            entry.dtype = require_str(it.value(), "dtype", "params." + it.key());
            auto shape_it = it.value().find("shape");
            if (shape_it == it.value().end() || !shape_it->is_array()) {
                fail(err, "params." + it.key() + ".shape must be an array");
            }
            for (const auto& d : *shape_it) {
                if (!d.is_number_integer() || d.get<int64_t>() <= 0) {
                    fail(err, "params." + it.key() + ".shape entries must be > 0");
                }
                entry.shape.push_back(static_cast<int32_t>(d.get<int64_t>()));
            }
            cfg.params.emplace_back(it.key(), entry);
        }

        // Cross-field checks the schema cannot express.
        if (cfg.model.n_head % cfg.model.n_kv_head != 0) {
            fail(err, "model.n_head must be a multiple of model.n_kv_head");
        }
        // n_kv_head * head_dim == hidden_dim is a llama.cpp-style assumption:
        // several real families (gemma3_text: 1 kv head * 256 != 640 hidden)
        // violate it. The runtime does not compute attention itself, so this
        // is a warning, not a hard error (the exporter keeps its own stricter
        // check for the families it supports).
        if (cfg.model.n_kv_head * cfg.model.head_dim != cfg.model.hidden_dim) {
            std::ostringstream os;
            os << "model.n_kv_head * model.head_dim ("
               << cfg.model.n_kv_head * cfg.model.head_dim
               << ") != model.hidden_dim (" << cfg.model.hidden_dim
               << "); continuing anyway (runtime does not compute attention)";
            log_warn(os.str());
        }
    } catch (const std::exception& e) {
        if (err != nullptr && err->empty()) {
            *err = e.what();
        }
        return false;
    }

    *out = cfg;
    return true;
}

bool parse_model_config(const std::string& path, ModelConfig* out, std::string* err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (err != nullptr) {
            *err = "cannot open " + path;
        }
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    if (!config_parse(ss.str(), out, err)) {
        return false;
    }
    const size_t slash = path.find_last_of('/');
    out->dir = slash == std::string::npos ? std::string() : path.substr(0, slash);
    return true;
}

}  // namespace llama_iree