// llama_iree.json parsing and validation.
// argv[1] = scratch dir, argv[2] = schemas/llama_iree.schema.json
#include <cstdio>
#include <string>

#include "config.h"
#include "test_util.h"

using llama_iree::ModelConfig;
using llama_iree::parse_model_config;

// The library validates compile.compiler_version against the pinned release
// (LLAMA_IREE_IREE_RELEASE, defined by runtime/CMakeLists.txt from deps.lock),
// so the fixture must use the same value instead of a hardcoded string.
#ifndef LLAMA_IREE_IREE_RELEASE
#define LLAMA_IREE_IREE_RELEASE "0.0.0-undefined"
#endif

namespace {

// kGood is built by concatenation (not one raw string) so the compiler_version
// can expand to the pinned LLAMA_IREE_IREE_RELEASE macro.
std::string kGood = std::string(R"({
  "schema_version": 1,
  "model": {
    "name": "tiny-llama",
    "architecture": "llama",
    "n_layer": 2,
    "n_head": 2,
    "n_kv_head": 2,
    "head_dim": 8,
    "hidden_dim": 16,
    "intermediate_dim": 32,
    "n_vocab": 64,
    "rope_theta": 10000.0,
    "rms_eps": 1e-5
  },
  "kv": {"max_ctx": 32, "page_size": 8, "kv_type": "f16"},
  "compile": {"target": "llvm-cpu", "compiler_version": ")") +
                   LLAMA_IREE_IREE_RELEASE + R"("},
  "functions": {
    "prefill": ["prefill_bs1"],
    "decode": ["decode_bs1", "decode_bs2"]
  },
  "params": {"lm_head.weight": {"dtype": "f32", "shape": [64, 16]}}
})";

bool write(const std::string& path, const std::string& text) {
    return write_file(path, text);
}

std::string with(const std::string& needle, const std::string& replacement,
                 const std::string& src) {
    std::string out = src;
    const size_t i = out.find(needle);
    if (i == std::string::npos) {
        return src + "\n/* needle not found */";
    }
    out.replace(i, needle.size(), replacement);
    return out;
}

// Removes the whole `"key": value,` entry so the JSON stays valid.
std::string without_entry(const std::string& key, const std::string& src) {
    const std::string needle = "\"" + key + "\":";
    const size_t i = src.find(needle);
    if (i == std::string::npos) {
        return src;
    }
    const size_t comma = src.find(',', i);
    if (comma == std::string::npos) {
        return src;
    }
    return src.substr(0, i) + src.substr(comma + 1);
}

}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : ".";
    const std::string path = dir + "/llama_iree.json";

    ModelConfig cfg;
    std::string err;

    // --- happy path --------------------------------------------------------
    CHECK(write(path, kGood));
    CHECK(parse_model_config(path, &cfg, &err));
    CHECK_EQ(err.empty(), 1);
    CHECK_EQ(cfg.schema_version, 1);
    CHECK_EQ(cfg.architecture(), std::string("llama"));
    CHECK_EQ(cfg.n_layer(), 2);
    CHECK_EQ(cfg.n_head(), 2);
    CHECK_EQ(cfg.n_kv_head(), 2);
    CHECK_EQ(cfg.head_dim(), 8);
    CHECK_EQ(cfg.hidden_dim(), 16);
    CHECK_EQ(cfg.intermediate_dim(), 32);
    CHECK_EQ(cfg.n_vocab(), 64);
    CHECK_NEAR(cfg.rope_theta(), 10000.0, 1e-6);
    CHECK_NEAR(cfg.rms_eps(), 1e-5, 1e-12);
    CHECK_EQ(cfg.max_ctx(), 32);
    CHECK_EQ(cfg.page_size(), 8);
    CHECK_EQ(cfg.kv_type(), std::string("f16"));
    CHECK_EQ(cfg.decode_bs().size(), 2u);
    CHECK_EQ(cfg.decode_bs()[0], 1);
    CHECK_EQ(cfg.decode_bs()[1], 2);
    CHECK_EQ(cfg.max_decode_bs(), 2);
    CHECK_EQ(cfg.tied_embeddings, false);
    CHECK_EQ(cfg.has_param("lm_head.weight"), true);
    CHECK_EQ(cfg.has_param("nope"), false);
    CHECK_EQ(cfg.params.size(), 1u);

    // --- schema version ----------------------------------------------------
    CHECK(write(path, with("\"schema_version\": 1", "\"schema_version\": 99", kGood)));
    CHECK(!parse_model_config(path, &cfg, &err));
    CHECK(err.find("schema_version") != std::string::npos);

    // --- every required model field ----------------------------------------
    const char* required[] = {"n_layer", "n_head", "n_kv_head", "head_dim",
                              "hidden_dim", "intermediate_dim", "n_vocab"};
    for (const char* key : required) {
        const std::string broken = without_entry(key, kGood);
        CHECK(broken != kGood);
        CHECK(write(path, broken));
        CHECK(!parse_model_config(path, &cfg, &err));
        CHECK(err.find(key) != std::string::npos);
    }

    // --- malformed values --------------------------------------------------
    CHECK(write(path, with("\"n_layer\": 2", "\"n_layer\": 0", kGood)));
    CHECK(!parse_model_config(path, &cfg, &err));

    CHECK(write(path, with("\"n_head\": 2", "\"n_head\": 3", kGood)));
    CHECK(!parse_model_config(path, &cfg, &err));
    CHECK(err.find("kv_head") != std::string::npos);

    // head_dim * n_kv_head != hidden_dim is legal (gemma3_text: 1*256 != 640):
    // the runtime treats geometry as opaque metadata, so the config parses.
    CHECK(write(path, with("\"head_dim\": 8", "\"head_dim\": 6", kGood)));
    CHECK(parse_model_config(path, &cfg, &err));
    CHECK_EQ(cfg.head_dim(), 6);

    CHECK(write(path, with("\"page_size\": 8", "\"page_size\": 0", kGood)));
    CHECK(!parse_model_config(path, &cfg, &err));

    CHECK(write(path, with("\"kv_type\": \"f16\"", "\"kv_type\": \"int4\"", kGood)));
    CHECK(!parse_model_config(path, &cfg, &err));

    CHECK(write(path, with("\"decode\": [\"decode_bs1\", \"decode_bs2\"]",
                           "\"decode\": []", kGood)));
    CHECK(!parse_model_config(path, &cfg, &err));

    // --- missing / unreadable file -----------------------------------------
    CHECK(!parse_model_config(dir + "/does-not-exist.json", &cfg, &err));
    CHECK(!err.empty());

    // --- bad JSON ----------------------------------------------------------
    CHECK(write(path, "{ not json"));
    CHECK(!parse_model_config(path, &cfg, &err));

    // --- tied embeddings ---------------------------------------------------
    std::string tied = kGood;
    const size_t tie_at = tied.find("\"schema_version\": 1");
    tied.insert(tie_at + std::string("\"schema_version\": 1").size(),
                ",\n  \"tied\": true");
    CHECK(tied != kGood);
    CHECK(write(path, tied));
    CHECK(parse_model_config(path, &cfg, &err));
    CHECK_EQ(cfg.tied_embeddings, true);

    std::remove(path.c_str());
    return test_done();
}