#include "hf_tokenizer.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>

#include "tokenizers_cpp.h"

namespace llama_iree {
namespace {

std::string read_file(const std::string& path, std::string* err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        *err = "hf_tokenizer: cannot open " + path;
        return {};
    }
    std::string out;
    char buf[8192];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
        out.append(buf, n);
    }
    std::fclose(f);
    return out;
}

}  // namespace

struct HfTokenizerHolder {
    std::unique_ptr<tokenizers::Tokenizer> tok;
};

HfTokenizer::~HfTokenizer() { delete static_cast<HfTokenizerHolder*>(impl_); }

bool HfTokenizer::load(const std::string& dir, std::string* err) {
    const std::string json_path =
        (std::filesystem::path(dir) / "tokenizer.json").string();
    if (!std::filesystem::exists(json_path)) {
        *err = "hf_tokenizer: no tokenizer.json in " + dir;
        return false;
    }
    std::string blob = read_file(json_path, err);
    if (blob.empty() && !err->empty()) {
        return false;
    }
    auto holder = new (std::nothrow) HfTokenizerHolder();
    if (holder == nullptr) {
        *err = "hf_tokenizer: out of memory";
        return false;
    }
    holder->tok = tokenizers::Tokenizer::FromBlobJSON(blob);
    if (holder->tok == nullptr) {
        delete holder;
        *err = "hf_tokenizer: failed to parse " + json_path;
        return false;
    }
    impl_ = holder;
    vocab_size_ = static_cast<int32_t>(holder->tok->GetVocabSize());
    return true;
}

bool HfTokenizer::encode(const std::string& text, std::vector<int32_t>* ids,
                         bool add_special, std::string* err) const {
    auto* holder = static_cast<HfTokenizerHolder*>(impl_);
    if (holder == nullptr || holder->tok == nullptr) {
        *err = "hf_tokenizer: not loaded";
        return false;
    }
    (void)add_special;  // tokenizers-cpp applies the tokenizer's own settings
    std::vector<int32_t> out;
    try {
        out = holder->tok->Encode(text);
    } catch (const std::exception& e) {
        *err = std::string("hf_tokenizer: encode failed: ") + e.what();
        return false;
    }
    ids->assign(out.begin(), out.end());
    return true;
}

std::string HfTokenizer::decode(const int32_t* ids, size_t n,
                                std::string* err) const {
    auto* holder = static_cast<HfTokenizerHolder*>(impl_);
    if (holder == nullptr || holder->tok == nullptr) {
        *err = "hf_tokenizer: not loaded";
        return {};
    }
    std::vector<int32_t> v(ids, ids + n);
    try {
        return holder->tok->Decode(v);
    } catch (const std::exception& e) {
        *err = std::string("hf_tokenizer: decode failed: ") + e.what();
        return {};
    }
}

}  // namespace llama_iree