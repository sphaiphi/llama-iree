// Optional Hugging Face tokenizer fallback (LLAMA_IREE_HF_TOKENIZER=ON).
//
// Only used when vocab.gguf is missing or does not cover every id the model
// emits (n_vocab > tokenizer size, AGENTS.md 6). Never the primary path.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace llama_iree {

class HfTokenizer {
public:
    HfTokenizer() = default;
    ~HfTokenizer();
    HfTokenizer(const HfTokenizer&) = delete;
    HfTokenizer& operator=(const HfTokenizer&) = delete;

    // Loads tokenizer.json / tokenizer_config.json from |dir|.
    bool load(const std::string& dir, std::string* err);

    bool encode(const std::string& text, std::vector<int32_t>* ids,
                bool add_special, std::string* err) const;
    std::string decode(const int32_t* ids, size_t n, std::string* err) const;
    int32_t vocab_size() const { return vocab_size_; }

private:
    int32_t vocab_size_ = 0;
    void* impl_ = nullptr;  // tokenizers::Tokenizer*, hidden to keep headers light
};

}  // namespace llama_iree