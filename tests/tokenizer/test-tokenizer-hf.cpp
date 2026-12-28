// Compares llama.cpp token ids against a Hugging Face reference.
//
// argv[1] = vocab.gguf or an HF model folder
// argv[2] = tok_ref.json  ({"prompts": [...], "ids": [[...], ...]})
//
// Returns 77 (ctest SKIP) when no reference is available.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "llama.h"

namespace {

struct Ref {
    std::vector<std::string> prompts;
    std::vector<std::vector<int32_t>> ids;
};

// Minimal JSON reader for the fixed shape gen-hf-tokenizer-ref.py emits.
bool parse_ref(const std::string& text, Ref* out) {
    auto find_array = [&](const char* key) -> size_t {
        const std::string pat = std::string("\"") + key + "\"";
        size_t i = text.find(pat);
        if (i == std::string::npos) {
            return std::string::npos;
        }
        i = text.find('[', i);
        return i == std::string::npos ? std::string::npos : i;
    };

    const size_t prompts_at = find_array("prompts");
    const size_t ids_at = find_array("ids");
    if (prompts_at == std::string::npos || ids_at == std::string::npos) {
        return false;
    }

    auto read_string_array = [&](size_t start) {
        std::vector<std::string> outv;
        size_t i = start + 1;
        while (i < text.size() && text[i] != ']') {
            if (text[i] == '"') {
                const size_t end = text.find('"', i + 1);
                if (end == std::string::npos) break;
                outv.push_back(text.substr(i + 1, end - i - 1));
                i = end + 1;
            } else {
                ++i;
            }
        }
        return outv;
    };

    out->prompts = read_string_array(prompts_at);

    // ids is an array of arrays; walk it with a simple scanner.
    size_t i = ids_at + 1;
    while (i < text.size() && text[i] != ']') {
        if (text[i] == '[') {
            std::vector<int32_t> row;
            ++i;
            while (i < text.size() && text[i] != ']') {
                if (text[i] >= '0' && text[i] <= '9') {
                    long v = 0;
                    while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
                        v = v * 10 + (text[i] - '0');
                        ++i;
                    }
                    row.push_back(static_cast<int32_t>(v));
                } else {
                    ++i;
                }
            }
            out->ids.push_back(row);
            ++i;
        } else {
            ++i;
        }
    }
    return !out->ids.empty();
}

std::string read_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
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

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("usage: %s <vocab.gguf|hf-dir> <tok_ref.json>\n", argv[0]);
        return 77;
    }
    const std::string model = argv[1];
    const std::string ref_text = read_file(argv[2]);
    if (ref_text.empty()) {
        std::printf("SKIP: cannot read %s\n", argv[2]);
        return 77;
    }

    Ref ref;
    if (!parse_ref(ref_text, &ref)) {
        std::printf("SKIP: %s has no ids\n", argv[2]);
        return 77;
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    // Vocab-only: the test never runs the forward pass.
    mparams.vocab_only = true;
    mparams.load_mode  = LLAMA_LOAD_MODE_MMAP;
    llama_model* model_h = llama_model_load_from_file(model.c_str(), mparams);
    if (model_h == nullptr) {
        std::printf("SKIP: cannot load %s\n", model.c_str());
        llama_backend_free();
        return 77;
    }

    const llama_vocab* vocab = llama_model_get_vocab(model_h);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    int failures = 0;
    for (size_t p = 0; p < ref.prompts.size() && p < ref.ids.size(); ++p) {
        const std::string prompt = ref.prompts[p];
        const std::vector<int32_t>& expected = ref.ids[p];
        std::vector<int32_t> tokens;
        tokens.resize((int32_t)(prompt.size() * 2) + 8);
        int32_t n = llama_tokenize(vocab, prompt.c_str(), (int32_t)prompt.size(),
                                   tokens.data(), (int32_t)tokens.size(),
                                   /*add_special=*/true, /*parse_special=*/true);
        if (n < 0) {
            tokens.resize(-n);
            n = llama_tokenize(vocab, prompt.c_str(), (int32_t)prompt.size(),
                               tokens.data(), (int32_t)tokens.size(),
                               true, true);
        }
        tokens.resize(n);

        if (tokens != expected) {
            std::printf("FAIL prompt %zu: llama.cpp %zu ids, HF %zu ids\n", p,
                        tokens.size(), expected.size());
            ++failures;
            continue;
        }
        for (const int32_t id : tokens) {
            if (id < 0 || id >= n_vocab) {
                std::printf("FAIL prompt %zu: id %d outside [0, %d)\n", p, id,
                            n_vocab);
                ++failures;
                break;
            }
        }
    }

    llama_model_free(model_h);
    llama_backend_free();

    if (failures != 0) {
        std::printf("%d prompt(s) mismatched\n", failures);
        return 1;
    }
    std::printf("ok (%zu prompts)\n", ref.prompts.size());
    return 0;
}