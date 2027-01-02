// Parameter loading: .irpa file or a safetensors folder -> an IREE parameter
// index + provider, and the VM module that exposes it to the graph.
//
// IREE loads raw bytes, so the graph dtype must equal the file dtype (AGENTS.md
// 6). Nothing here reshapes or converts; conversion happens in export/.
#pragma once

#include <string>
#include <vector>

#include "config.h"

struct iree_io_parameter_index_t;
struct iree_io_parameter_provider_t;
struct iree_io_parameter_format_parser_registry_t;
struct iree_hal_driver_registry_t;
struct iree_vm_instance_t;
struct iree_vm_module_t;

namespace llama_iree {

// Owns everything needed to serve parameters to a session. Not copyable; the
// IREE objects are ref-counted and released in the destructor.
class Params {
public:
    Params() = default;
    ~Params();
    Params(const Params&) = delete;
    Params& operator=(const Params&) = delete;

    // Loads |path| (an .irpa file or a directory of safetensors) into an index
    // and builds a provider for it. |err| receives a human-readable reason.
    bool load(const std::string& path, std::string* err);

    // Builds the io.parameters VM module from the loaded index. Call after
    // load() and before the context is created.
    bool build_module(const std::string& scope, iree_vm_instance_t* instance,
                      std::string* err);

    // Number of parameters in the index; 0 when nothing is loaded.
    size_t count() const { return count_; }
    size_t total_bytes() const { return total_bytes_; }

    // True when the index holds every name the config expects. Reports the
    // first missing name in *err when it does not.
    bool check_names(const ModelConfig& cfg, std::string* err) const;

    // When the config says embeddings are tied but the archive has no
    // lm_head.weight, adds an lm_head.weight entry that aliases the
    // model.embed_tokens.weight storage (no bytes copied: a second index
    // entry pointing at the same file range). Must run after load() and
    // before build_module(). No-op otherwise.
    bool alias_tied_embeddings(const ModelConfig& cfg, std::string* err);

    const std::string& path() const { return path_; }

    // Raw handles, for session.cpp. Owned by this object.
    iree_io_parameter_index_t* index() const { return index_; }
    iree_io_parameter_provider_t* provider() const { return provider_; }
    iree_vm_module_t* module() const { return module_; }

private:
    std::string path_;
    iree_io_parameter_index_t* index_ = nullptr;
    iree_io_parameter_provider_t* provider_ = nullptr;
    iree_vm_module_t* module_ = nullptr;
    size_t count_ = 0;
    size_t total_bytes_ = 0;
};

}  // namespace llama_iree